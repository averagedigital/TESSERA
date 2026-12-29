"""Experimental GRID reader for synchronized grayscale crops and mono PCM."""
import torch
from torch import nn
from torch.nn import functional as F

from loops.situation import Situation


class GridCodec(nn.Module):
    """Predict all six words in parallel from twelve consecutive 240 ms chunks."""

    sizes = (4, 4, 4, 25, 10, 4)

    def __init__(self, *, aligned=False):
        super().__init__()
        self.acoustic = None if aligned else nn.Sequential(
            nn.Conv1d(96, 128, 5, 2, 2), nn.GELU(),
            nn.Conv1d(128, 128, 3, 2, 1), nn.GELU(),
            nn.Flatten(), nn.Linear(768, 128), nn.LayerNorm(128))
        self.visual = nn.Sequential(
            nn.Conv2d(6, 24, 5, 2, 2), nn.GroupNorm(4, 24), nn.GELU(),
            nn.Conv2d(24, 48, 3, 2, 1), nn.GroupNorm(4, 48), nn.GELU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.GELU(),
            nn.Flatten(), nn.Linear(1024, 128), nn.LayerNorm(128))
        self.pos = nn.Parameter(torch.randn(12, 2, 128) * .05)
        self.pool = nn.Linear(256, 6)
        self.readout = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, sum(self.sizes)))
        if not aligned:
            self.register_buffer("window", torch.hann_window(294))

    def _visual(self, video):
        frames = video.float()
        return self.visual((frames - frames.mean(1, keepdim=True)) / 12)

    def _slots(self, video, audio):
        if self.acoustic is None:
            raise ValueError("aligned weights require video_only")
        if (audio.ndim != 2 or video.shape != (len(audio), 6, 32, 32) or audio.shape != (len(audio), 3528)
                or video.dtype != torch.uint8 or audio.dtype != torch.int16
                or video.device != audio.device or not len(audio)):
            raise ValueError("expected aligned uint8 crops and int16 PCM chunks")
        return torch.stack((self._visual(video), self.encode_pcm(audio)), 1)

    def encode_pcm(self, audio):
        if (self.acoustic is None or audio.ndim != 2 or audio.shape[1] != 3528
                or audio.dtype != torch.int16 or not len(audio)):
            raise ValueError("expected int16 PCM chunks")
        signal = F.pad(audio.float() / 32768, (73, 74)).unfold(1, 294, 147)
        bins = torch.fft.rfft(signal * self.window).abs()[:, :, :96]
        spectrum = torch.log1p(30 * bins)
        sd, mean = torch.std_mean(spectrum, dim=(1, 2), keepdim=True, correction=0)
        return self.acoustic(((spectrum - mean) / sd.clamp_min(.1)).transpose(1, 2))

    def _words(self, pooled):
        parts = self.readout(pooled).split(self.sizes, -1)
        return torch.stack([F.pad(p[:, i], (0, 25 - p.size(2)), value=-1e4)
                            for i, p in enumerate(parts)], 1)


class GridSpeech(GridCodec):
    """Standalone GRID reader with a compact recurrent core."""

    def __init__(self, *, aligned=False):
        super().__init__(aligned=aligned)
        self.core = Situation(128)

    def _decode(self, slots):
        return self._pool_words(self.core(slots.unflatten(0, (-1, 12)) + self.pos))

    def _pool_words(self, states):
        history = states.flatten(2)
        return self._words(self.pool(history).transpose(1, 2).softmax(-1) @ history)

    def video_only(self, video):
        """Read a full clip using a visual encoder aligned to the frozen audio slot."""
        if self.acoustic is not None:
            raise ValueError("video_only requires aligned weights")
        if video.dtype != torch.uint8 or video.shape[1:] != (12, 6, 32, 32) or not len(video):
            raise ValueError("expected uint8 video [batch, 12, 6, 32, 32]")
        visual = self._visual(video.flatten(0, 1))
        return self._decode(torch.stack((torch.zeros_like(visual), visual), 1))

    def forward(self, video, audio):
        """Read a batch of full clips, with time on axis one."""
        return self._decode(self._clip(video, audio))

    def _clip(self, video, audio):
        if video.ndim != 5 or audio.ndim != 3 or video.shape[:2] != audio.shape[:2] or audio.size(1) != 12:
            raise ValueError("expected twelve aligned chunks per clip")
        return self._slots(video.flatten(0, 1), audio.flatten(0, 1))

    @torch.no_grad()
    def adaptive(self, video, audio, *, cutoff):
        """Return parallel logits and Exchange rounds per complete synchronized clip."""
        if type(cutoff) not in (float, int) or not 0 <= cutoff <= 1:
            raise ValueError("expected a confidence cutoff in [0, 1]")
        slots = self._clip(video, audio).unflatten(0, (-1, 12)) + self.pos

        def stop(initial, first):
            logits = self._pool_words(first.reshape_as(slots))
            confidence = logits.softmax(-1).amax(-1).amin(-1)
            return (confidence >= cutoff).repeat_interleave(12)

        states, depth = self.core.sequence(slots, stop)
        return self._pool_words(states), depth[:, 0]

    @torch.no_grad()
    def step(self, video, audio, state=None):
        """Return provisional logits and bounded state. Start each clip with None."""
        if audio.ndim != 2:
            raise ValueError("expected a batch of PCM chunks")
        if state is None:
            index, recurrent = 0, None
        else:
            index, previous, hidden, peak, total, pooled = state
            shape = (len(audio), len(self.sizes), 1)
            if (type(index) is not int or not 1 <= index < len(self.pos)
                    or peak.shape != shape or total.shape != shape
                    or pooled.shape != (len(audio), len(self.sizes), self.pool.in_features)):
                raise ValueError("invalid clip state or completed clip")
            recurrent = previous, hidden
        slots = self._slots(video, audio) + self.pos[index]
        output, (previous, hidden) = self.core.step(slots, recurrent)
        h = output.flatten(1)
        scores = self.pool(h).unsqueeze(-1)
        if state is None:
            peak = scores
            total = torch.ones_like(scores)
            pooled = h[:, None].expand(-1, len(self.sizes), -1).clone()
        else:
            # Rescale both contributions to the new peak before normalizing.
            new_peak = torch.maximum(peak, scores)
            weight = (scores - new_peak).exp()
            total = total * (peak - new_peak).exp() + weight
            pooled = torch.lerp(pooled, h[:, None], weight / total)
            peak = new_peak
        return self._words(pooled), (index + 1, previous, hidden, peak, total, pooled)
