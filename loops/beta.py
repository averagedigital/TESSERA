"""Causal multimodal state and parallel next-observation prediction."""
import torch
from torch import nn

from baseline.exchange import Exchange


class Beta(nn.Module):
    sizes = (128, 128, 512)

    def __init__(self, d=64, *, transformer=False, observations=False):
        super().__init__()
        self.transformer = transformer
        self.observations = ObservationMemory() if observations else None
        self.video = nn.Sequential(nn.Conv2d(8, 24, 5, 3, 2), nn.GELU(),
                                   nn.Conv2d(24, 32, 3, 2, 1), nn.GELU(),
                                   nn.Flatten(), nn.Linear(512, d), nn.LayerNorm(d))
        self.audio = nn.Sequential(nn.Conv1d(1, 32, 80, 40), nn.GELU(),
                                   nn.Conv1d(32, 48, 9, 4), nn.GELU(),
                                   nn.AdaptiveAvgPool1d(8), nn.Flatten(),
                                   nn.Linear(384, d), nn.LayerNorm(d))
        self.text = nn.Sequential(nn.EmbeddingBag(4097, d, padding_idx=0), nn.LayerNorm(d))
        self.slots = nn.Parameter(torch.randn(4, d) * .1)
        self.lookup = nn.Linear(d, d)
        self.decode = nn.ModuleList(nn.Linear(d, n) for n in self.sizes)
        self.output = nn.Sequential(nn.Linear(4*d, d), nn.LayerNorm(d))
        self.change = nn.Linear(d, 3*d)
        if transformer:
            self.core = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d, 4, 4*d, dropout=0, batch_first=True, norm_first=True),
                2, enable_nested_tensor=False)
        else:
            self.memory = nn.GRUCell(d, d)
            self.core = Exchange(d)
            self.write = nn.Linear(2*d, d)
            self.stop = nn.Linear(d, 1)

    def encode(self, video, audio, text, channels=(True, True, True)):
        b, t = video.shape[:2]
        if (not b or not t or video.shape != (b, t, 8, 24, 24) or video.dtype != torch.uint8
                or audio.shape != (b, t, 16000) or audio.dtype != torch.int16
                or text.shape != (b, t, 48) or text.dtype != torch.long
                or len(channels) != 3 or not any(channels)):
            raise ValueError("invalid or empty observation batch")
        inputs = (video.flatten(0, 1).float()/255, audio.reshape(-1, 1, 16000).float()/32768,
                  text.flatten(0, 1))
        empty = self.slots.new_zeros(b*t, self.slots.size(-1))
        encoded = [layer(x) if active else empty for layer, x, active in
                   zip((self.video, self.audio, self.text), inputs, channels, strict=True)]
        return torch.stack(encoded, 1).unflatten(0, (b, t))

    def _read(self, state):
        summary = self.output(state.flatten(-2))
        return torch.cat([head(summary) for head in self.decode], -1), self.change(summary)

    def _advance(self, event, state, cutoff):
        observed = self.memory(event.flatten(0, 1), state.flatten(0, 1)).reshape_as(state)
        first = self.core.step(observed, observed, 0)
        gate = self.write(torch.cat((observed, first), -1)).sigmoid()
        early = observed.lerp(first, gate)
        stop = self.stop(early.mean(1)).squeeze(-1)
        if cutoff is None:
            final = self.core.step(observed, first, 1)
            return observed.lerp(final, gate), early, stop, None
        if not 0 <= cutoff <= 1:
            raise ValueError("cutoff outside [0,1]")
        more = stop.sigmoid() < cutoff
        final = early.clone()
        if more.any():
            refined = self.core.step(observed[more], first[more], 1)
            final[more] = observed[more].lerp(refined, gate[more])
        return final, early, stop, 1 + more.long()

    def _bind(self, x):
        weights = (self.slots @ self.lookup(x).transpose(-1, -2) / x.size(-1)**.5).softmax(-1)
        return self.slots + weights @ x

    def sequence(self, encoded, *, cutoff=None):
        events = self._bind(encoded)
        b, t, _, d = events.shape
        if self.transformer:
            if cutoff is not None:
                raise ValueError("fixed Transformer has no adaptive cutoff")
            time = torch.arange(t, device=events.device).repeat_interleave(4)
            mask = time[:, None] < time[None, :]
            frequency = 10000 ** (-torch.arange(0, d, 2, device=events.device) / d)
            phase = time[:, None] * frequency
            pos = torch.cat((phase.sin(), phase.cos()), 1)
            early = self.core.layers[0](events.flatten(1, 2) + pos, src_mask=mask)
            h = self.core.layers[1](early, src_mask=mask)
            y, delta = self._read(h.reshape_as(events))
            return y, delta, self._read(early.reshape_as(events))[0], None, None
        state = self.slots.expand(b, -1, -1)
        states, early, stops, depths = [], [], [], []
        for event in events.unbind(1):
            state, one, logit, depth = self._advance(event, state, cutoff)
            states.append(state)
            early.append(one)
            stops.append(logit)
            if depth is not None:
                depths.append(depth)
        y, delta = self._read(torch.stack(states, 1))
        return (y, delta, self._read(torch.stack(early, 1))[0], torch.stack(stops, 1),
                torch.stack(depths, 1) if depths else None)

    def forward(self, video, audio, text, *, channels=(True, True, True), observed=None):
        y = self.sequence(self.encode(video, audio, text, channels))[0]
        if self.observations is None:
            if observed is not None:
                raise ValueError("unexpected measurements")
            return y
        if observed is None or observed.shape != y.shape:
            raise ValueError("provide one standardized observation per clip")
        return self.observations(y, self.observations.mask(observed, channels))

    @torch.no_grad()
    def step(self, video, audio, text, state=None, *, cutoff=None, observed=None):
        if self.transformer:
            raise ValueError("streaming state requires Beta")
        x = self.encode(video[:, None], audio[:, None], text[:, None])[:, 0]
        history = None
        if self.observations is not None:
            if observed is None or observed.shape != (len(x), sum(self.sizes)):
                raise ValueError("provide the current standardized observation")
            if state is not None:
                state, history = state
        elif observed is not None:
            raise ValueError("unexpected measurement")
        if state is None:
            state = self.slots.expand(len(x), -1, -1)
        if state.shape != (len(x), *self.slots.shape):
            raise ValueError("invalid stream state")
        state, _, _, depth = self._advance(self._bind(x), state, cutoff)
        if depth is None:
            depth = torch.full((len(x),), 2, device=x.device, dtype=torch.long)
        y = self._read(state)[0]
        if self.observations is not None:
            y, history = self.observations.step(y, observed, history)
            state = (state, history)
        return y, state, depth


class ObservationMemory(nn.Module):
    """Mix standardized observations through the current clip with neural forecasts."""

    def __init__(self):
        super().__init__()
        self.mix = nn.Parameter(torch.zeros(3, 4))

    @staticmethod
    def mask(current, channels):
        return torch.cat([x if active else torch.zeros_like(x)
                          for x, active in zip(current.split(Beta.sizes, -1), channels, strict=True)], -1)

    def _combine(self, prediction, current, average):
        # The fourth source is the standardized training mean (zero).
        weights = self.mix.softmax(1)
        return torch.cat([w[0]*p + w[1]*x + w[2]*a for w, p, x, a in zip(
            weights, prediction.split(Beta.sizes, -1), current.split(Beta.sizes, -1),
            average.split(Beta.sizes, -1), strict=True)], -1)

    def forward(self, prediction, current):
        count = torch.arange(1, current.size(1)+1, device=current.device)
        return self._combine(prediction, current, current.cumsum(1)/count[None, :, None])

    def step(self, prediction, current, state=None):
        total, count = (current.clone(), 1) if state is None else (state[0]+current, state[1]+1)
        return self._combine(prediction, current, total/count), (total, count)
