"""One causal Situation core with parallel multimodal and numerical readouts."""
import re

import torch
from torch import nn

from baseline.retrieval import MeetingMemory
from baseline.stream import Stream
from loops.multimodal import Multimodal
from loops.situation import Situation


class AdaptiveSituation(Situation):
    """Learn a hard stop after the first round, shared by every task."""

    def __init__(self, d):
        super().__init__(d)
        self.halt = nn.Linear(d, 1)
        nn.init.zeros_(self.halt.bias)

    def _refine(self, h, stop=None):
        if stop is not None:
            return super()._refine(h, stop)
        if not self.training:
            return super()._refine(h, lambda _, x: self.halt(x.mean(1)).squeeze(-1) >= 0)
        first = self.core.step(h, h, 0)
        early = h + self.scale * (first - h)
        late = h + self.scale * (self.core.step(h, first, 1) - h)
        logit = self.halt(early.mean(1))
        probability = (-logit).sigmoid()
        # Straight-through gradient for the binary continuation decision.
        gate = (logit < 0).to(h.dtype) + (probability - probability.detach())
        return torch.lerp(early, late, gate[..., None]), 1 + gate.squeeze(-1)


class Visual(nn.Sequential):
    def __init__(self, d):
        super().__init__(
            nn.Conv2d(12, 24, 5, 2, 2), nn.GroupNorm(4, 24), nn.GELU(),
            nn.Conv2d(24, 48, 3, 2, 1), nn.GroupNorm(4, 48), nn.GELU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.GELU(), nn.Flatten(),
            nn.Linear(256, d), nn.LayerNorm(d),
        )

    def forward(self, x):
        return super().forward(x.reshape(-1, 12, 16, 16)).unflatten(0, x.shape[:2])


class Operations(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer("basis", torch.linalg.qr(torch.randn(d, 10)).Q.T * d**.5)
        self.pos = nn.Parameter(torch.randn(3, d) * .2)
        self.ops = nn.Parameter(torch.randn(4, d))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, core, a, b):
        def project(p):
            x = p @ self.basis
            return x[:, None].expand(-1, 4, -1)

        slots = torch.stack((project(a), self.ops.expand(len(a), -1, -1), project(b)), 2)
        state = core((slots.flatten(0, 1) + self.pos)[:, None])
        return self.head(state[:, 0, 1]).reshape(-1, 4) * 10


class Joint(nn.Module):
    """One shared two-round core, with a separate readout per task family."""

    def __init__(self, *, vocab, fields, values, vocabulary, idf, unknown, d, stats=None, adaptive=False):
        super().__init__()
        if d < 10:
            raise ValueError("expected at least ten features")
        stream = Stream(vocab, fields, values, d, cutoff=.03, consolidate=True)
        if stats is None:
            stats = [(torch.zeros(n), torch.ones(n)) for n in (256, 96, 768)]
        self._reader = Multimodal(stream, idf, unknown, stats, vocabulary)
        # Only the raw dialogue path is trained. Exclude unused reserve and gate weights.
        stream.memory = stream.control = stream.revision = stream.cutoff = None
        if adaptive:
            stream.dialogue.core = AdaptiveSituation(d)
        self._reader.video = Visual(d)
        self._reader.math = Operations(d)

    @property
    def core(self):
        return self._reader.stream.dialogue.core

    @property
    def fields(self):
        return self._reader.stream.fields

    @property
    def values(self):
        return self._reader.stream.values

    @property
    def vocabulary(self):
        return self._reader.vocabulary

    @property
    def project(self):
        return self._reader.project

    def forecast_tokens(self, previous, current):
        """Encode one pair of consecutive messages for the next-word objective."""
        stream = self._reader.stream
        rows = []
        for text in (previous, current):
            words = re.findall(r"\w+", text.casefold())[:48]
            rows.append([stream.vocab.get(w, 1) for w in words] + [0] * (48 - len(words)))
        return torch.tensor([[rows]], device=stream.dialogue.slot.device)

    def tokens(self, previous, user):
        return self._reader.stream.tokens(previous, user)[..., :108]

    def dialogue(self, tokens):
        return self._reader.stream.dialogue(tokens[:, None] if tokens.ndim == 3 else tokens)

    @torch.no_grad()
    def turn(self, pair, state=None):
        """Return dialogue logits, rounds spent, and the next conversation state."""
        reader = self._reader.stream.dialogue
        state = self.core.update(reader.encode(pair[:, None])[:, 0], state)
        slots, depth = self.core.read(state)
        return reader.decode(slots), depth, state

    def speech(self, video, audio):
        return self._reader.speech(video, audio)

    def answer(self, image, question):
        return self._reader.answer(image, question)

    def next_words(self, tokens):
        return self._reader.next_words(tokens)

    def meeting(self):
        return MeetingMemory(self._reader.idf, self._reader.unknown)

    def forward(self, features):
        """Rank chronological meeting features, one logit per retained turn."""
        return self._reader(features)

    def calculate(self, a, b):
        """Two digit distributions to sum, signed difference, maximum and absolute gap."""
        for p in (a, b):
            if (p.ndim != 2 or not len(p) or p.shape != a.shape or p.size(1) != 10
                    or not p.is_floating_point() or not torch.isfinite(p).all()
                    or (p < 0).any() or (p.sum(1) - 1).abs().max() > 1e-5):
                raise ValueError("expected matching batches of ten digit probabilities")
        return self._reader.math(self.core, a, b)

    def save(self, path):
        m = self._reader
        kind = "tessera-joint-adaptive-1" if isinstance(self.core, AdaptiveSituation) else "tessera-joint-1"
        torch.save(dict(format=kind, vocab=m.stream.vocab, fields=self.fields,
                        values=self.values, vocabulary=self.vocabulary, idf=m.idf, unknown=m.unknown,
                        d=m.stream.dialogue.slot.size(-1), state=m.state_dict()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        kind = data.pop("format", None)
        if kind not in ("tessera-joint-1", "tessera-joint-adaptive-1"):
            raise ValueError("unknown joint checkpoint format")
        state = data.pop("state")
        stats = [(state[f"mean{i}"], state[f"scale{i}"]) for i in range(3)]
        model = cls(**data, stats=stats, adaptive=kind == "tessera-joint-adaptive-1")
        if not torch.equal(model._reader.stream.dialogue.invalid, state["stream.dialogue.invalid"]):
            raise ValueError("schema does not match the output mask")
        model._reader.load_state_dict(state)
        return model.eval()
