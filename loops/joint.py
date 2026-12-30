"""One causal Situation core with parallel multimodal and numerical readouts."""
import hashlib
import io
from pathlib import Path
import re

import torch
from torch import nn

from baseline.retrieval import MeetingMemory
from baseline.stream import Stream
from loops.multimodal import Multimodal
from loops.recurrent import Forecast, ObservationReader, RecurrentSituation, Sensors, World
from loops.situation import Situation


BASELINE_VERSION = "0.0.1"
BASELINE_SHA256 = "e6b1690de322c477c15f36454d086384e875ad8221297cbb6d50a33c67b77a77"
RECURRENT_FORMATS = ("tessera-joint-recurrent-1", "tessera-joint-recurrent-2")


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


def normalize_digits(images):
    """Center and scale square, bright-on-dark digit maps using spatial moments."""
    if (images.ndim != 4 or images.size(1) != 1 or images.size(2) != images.size(3)
            or not images.numel() or images.dtype != torch.float32 or not torch.isfinite(images).all()):
        raise ValueError("expected finite float32 images shaped [batch, 1, size, size]")
    n = images.size(2)
    x = images.flatten(1)
    lo, hi = (x.quantile(q, 1, keepdim=True) for q in (.5, .98))
    ink = ((x - lo) / (hi - lo).clamp_min(.001)).clamp(0, 1).square()

    def grid(size):
        axis = torch.linspace(-1, 1, size, device=x.device, dtype=x.dtype)
        return torch.cartesian_prod(axis, axis).flip(1)

    coords = grid(n)
    weights = ink / ink.sum(1, keepdim=True).clamp_min(.01)
    center = weights @ coords
    variance = (weights @ coords.square() - center.square()).sum(1)
    scale = variance.clamp_min(.01).sqrt() / .45
    pos = center[:, None] + grid(24) * scale[:, None, None]
    return nn.functional.grid_sample(ink.view_as(images), pos.view(-1, 24, 24, 2), align_corners=True).clamp(0, 1)


def digit_encoder(d):
    return nn.Sequential(
        nn.Conv2d(1, 16, 5, padding=2), nn.BatchNorm2d(16), nn.GELU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.Flatten(),
        nn.Linear(32 * 6 * 6, d), nn.LayerNorm(d),
    )


class Operations(nn.Module):
    def __init__(self, d, continuous=False):
        super().__init__()
        self.continuous = continuous
        if continuous:
            self.encoder = digit_encoder(d)
            self.touch = digit_encoder(d)
        else:
            self.register_buffer("basis", torch.linalg.qr(torch.randn(d, 10)).Q.T * d**.5)
        self.pos = nn.Parameter(torch.randn(3, d) * .2)
        self.ops = nn.Parameter(torch.randn(4, d))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, core, a, b, sensors=("image", "image")):
        if self.continuous:
            encoders = {"image": self.encoder, "touch": self.touch}
            left, right = sensors
            if left == right:
                a, b = encoders[left](torch.cat((a, b))).chunk(2)
            else:
                a, b = encoders[left](a), encoders[right](b)
        else:
            a, b = a @ self.basis, b @ self.basis
        slots = torch.stack((a[:, None].expand(-1, 4, -1), self.ops.expand(len(a), -1, -1),
                             b[:, None].expand(-1, 4, -1)), 2)
        state = core((slots.flatten(0, 1) + self.pos)[:, None])
        return self.head(state[:, 0, 1]).reshape(-1, 4) * 10


class Joint(nn.Module):
    """One shared two-round core, with a separate readout per task family."""

    def __init__(self, *, vocab, fields, values, vocabulary, idf, unknown, d, stats=None, adaptive=False,
                 continuous=False):
        super().__init__()
        if continuous and not adaptive:
            raise ValueError("continuous checkpoints require an adaptive core")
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
        self._reader.math = Operations(d, continuous)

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
        if self._reader.math.continuous:
            raise ValueError("this checkpoint requires calculate_images instead of digit probabilities")
        for p in (a, b):
            if (p.ndim != 2 or not len(p) or p.shape != a.shape or p.size(1) != 10
                    or not p.is_floating_point() or not torch.isfinite(p).all()
                    or (p < 0).any() or (p.sum(1) - 1).abs().max() > 1e-5):
                raise ValueError("expected matching batches of ten digit probabilities")
        return self._reader.math(self.core, a, b)

    def calculate_images(self, a, b, *, sensors=("image", "image")):
        """Apply the four operations to two batches of normalized sensor maps."""
        if not self._reader.math.continuous:
            raise ValueError("calculate_images requires a continuous checkpoint")
        if len(sensors) != 2 or any(s not in ("image", "touch") for s in sensors):
            raise ValueError("expected two sensor names, each image or touch")
        for x in (a, b):
            if (x.ndim != 4 or not len(x) or x.shape != a.shape or x.shape[1:] != (1, 24, 24)
                    or x.dtype != self._reader.math.pos.dtype or not torch.isfinite(x).all()
                    or (x < 0).any() or (x > 1).any()):
                raise ValueError("expected matching [batch, 1, 24, 24] sensor maps in [0, 1]")
        return self._reader.math(self.core, a, b, sensors)

    def recall(self, events):
        """Predict the next observation from a two-slot demonstration sequence."""
        if not hasattr(self, "observations"):
            raise ValueError("checkpoint has no observation reader")
        return self.observations(self.core, events)

    def save(self, path):
        if isinstance(self.core, RecurrentSituation):
            raise ValueError("Joint.save cannot preserve extended checkpoint readers")
        m = self._reader
        kind = "tessera-joint-adaptive-1" if isinstance(self.core, AdaptiveSituation) else "tessera-joint-1"
        if m.math.continuous:
            kind = "tessera-joint-continuous-1"
        torch.save(dict(format=kind, vocab=m.stream.vocab, fields=self.fields,
                        values=self.values, vocabulary=self.vocabulary, idf=m.idf, unknown=m.unknown,
                        d=m.stream.dialogue.slot.size(-1), state=m.state_dict()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("format") in RECURRENT_FORMATS:
            return cls._extended(data)[0]
        return cls._restore(data)

    @classmethod
    def load_baseline(cls, path):
        """Return the extended bundle plus a shared forecast interface."""
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != BASELINE_SHA256:
            raise ValueError(f"SHA-256 mismatch for TESSERA Joint {BASELINE_VERSION}")
        data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if data.get("format") != "joint-e111":
            raise ValueError("unexpected baseline format")
        joint, world, sensors, order, stats = cls._extended(data["base"])
        core = joint.core
        d = core.memory.hidden_size
        core.feedback = nn.Linear(d, d, bias=False)
        core.feedback.load_state_dict(data["z"])
        forecast = Forecast(core)
        forecast.enc.load_state_dict(data["encoder"])
        forecast.head.load_state_dict(data["head"])
        forecast.readout.load_state_dict(data["relation"])
        for module in (joint, world, sensors, order, forecast):
            module.eval().requires_grad_(False)
        return joint, world, sensors, order, stats, forecast

    @classmethod
    def load_extended(cls, path):
        """Load a recurrent checkpoint as (joint, world, sensors, order, statistics)."""
        return cls._extended(torch.load(path, map_location="cpu", weights_only=True))

    @classmethod
    def _extended(cls, data):
        if (data.get("format") not in RECURRENT_FORMATS
                or data["joint"].get("format") != "tessera-joint-continuous-1"):
            raise ValueError("expected an extended joint checkpoint format")
        model = cls._restore(data["joint"])
        d = model.core.memory.hidden_size
        core = RecurrentSituation(d)
        base = model.core.state_dict()
        if set(data["fusion"]) != set(core.state_dict()) - set(base):
            raise ValueError("invalid fusion weights")
        core.load_state_dict({**base, **data["fusion"]})
        model._reader.stream.dialogue.core = core
        with_observations = data["format"] == "tessera-joint-recurrent-2"
        if with_observations != ("observations" in data):
            raise ValueError("observation weights do not match checkpoint version")
        if with_observations:
            model.observations = ObservationReader(d)
            model.observations.load_state_dict(data["observations"])
            if not all(t.isfinite().all() for t in model.observations.state_dict().values()):
                raise ValueError("nonfinite observation weights")
        world = World(core)
        if set(data["world"]) != {k for k in world.state_dict() if not k.startswith("core.")}:
            raise ValueError("invalid world weights")
        world.load_state_dict({**{"core." + k: v for k, v in core.state_dict().items()}, **data["world"]})
        av = Sensors(model, data["center"])
        av.pred.load_state_dict(data["pred"])
        order = nn.Linear(2 * d, 1)
        order.load_state_dict(data["order"])
        return model.eval(), world.eval(), av.eval(), order.eval(), data["stats"]

    @classmethod
    def _restore(cls, data):
        kind = data.pop("format", None)
        if kind not in ("tessera-joint-1", "tessera-joint-adaptive-1", "tessera-joint-continuous-1"):
            raise ValueError("unknown joint checkpoint format")
        state = data.pop("state")
        stats = [(state[f"mean{i}"], state[f"scale{i}"]) for i in range(3)]
        model = cls(**data, stats=stats, adaptive=kind != "tessera-joint-1",
                    continuous=kind == "tessera-joint-continuous-1")
        if not torch.equal(model._reader.stream.dialogue.invalid, state["stream.dialogue.invalid"]):
            raise ValueError("schema does not match the output mask")
        model._reader.load_state_dict(state)
        return model.eval()
