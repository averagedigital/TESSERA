"""One inference checkpoint for a fixed dialogue schema and its learned memory."""
import re
from typing import NamedTuple

import torch
from torch import nn

from baseline.dialogue import Dialogue
from baseline.facts import FactMemory


class Reading(NamedTuple):
    logits: torch.Tensor
    state: tuple
    rounds: torch.Tensor
    actions: torch.Tensor
    valid: torch.Tensor
    conflict: torch.Tensor
    trust: torch.Tensor | None


def evidence(p, actions, saved, valid):
    """First-round evidence about the previous reserve and other fields."""
    old = saved.argmax(-1, keepdim=True)
    prior = saved.amax(-1, keepdim=True)
    support = p.gather(-1, old)
    same = p.argmax(-1, keepdim=True) == old
    facts = torch.cat((prior, support, same), -1) * valid.unsqueeze(-1)
    strength, index = (1 - actions[..., 0]).topk(2)
    positions = torch.arange(p.size(-2), device=p.device)
    other = torch.where(positions == index[..., :1], strength[..., 1:], strength[..., :1])
    return torch.cat((p.topk(2).values, p[..., :1], actions, facts, other.unsqueeze(-1)), -1)


class GridAudio(nn.Module):
    """GRID spectral features to three dialogue slots."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(96))
        self.register_buffer("scale", torch.ones(96))
        self.net = nn.Sequential(
            nn.Conv1d(96, 96, 5, 2, 2), nn.BatchNorm1d(96), nn.GELU(),
            nn.Conv1d(96, 128, 5, 2, 2), nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, 128, 3, 2, 1), nn.BatchNorm1d(128), nn.GELU(),
            nn.Flatten(), nn.Dropout(.15), nn.Linear(128 * 9, 96),
        )

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (96, 72) or not x.is_floating_point():
            raise ValueError("expected GRID features [batch, 96, 72]")
        x = (x - self.mean[:, None]) / self.scale[:, None]
        return self.net(x).reshape(-1, 3, 32)


class Stream(nn.Module):
    """Frozen tracker and write gate with an optional first-round controller."""

    def __init__(self, vocab, fields, values, d, *, cutoff, audio=False, consolidate=False):
        super().__init__()
        if (len(fields) != len(values) or len(set(fields)) != len(fields)
                or sorted(vocab.values()) != list(range(2, len(vocab) + 2))
                or any(v.get("") != 0 or sorted(v.values()) != list(range(len(v))) for v in values)):
            raise ValueError("inconsistent vocabulary, fields or value IDs")
        self.vocab, self.fields, self.values = vocab, fields, values
        self.dialogue = Dialogue(len(vocab) + 2, list(map(len, values)), d)
        self.memory = FactMemory(d)
        if audio and (d != 32 or len(fields) != 3):
            raise ValueError("GRID audio requires three 32-dimensional slots")
        self.audio = GridAudio() if audio else None
        if consolidate and (audio or cutoff is None):
            raise ValueError("consolidation requires adaptive dialogue")
        self.revision = (nn.Sequential(nn.LayerNorm(2*d), nn.Linear(2*d, 64), nn.GELU(),
                                       nn.Linear(64, len(fields))) if consolidate else None)
        self.cutoff = cutoff
        self.control = None
        if cutoff is not None:
            if not 0 < cutoff < 1 or len(fields) < 2 or max(map(len, values)) < 2:
                raise ValueError("invalid controller threshold or schema")
            self.control = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 2))

    def tokens(self, previous, user):
        """Tokenize one system/user pair. Zero pads and one denotes unknown."""
        normalize = str.upper if self.audio is not None else str.casefold
        rows = [[self.vocab.get(w, 1) for w in re.findall(r"\w+|[^\w\s]", normalize(s))]
                for s in (previous, user)]
        n = max(1, *map(len, rows))
        return torch.tensor([[row + [0] * (n - len(row)) for row in rows]],
                            device=self.dialogue.slot.device)

    @torch.no_grad()
    def listen(self, samples, state=None, *, adaptive=False):
        if self.audio is None:
            raise ValueError("no audio encoder in this checkpoint")
        return self.observe(self.audio(samples), state, adaptive=adaptive)

    @torch.no_grad()
    def step(self, tokens, state=None, *, adaptive=False, ranker=None):
        if ranker is not None and (not adaptive or self.revision is None):
            raise ValueError("value ranking requires adaptive consolidation")
        event = self.dialogue.encode(tokens[:, None])[:, 0]
        revision = None
        if adaptive and self.revision is not None:
            pair = self.dialogue.word(tokens.flatten(0, 1).long()).reshape(len(tokens), -1)
            revision = self.revision(pair).sigmoid()
        reading = self._observe(event, state, adaptive, revision)
        if ranker is not None:
            return reading._replace(logits=ranker(self, tokens, reading, revision))
        return reading

    @torch.no_grad()
    def observe(self, event, state=None, *, adaptive=False):
        """Read one encoded observation. Trust and conflict refer to the prior reserve."""
        if adaptive and self.revision is not None:
            raise ValueError("adaptive consolidation requires tokens via step")
        return self._observe(event, state, adaptive, None)

    def _observe(self, event, state, adaptive, revision):
        if event.ndim != 3 or event.shape[1:] != self.dialogue.slot.shape:
            raise ValueError("expected one vector per field per stream")
        if adaptive and self.control is None:
            raise ValueError("no calibrated controller in this checkpoint")
        history, reserve = (None, None) if state is None else state
        core = self.dialogue.core
        history = core.update(event, history)
        valid = (torch.zeros(event.shape[:2], dtype=torch.bool, device=event.device)
                 if reserve is None else reserve[1])
        trust = None
        conflict = torch.zeros_like(valid)

        def stop(initial, first):
            nonlocal trust, conflict
            p = self.dialogue.decode(first).softmax(-1)
            saved = (torch.zeros_like(p) if reserve is None else
                     self.dialogue.decode(reserve[0]).softmax(-1))
            pred = p.argmax(-1)
            conflict = valid & (pred != 0) & (pred != saved.argmax(-1))
            actions = self.memory(event, first).softmax(-1)
            x = evidence(p, actions, saved, valid)
            trust, risk = self.control(x).sigmoid().unbind(-1)
            trust = trust.masked_fill(~valid, 0)
            return ((risk <= self.cutoff) & ~conflict).all(-1)

        live, rounds = core.read(history, stop if adaptive else None)
        actions = self.memory(event, live).softmax(-1)
        pred = self.dialogue.decode(live).softmax(-1).argmax(-1)
        if not adaptive and reserve is not None:
            conflict = valid & (pred != 0) & (pred != self.dialogue.decode(reserve[0]).argmax(-1))
        slots, reserve = self.memory.update(live, pred == 0, actions, reserve)
        if adaptive:
            # A temporary answer needs independent evidence to become a protected fact.
            challenge = reserve[3] & (pred != 0) & (actions[..., 1:3].sum(-1) >= .25)
            slots = torch.where(challenge[..., None], live, slots)
            if revision is not None:
                saved, valid_now, locked, recalled = reserve
                previous = self.dialogue.decode(saved).argmax(-1)
                commit = challenge & (pred != previous) & (revision >= .7)
                saved = torch.where(commit[..., None], live, saved)
                reserve = saved, valid_now, locked | commit, recalled
        return Reading(self.dialogue.decode(slots), (history, reserve), rounds,
                       actions, valid, conflict, trust)

    def save(self, path):
        version = "tessera-stream-2" if self.revision is not None else "tessera-stream-1"
        torch.save(dict(format=version, vocab=self.vocab, fields=self.fields,
                        values=self.values, d=self.dialogue.slot.size(-1), cutoff=self.cutoff,
                        audio=self.audio is not None, state=self.state_dict()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=True, map_location="cpu")
        version = data.pop("format")
        if version not in ("tessera-stream-1", "tessera-stream-2"):
            raise ValueError("unknown stream checkpoint")
        if not isinstance(data.get("audio"), bool):
            raise ValueError("expected an explicit audio flag")
        state = data.pop("state")
        model = cls(**data, consolidate=version == "tessera-stream-2")
        if not torch.equal(model.dialogue.invalid, state["dialogue.invalid"]):
            raise ValueError("schema does not match the output mask")
        model.load_state_dict(state, strict=True)
        if model.audio is not None:
            audio = model.audio
            if not (audio.mean.isfinite() & audio.scale.isfinite() & (audio.scale > 0)).all():
                raise ValueError("invalid audio normalization")
        return model.eval()
