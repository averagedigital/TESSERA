"""Experimental shared Situation weights for streaming facts and late retrieval."""
import re

import torch
from torch import nn

from baseline.retrieval import MeetingMemory
from baseline.stream import Stream


class Unified(nn.Module):
    """Freeze a consolidated dialogue stream and train only the two retrieval projections."""

    def __init__(self, stream, idf, unknown):
        super().__init__()
        if stream.revision is None:
            raise ValueError("expected a consolidated dialogue stream")
        self.stream = stream.requires_grad_(False)
        self.rules = {}
        self.idf = idf
        self.unknown = unknown
        width = 2 * stream.dialogue.slot.size(-1)
        self.project = nn.Linear(8, width).to(stream.dialogue.slot)
        self.head = nn.Linear(width, 1).to(stream.dialogue.slot)
        self.train()

    def forward(self, x):
        """Read retained episodes chronologically without mutating online state."""
        slots = self.project(x).unflatten(-1, (2, -1))
        return self.head(self.stream.dialogue.core(slots).flatten(2)).squeeze(-1)

    def session(self, capacity=128, *, ranker=None):
        return Session(self, MeetingMemory(self.idf, self.unknown, capacity), ranker=ranker)

    def save(self, path):
        s = self.stream
        torch.save(dict(format="tessera-unified-2", rules=self.rules, vocab=s.vocab, fields=s.fields,
                        values=s.values, d=s.dialogue.slot.size(-1), cutoff=s.cutoff,
                        idf=self.idf, unknown=self.unknown, state=self.state_dict()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data.pop("format") != "tessera-unified-2":
            raise ValueError("unknown unified checkpoint")
        rules = data.pop("rules")
        state = data.pop("state")
        idf, unknown = data.pop("idf"), data.pop("unknown")
        stream = Stream(**data, consolidate=True)
        if not torch.equal(stream.dialogue.invalid, state["stream.dialogue.invalid"]):
            raise ValueError("schema does not match the output mask")
        model = cls(stream, idf, unknown)
        model.rules = rules
        model.load_state_dict(state, strict=True)
        return model.eval()


class Forecast:
    """Track lexical hypotheses from prior user and system words in one dialogue."""

    def __init__(self, rules):
        self.rules = rules
        self.counts = {}
        self.pending = None

    def issue(self, user, reply):
        if self.pending is not None:
            raise ValueError("observe the next user turn before forecasting again")
        keys = set()
        for role, text in enumerate((user, reply)):
            words = re.findall(r"\w+", text.casefold())
            keys.update((role, w) for w in words)
            keys.update((role, a, b) for a, b in zip(words, words[1:]))
        self.pending = keys.intersection(self.rules)
        candidates = []
        for key in self.pending:
            word, prior, n, hits = self.rules[key]
            n, hits = self.counts.get(key, (n, hits))
            if n >= 4 and hits / n >= prior + .03:
                candidates.append(((hits + 1) / (n + 10), word))
        return max(candidates)[1] if candidates else None

    def observe(self, text):
        if self.pending is None:
            return
        actual = set(re.findall(r"\w+", text.casefold()))
        for key in self.pending:
            word, _, n, hits = self.rules[key]
            n, hits = self.counts.get(key, (n, hits))
            self.counts[key] = n + 1, hits + int(word in actual)
        self.pending = None


class Session:
    """One conversation. Snapshots are predicted field IDs at observation time."""

    def __init__(self, model, memory, *, ranker=None):
        self.ranker = ranker
        self.model = model
        self.memory = memory
        self.state = None
        self.snapshots = {}
        self.turn = 0
        self.last = None
        self.predictor = Forecast(model.rules)

    def forecast(self, reply):
        """After a user turn and system reply, predict a word in the next append."""
        if not self.model.rules or self.last is None:
            raise ValueError("a rule bank and a prior user turn are required")
        return self.predictor.issue(self.last, reply)

    @torch.no_grad()
    def append(self, speaker, text, *, previous=""):
        stream = self.model.stream
        out = stream.step(stream.tokens(previous, text), self.state, adaptive=True, ranker=self.ranker)
        self.memory.append(speaker, text)
        self.predictor.observe(text)
        self.last = text
        self.state = out.state
        self.snapshots[self.turn] = out.logits.argmax(-1)[0].tolist()
        self.snapshots = {i: self.snapshots[i] for i in self.memory.indices()}
        self.turn += 1
        return out

    def search(self, question):
        """Return (original turn index, historical field IDs) pairs in relevance order."""
        return [(i, self.snapshots[i].copy()) for i in self.memory.rank(self.model, question)]
