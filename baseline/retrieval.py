"""Late questions over a bounded number of meeting turns.

Use one MeetingMemory per meeting. Supply training-corpus IDF weights and
the unknown word weight (log of training turn count). Append speaker and
text in order. rank returns up to five zero-based original turn indices.
Storage is bounded in turns, not bytes. No question is needed at write time.
"""
import heapq
import math
import re

import torch
from torch import nn

from loops.situation import Situation


def _words(text):
    return set(re.findall(r"\w+", text.lower()))


class MeetingReader(nn.Module):
    """Score chronological [batch, turns, 8] features with two Exchange rounds."""

    def __init__(self):
        super().__init__()
        self.project = nn.Linear(8, 32)
        self.head = nn.Linear(32, 1)
        self.core = Situation(16)

    def forward(self, x):
        b, t, _ = x.shape
        slots = self.project(x).reshape(b, t, 2, 16)
        return self.head(self.core(slots).reshape(b, t, 32)).squeeze(-1)


class MeetingMemory:
    def __init__(self, idf, unknown, capacity=128):
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("expected a positive turn capacity")
        if any(not math.isfinite(w) or w < 0 for w in idf.values()) or not math.isfinite(unknown) or unknown < 0:
            raise ValueError("expected finite nonnegative word weights")
        self.idf = idf
        self.unknown = unknown
        self.capacity = capacity
        self._bank = []
        self._count = 0

    def append(self, speaker, text):
        words = _words(text)
        score = sum(self.idf.get(w, self.unknown) for w in sorted(words))
        item = (score, -self._count, words, _words(speaker))
        self._count += 1
        if len(self._bank) < self.capacity:
            heapq.heappush(self._bank, item)
        else:
            heapq.heappushpop(self._bank, item)

    def _ordered(self):
        return sorted(self._bank, key=lambda item: -item[1])

    def indices(self):
        return [-item[1] for item in self._ordered()]

    def features(self, question):
        if not self._bank:
            raise ValueError("empty meeting")
        query = _words(question)
        previous = None
        rows = []
        for _, _, words, speaker in self._ordered():
            weights = [self.idf.get(w, self.unknown) for w in sorted(words & query)]
            rows.append([sum(weights)/10, max(weights, default=0)/10, len(weights)/5,
                         len(speaker & query)/max(1, len(speaker)), math.log1p(len(words))/5,
                         speaker == previous, "discussion" in query, "say" in query])
            previous = speaker
        return torch.tensor(rows, dtype=torch.float32)

    @torch.no_grad()
    def rank(self, reader, question):
        """Use the neural first choice and fill remaining places by lexical overlap."""
        x = self.features(question)
        scores = reader(x[None].to(reader.project.weight))[0]
        first = int(scores.argmax())
        lexical = x[:, 0].argsort(descending=True, stable=True).tolist()
        ids = self.indices()
        return [ids[first]] + [ids[i] for i in lexical if i != first][:4]
