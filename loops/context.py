"""Experimental context-based word grouping and parallel value extraction."""
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from baseline.dialogue import Dialogue


@torch.no_grad()
def group_tokens(lines, device="cpu"):
    """Fit on tokenized training utterances. Memory grows quadratically in frequent words."""
    lines = [tuple(line) for line in lines]
    counts = Counter(word for line in lines for word in line)
    words = sorted(w for w, count in counts.items() if count >= 20)
    n = len(words)
    if n < 2:
        return {word: word for word in words}
    ids = {w: i for i, w in enumerate(words)}
    boundary = n + 1
    stream = []
    for line in lines:
        stream.extend((boundary, boundary))
        stream.extend(ids.get(w, n) for w in line)
        stream.extend((boundary, boundary))
    windows = torch.tensor(stream, device=device).unfold(0, 5, 1)
    windows = windows[windows[:, 2] < n]
    features = []
    for pos in (0, 1, 3, 4):
        pairs = windows[:, 2] * (n + 2) + windows[:, pos]
        features.append(torch.bincount(pairs, minlength=n * (n + 2)).view(n, n + 2))
    vectors = F.normalize(torch.cat(features, 1).float().sqrt())
    similarity = vectors @ vectors.T
    similarity.fill_diagonal_(-1)
    scores, ids = similarity.topk(min(5, n - 1))
    edges = torch.zeros_like(similarity, dtype=torch.bool).scatter_(1, ids, scores >= .6)
    parents = list(range(n))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for a, b in (edges & edges.T).triu(1).nonzero().tolist():
        a, b = root(a), root(b)
        parents[max(a, b)] = min(a, b)
    sizes = Counter(root(i) for i in range(n))
    return {w: words[root(i)] if sizes[root(i)] <= 12 else w for i, w in enumerate(words)}


class ContextPointer(nn.Module):
    """Predict keep, clear or a position in the two speakers' current tokens."""

    def __init__(self, remap, fields, d=64):
        super().__init__()
        if remap.ndim != 1 or remap.dtype != torch.long or not len(remap) or remap[0] != 0:
            raise ValueError("expected a token ID mapping with padding at zero")
        if ((remap[1:] <= 0) | (remap[1:] >= len(remap))).any():
            raise ValueError("invalid non-padding token mapping")
        self.register_buffer("remap", remap.clone())
        self.tracker = Dialogue(len(remap), [2] * fields, d)
        self.query = nn.Linear(d, 10)
        self.key = nn.Embedding(len(remap), 8, padding_idx=0)
        self.speaker = nn.Parameter(torch.randn(2, 8) * .1)
        with torch.no_grad():
            self.key.weight.mul_(.3)

    def forward(self, tokens):
        words = F.embedding(tokens.long(), self.remap[:, None]).squeeze(-1)
        slots = self.tracker.core(self.tracker.encode(words))
        h = self.tracker.norm(slots)
        query, roles = self.query(h).split((8, 2), -1)
        scores = query @ self.key(words).flatten(2, 3).transpose(-1, -2)
        scores = scores.unflatten(-1, (2, tokens.size(-1)))
        scores = scores + (roles + query @ self.speaker.T).unsqueeze(-1)
        pad = (words.flatten(2) == 0).unsqueeze(2)
        scores = scores.flatten(-2).masked_fill(pad, torch.finfo(scores.dtype).min)
        return torch.cat((self.tracker.head(h), scores), -1)

    @staticmethod
    def resolve(tokens, actions):
        """Keep (0), clear (1) or copy a non-padding position (2 + flat index)."""
        if (tokens.ndim != 4 or tokens.size(2) != 2 or actions.ndim != 3
                or actions.dtype != torch.long or actions.shape[:2] != tokens.shape[:2]):
            raise ValueError("expected aligned token batches and integer actions")
        if ((actions < 0) | (actions >= 2 + tokens.size(-1) * 2)).any():
            raise ValueError("invalid action")
        pos = (actions - 2).clamp_min(0)
        value = tokens.flatten(2).gather(2, pos) * (actions >= 2)
        if ((actions >= 2) & (value == 0)).any():
            raise ValueError("cannot copy padding")
        time = torch.arange(1, tokens.size(1) + 1, device=tokens.device)[None, :, None]
        last = ((actions != 0) * time).cummax(1).values
        return F.pad(value, (0, 0, 1, 0)).gather(1, last)
