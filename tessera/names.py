"""Track fixed relations whose values are spans from an open vocabulary."""
import re
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from baseline.exchange import Exchange


def _words(text):
    return re.findall(r"\w+|[^\w\s]", text.casefold())


class NameState(NamedTuple):
    values: dict
    hidden: torch.Tensor


class NameMemory(nn.Module):
    """The caller owns one NameState per dialogue."""

    def __init__(self, vocab, fields):
        super().__init__()
        if not fields or len(set(fields)) != len(fields):
            raise ValueError("expected distinct field names")
        if sorted(vocab.values()) != list(range(2, len(vocab) + 2)):
            raise ValueError("invalid name vocabulary")
        self.vocab = vocab
        self.fields = tuple(fields)
        self.word = nn.Embedding(len(vocab) + 2, 48, padding_idx=0)
        self.speaker = nn.Embedding(3, 48, padding_idx=0)
        self.local = nn.Conv1d(48, 48, 5, padding=2)
        self.slots = nn.Parameter(torch.randn(len(fields), 48) * .2)
        self.act = nn.Linear(48, 2 + len(fields))
        self.norm = nn.LayerNorm(48)
        self.copy = nn.Linear(48, len(fields))
        self.width = nn.Linear(48, 12)
        self.core = Exchange(48)
        self.context = nn.GRU(48, 48, batch_first=True)

    def forward(self, x, hidden=None):
        """Return action logits, token length logits and recurrent state."""
        words, roles = x.unbind(-1)
        valid = roles.ne(0)
        if not valid.any(1).all():
            raise ValueError("expected at least one token per turn")
        w = self.word(words.masked_fill(~valid, 0)) + self.speaker(roles)
        w = w + F.gelu(self.local(w.transpose(1, 2)).transpose(1, 2))
        n = len(self.fields)
        average = (w * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        context, hidden = self.context(average[:, None], hidden)
        h = initial = torch.cat((self.slots[None] + context, w), 1)
        mask = F.pad(valid, (n, 0), value=True)
        for i in range(2):
            h = self.core.step(initial, h, i, valid=mask)
        h = self.norm(h)
        copy = self.copy(h[:, n:]).transpose(1, 2).masked_fill(~valid[:, None], -torch.inf)
        return torch.cat((self.act(h[:, :n]), copy), 2), self.width(h[:, n:]), hidden

    def resolve(self, previous, user, actions, lengths, state=None):
        """Keep, clear, link to a prior field, or copy a span from one speaker."""
        left, right = _words(previous), _words(user)
        prior = {} if state is None else state
        result = dict(prior)
        if result.keys() - set(self.fields):
            raise ValueError("unexpected field in name state")
        for field, action, length in zip(self.fields, actions, lengths, strict=True):
            if action == 0:
                continue
            if action == 1:
                result.pop(field, None)
                continue
            if 2 <= action < 2 + len(self.fields):
                source = self.fields[action - 2]
                if source in prior:
                    result[field] = prior[source]
                else:
                    result.pop(field, None)
                continue
            start = action - 2 - len(self.fields)
            if not 0 <= start < len(left) + len(right) or not 1 <= length <= 12:
                raise ValueError("invalid name span")
            if start < len(left):
                result[field] = " ".join(left[start:start + length])
            else:
                start -= len(left)
                result[field] = " ".join(right[start:start + length])
        return result

    @torch.no_grad()
    def update(self, previous, user, state=None):
        """Process the previous system message and the current user message."""
        tokens = [(self.vocab.get(w, 1), role)
                  for role, text in enumerate((previous, user), 1) for w in _words(text)]
        if not tokens:
            raise ValueError("expected a nonempty turn")
        values, hidden = (None, None) if state is None else state
        logits, widths, hidden = self(torch.tensor([tokens], device=self.slots.device), hidden)
        actions = logits.argmax(-1)
        starts = (actions - 2 - len(self.fields)).clamp_min(0)
        lengths = widths.argmax(-1).gather(1, starts) + 1
        result = self.resolve(previous, user, actions[0].tolist(), lengths[0].tolist(), values)
        return NameState(result, hidden)

    @classmethod
    def load(cls, path, *, seed):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["seed"] != seed:
            raise ValueError("name memory and reference seeds must match")
        model = cls(data["vocab"], data["fields"])
        model.load_state_dict(data["state"])
        return model.eval()
