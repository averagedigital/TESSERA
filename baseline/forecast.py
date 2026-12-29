"""Experimental next-utterance content-word prediction from observed turns."""
import re

import torch
from torch import nn

from loops.situation import Situation


class WordForecast(nn.Module):
    """Use a Situation core and a decaying record of recently observed words."""

    def __init__(self, vocabulary):
        super().__init__()
        self.vocabulary = tuple(vocabulary)
        if (len(self.vocabulary) != 12286 or len(set(self.vocabulary)) != 12286
                or not all(isinstance(w, str) and re.fullmatch("[a-z0-9]+", w) for w in self.vocabulary)):
            raise ValueError("expected 12286 distinct lowercase alphanumeric words")
        self.vocab = {w: i for i, w in enumerate(self.vocabulary, 2)}
        self.words = self.vocabulary[50:2098]
        self.word = nn.Embedding(12288, 48, padding_idx=0)
        self.speaker = nn.Embedding(2, 48)
        self.pos = nn.Parameter(torch.randn(32, 2, 48) * .05)
        self.out = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, len(self.words)))
        self.core = Situation(48)
        self.strength = nn.Linear(96, 2)
        nn.init.zeros_(self.strength.weight)
        nn.init.zeros_(self.strength.bias)
        lag = torch.arange(32)[:, None] - torch.arange(32)
        self.register_buffer("decay", torch.where(lag > 0, .75 ** lag.clamp_min(0), 0.),
                             persistent=False)

    def tokens(self, turns):
        """Encode one chronological sequence as [turns, 48] on the model device."""
        if isinstance(turns, str) or not 1 <= len(turns) <= 32:
            raise ValueError("expected one to 32 utterances")
        rows = []
        for turn in turns:
            if not isinstance(turn, str):
                raise ValueError("expected text utterances")
            ids = [self.vocab.get(w, 1) for w in re.findall("[a-z0-9]+", turn.lower())[:48]]
            rows.append(ids + [0] * (48 - len(ids)))
        return torch.tensor(rows, device=self.pos.device)

    def forward(self, tokens, roles):
        """Predict the next turn at each position. User is 0 and system is 1."""
        if (tokens.ndim != 3 or tokens.size(2) != 48 or not tokens.size(0)
                or not 1 <= tokens.size(1) <= 32 or roles.shape != tokens.shape[:2]
                or tokens.dtype not in (torch.int32, torch.int64)
                or roles.dtype not in (torch.int32, torch.int64)
                or tokens.device != roles.device or tokens.device != self.pos.device
                or tokens.min() < 0 or tokens.max() >= self.word.num_embeddings
                or roles.min() < 0 or roles.max() > 1):
            raise ValueError("invalid token or speaker batch")
        n = tokens.size(1)
        text = self.word(tokens).sum(2) / tokens.ne(0).sum(2, keepdim=True).clamp_min(1)
        slots = torch.stack((text, self.speaker(roles)), 2) + self.pos[:n]
        h = self.core(slots).flatten(2)
        logits = self.out(h)
        # Input IDs start at two. Exclude the 50 most frequent words and all OOVs.
        ids = tokens.long() - 52
        ids = ids.masked_fill((ids < 0) | (ids >= len(self.words)), len(self.words))
        present = logits.new_zeros((*roles.shape, len(self.words) + 1))
        present.scatter_(2, ids, 1.)
        present = present[:, :, :-1]
        previous = self.decay[:n, :n] @ present
        now, past = self.strength(h).chunk(2, -1)
        return logits + now * present + past * previous

    def save(self, path):
        torch.save(dict(format="tessera-forecast-1", vocabulary=self.vocabulary,
                        state=self.state_dict()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data.get("format") != "tessera-forecast-1":
            raise ValueError("unknown forecast checkpoint")
        model = cls(data["vocabulary"])
        model.load_state_dict(data["state"])
        return model.eval()
