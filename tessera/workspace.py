"""A shared retrieval space over frozen Reference observations."""
import re

import torch
from torch.nn.utils.rnn import pad_sequence
from torch import nn
from torch.nn import functional as F

from baseline.exchange import Exchange


class Spelling(nn.Module):
    """Add learned UTF-8 features only at unknown word positions."""

    def __init__(self):
        super().__init__()
        self.byte = nn.Embedding(257, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, 3, padding=1)
        self.out = nn.Linear(128, 128, bias=False)

    def forward(self, texts, vocab):
        if not isinstance(texts, (list, tuple)) or not texts:
            raise ValueError("expected a batch of utterances")
        unknown = {}
        ids, positions = [], []
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("expected nonempty utterances")
            words = re.findall(r'\w+|[^\w\s]', text.casefold())
            ids.append(torch.tensor([vocab.get(w, 1) for w in words]))
            positions.append(torch.tensor([0 if w in vocab else unknown.setdefault(w, len(unknown)+1)
                                           for w in words]))
        device = self.byte.weight.device
        user = pad_sequence(ids, batch_first=True).to(device)
        tokens = torch.stack((torch.zeros_like(user), user), 1)
        if not unknown:
            return tokens, None
        raw = [torch.tensor(list(w.encode())) + 1 for w in unknown]
        data = pad_sequence(raw, batch_first=True).to(device)
        value = self.conv(self.byte(data).transpose(1, 2))
        pooled = value.masked_fill(data[:, None] == 0, -torch.inf).amax(-1)
        table = F.pad(self.out(pooled), (0, 0, 1, 0))
        return tokens, table[pad_sequence(positions, batch_first=True).to(device)]


class Workspace(nn.Module):
    """Project three observation types into four slots with one shared update."""

    def __init__(self, reference, *, ordered=False):
        super().__init__()
        self.seed = reference.seed
        self.adapters = nn.ModuleDict({
            name: nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * 64))
            for name, width in (
                ("speech", 6 * 256),
                ("text", 2 * reference.memory.dialogue.slot.size(-1)),
                ("record", 16 * 96),
            )
        })
        self.core = Exchange(64)
        self.read = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64))
        self.ordered = ordered
        if ordered:
            self.token = nn.Linear(reference.memory.dialogue.slot.size(-1), 128, bias=False)
            self.context = nn.Conv1d(128, 256, 3, padding=1)
            self.write = nn.Linear(128, 256, bias=False)

    @staticmethod
    def alignment(left, right):
        """Symmetric contrastive loss for paired rows in the same order."""
        if left.ndim != 2 or left.shape != right.shape or len(left) < 2:
            raise ValueError("expected at least two aligned pairs")
        scores = left @ right.T / .05
        ids = torch.arange(len(left), device=left.device)
        return .5 * (F.cross_entropy(scores, ids) + F.cross_entropy(scores.T, ids))

    def forward(self, kind, features, *, sequence=None, spelling=None):
        slots = self.adapters[kind](features)
        if self.ordered and kind == "text":
            if sequence is None:
                raise ValueError("ordered text requires token embeddings and a padding mask")
            words, valid = sequence
            if (words.ndim != 3 or len(words) != len(features)
                    or valid.shape != words.shape[:2] or valid.dtype != torch.bool
                    or not valid.any(1).all()):
                raise ValueError("expected one nonempty masked word sequence per example")
            tokens = self.token(words)
            if spelling is not None:
                if spelling.shape != tokens.shape:
                    raise ValueError("expected one spelling vector per token")
                tokens = tokens + spelling
            tokens = tokens.masked_fill(~valid[..., None], 0)
            value, gate = self.context(tokens.transpose(1, 2)).chunk(2, 1)
            summary = (value * gate.sigmoid() * valid[:, None]).sum(2)
            slots = slots + self.write(summary / valid.sum(1, keepdim=True).sqrt())
        slots = slots.reshape(len(features), 4, 64)
        h = self.core.step(slots, slots, 0)
        return F.normalize(self.read(h.flatten(1)), dim=-1)

    @staticmethod
    @torch.no_grad()
    def features(reference, kind, *inputs):
        if reference.training:
            raise ValueError("use an evaluation-mode reference")
        if kind == "speech":
            grid = reference.grid
            slots = grid._clip(*inputs).unflatten(0, (-1, 12)) + grid.pos
            history = grid.core(slots).flatten(2)
            return (grid.pool(history).transpose(1, 2).softmax(-1) @ history).flatten(1)
        if kind == "record":
            return reference.language.solve(*inputs, rounds=4).flatten(1)
        if kind == "text":
            tokens, = inputs
            dialogue = reference.memory.dialogue
            if (tokens.ndim != 3 or tokens.size(1) != 2 or not len(tokens)
                    or tokens.dtype not in (torch.int16, torch.int32, torch.int64)
                    or not tokens[:, 1].any(-1).all()):
                raise ValueError("expected integer speaker pairs with nonempty user text")
            words = dialogue.word(tokens[:, 1].long())
            event = dialogue.encode(tokens[:, None])
            return torch.cat((words, dialogue.core(event)[:, 0].mean(1)), -1)
        raise ValueError("unknown observation type")

    def _encode(self, reference, kind, *inputs, spelling=None):
        if self.seed != reference.seed:
            raise ValueError("workspace and reference seeds must match")
        features = self.features(reference, kind, *inputs)
        sequence = None
        if self.ordered and kind == "text":
            user = inputs[0][:, 1].long()
            weight = reference.memory.dialogue.word.weight.detach()
            sequence = F.embedding(user, weight), user.ne(0)
        return self(kind, features, sequence=sequence, spelling=spelling)

    def speech(self, reference, video, audio):
        return self._encode(reference, "speech", video, audio)

    def text(self, reference, tokens, *, spelling=None):
        return self._encode(reference, "text", tokens, spelling=spelling)

    def record(self, reference, ids):
        return self._encode(reference, "record", ids)

    def save(self, path, *, seed):
        if self.seed is not None and seed != self.seed:
            raise ValueError("cannot relabel a calibrated workspace")
        torch.save(dict(seed=seed, state=self.state_dict()), path)

    @classmethod
    def load(cls, path, reference, *, seed, ordered=False):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["seed"] != seed or reference.seed not in (None, seed):
            raise ValueError("workspace and reference seeds must match")
        model = cls(reference, ordered=ordered)
        model.load_state_dict(data["state"])
        return model.to(reference.grid.pos.device).eval()
