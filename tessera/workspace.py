"""A shared retrieval space over frozen Reference observations."""
import torch
from torch import nn
from torch.nn import functional as F

from baseline.exchange import Exchange


class Workspace(nn.Module):
    """Project three observation types into four slots with one shared update."""

    def __init__(self, reference):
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

    @staticmethod
    def alignment(left, right):
        """Symmetric contrastive loss for paired rows in the same order."""
        if left.ndim != 2 or left.shape != right.shape or len(left) < 2:
            raise ValueError("expected at least two aligned pairs")
        scores = left @ right.T / .05
        ids = torch.arange(len(left), device=left.device)
        return .5 * (F.cross_entropy(scores, ids) + F.cross_entropy(scores.T, ids))

    def forward(self, kind, features):
        slots = self.adapters[kind](features).reshape(len(features), 4, 64)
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

    def _encode(self, reference, kind, *inputs):
        if self.seed != reference.seed:
            raise ValueError("workspace and reference seeds must match")
        return self(kind, self.features(reference, kind, *inputs))

    def speech(self, reference, video, audio):
        return self._encode(reference, "speech", video, audio)

    def text(self, reference, tokens):
        return self._encode(reference, "text", tokens)

    def record(self, reference, ids):
        return self._encode(reference, "record", ids)

    def save(self, path, *, seed):
        if self.seed is not None and seed != self.seed:
            raise ValueError("cannot relabel a calibrated workspace")
        torch.save(dict(seed=seed, state=self.state_dict()), path)

    @classmethod
    def load(cls, path, reference, *, seed):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["seed"] != seed or reference.seed not in (None, seed):
            raise ValueError("workspace and reference seeds must match")
        model = cls(reference)
        model.load_state_dict(data["state"])
        return model.to(reference.grid.pos.device).eval()
