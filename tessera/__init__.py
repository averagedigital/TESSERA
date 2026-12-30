"""Restored speech, persistent dialogue and parallel language profiles."""
from pathlib import Path

import torch
from torch import nn

from baseline.aligned_text import AlignedText
from baseline.stream import Stream
from loops.grid_speech import GridSpeech
from tessera.names import NameMemory
from tessera.workspace import Spelling, Workspace


class Reference(nn.Module):
    """Three calibrated profiles. Persistent dialogue state belongs to the caller."""

    def __init__(self, grid, *, cutoff):
        super().__init__()
        if not 0 < cutoff < 1:
            raise ValueError("invalid speech cutoff")
        self.seed = None
        self.workspace = None
        self.names = None
        self.spelling = None
        self.grid = grid
        self.cutoff = cutoff
        self.memory = None
        self.language = None

    def attach_memory(self, memory):
        if self.memory is not None or memory.revision is None:
            raise ValueError("attach one consolidated dialogue tracker")
        self.memory = memory

    def attach_language(self, language):
        if self.memory is None or self.language is not None:
            raise ValueError("attach language once after memory")
        self.language = language

    def embed_text(self, texts):
        """Encode raw user utterances before unknown words lose their spelling."""
        if self.spelling is None:
            raise ValueError("open text requires spelling weights")
        tokens, spelling = self.spelling(texts, self.memory.vocab)
        return self.workspace.text(self, tokens, spelling=spelling)

    def recognize(self, video, audio):
        return self.grid.adaptive(video, audio, cutoff=self.cutoff)

    def turn(self, tokens, state=None):
        if self.memory is None:
            raise ValueError("dialogue tracker is missing")
        return self.memory.step(tokens, state, adaptive=True)

    def generate(self, tokens):
        if self.language is None:
            raise ValueError("language model is missing")
        return self.language.generate(tokens, rounds=4, blank_penalty=1.)

    @classmethod
    def load(cls, folder, seed, *, workspace=False, names=False):
        """Load a complete reference from the original three checkpoint formats."""
        thresholds = {17: .73, 29: .82, 41: .80}
        if seed not in thresholds:
            raise ValueError("no calibrated speech profile for this seed")
        if not isinstance(workspace, bool) and workspace not in ("ordered", "open"):
            raise ValueError("workspace must be False, True, 'ordered' or 'open'")
        root = Path(folder)
        grid = GridSpeech()
        grid.load_state_dict(torch.load(root / "grid_speech" / f"av-{seed}.pt",
                                        map_location="cpu", weights_only=True))
        model = cls(grid, cutoff=thresholds[seed])
        model.seed = seed
        model.attach_memory(Stream.load(root / "stream" / f"consolidated-{seed}.pt"))
        data = torch.load(root / "aligned" / f"aligned-{seed}.pt",
                          map_location="cpu", weights_only=True)
        model.vocabulary = tuple(data["vocab"])
        language = AlignedText(len(model.vocabulary), data["model"]["query"].size(0),
                               len(data["classes"]))
        language.load_state_dict(data["model"])
        model.attach_language(language)
        if workspace:
            prefix = "shared" if workspace is True else "ordered"
            model.workspace = Workspace.load(root / f"{prefix}-{seed}.pt", model,
                                             seed=seed, ordered=prefix == "ordered")
        if workspace == "open":
            data = torch.load(root / f"spelling-{seed}.pt", map_location="cpu", weights_only=True)
            if data["seed"] != seed:
                raise ValueError("spelling and reference seeds must match")
            model.spelling = Spelling()
            model.spelling.load_state_dict(data["state"])
        if names:
            model.names = NameMemory.load(root / f"names-{seed}.pt", seed=seed)
        return model.eval()
