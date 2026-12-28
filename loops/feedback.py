"""Experimental Exchange feedback between consecutive observations."""
import torch
from torch import nn

from loops.situation import Situation


class Feedback(nn.Module):
    """Emit the answer before choosing which refinements affect the next event."""

    def __init__(self, d):
        super().__init__()
        self.core = Situation(d)
        self.gate = nn.Linear(2 * d, 1)

    def _event(self, event, state, mode):
        previous, hidden = (torch.zeros_like(event), None) if state is None else state
        if previous.shape != event.shape or (hidden is not None and hidden.shape != event.shape):
            raise ValueError("state and event shapes must agree")
        raw, _ = self.core._run(event[:, None], previous[:, None], hidden)
        answer, _ = self.core._refine(raw)
        if mode == "selective":
            delta = answer - raw
            probability = self.gate(torch.cat((raw, delta), -1)).sigmoid()
            written = probability >= .5
            # Hard decisions in the forward pass, sigmoid gradients during training.
            saved = torch.where(written, answer, raw) + (probability - probability.detach()) * delta
        elif mode in ("full", "current"):
            written = torch.full_like(raw[..., :1], mode == "full", dtype=torch.bool)
            saved = answer if mode == "full" else raw
        else:
            raise ValueError("mode must be current, full or selective")
        return answer, (event, saved), written.squeeze(-1)

    def forward(self, sequence, mode):
        """Train on [batch, time, slots, features] observations."""
        if mode == "current":
            return self.core(sequence)
        state = None
        outputs = []
        for event in sequence.unbind(1):
            answer, state, _ = self._event(event, state, mode)
            outputs.append(answer)
        return torch.stack(outputs, 1)

    @torch.no_grad()
    def step(self, event, state, mode):
        """Pass None initially. Return answer, next state and a per-slot write mask."""
        answer, (_, saved), written = self._event(event, state, mode)
        return answer, (event.clone(), saved.clone()), written
