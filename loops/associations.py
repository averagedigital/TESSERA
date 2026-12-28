"""Role-conditioned writes into a fixed set of candidate associations."""
import torch
from torch import nn
from torch.nn import functional as F


class Binding(nn.Module):
    """Update independent relations with evidence from two observation channels."""

    def __init__(self, d):
        super().__init__()
        self.route = nn.Linear(d, 4)

    def _write(self, context, evidence):
        if evidence.shape[:-2] != context.shape[:-1] or evidence.size(-2) != 2:
            raise ValueError("expected two channels per relation")
        logits = self.route(context)
        retain, left, right = logits[..., :3].softmax(-1).split(1, -1)
        value = left * evidence[..., 0, :] + right * evidence[..., 1, :]
        return retain, value, F.softplus(logits[..., 3:])

    def step(self, context, evidence, state=None):
        """Read a single event and return candidate scores and new associations."""
        retain, value, gain = self._write(context, evidence)
        if state is not None:
            if state.shape != value.shape:
                raise ValueError("state must match relation and candidate dimensions")
            value = value + retain * state
        return gain * value, value

    def forward(self, context, evidence):
        """Batched causal training for short [batch, time, relations, features] streams."""
        retain, value, gain = self._write(context, evidence)
        t = context.size(1)
        if retain.dtype in (torch.float16, torch.bfloat16):
            retain = retain.float()
        log = retain.squeeze(-1).transpose(1, 2).clamp_min(torch.finfo(retain.dtype).tiny).log().cumsum(-1)
        future = torch.ones(t, t, dtype=torch.bool, device=context.device).triu(1)
        weights = (log.unsqueeze(-1) - log.unsqueeze(-2)).masked_fill(future, -torch.inf).exp()
        return gain * (weights.to(value.dtype) @ value.transpose(1, 2)).transpose(1, 2)
