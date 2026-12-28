"""Optional per-field reserve of post-Exchange states for streaming dialogue."""
import torch
from torch import nn


class FactMemory(nn.Module):
    """Learn write evidence from encoded events and the live Dialogue readout."""

    def __init__(self, d=384):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(2*d), nn.Linear(2*d, 64), nn.GELU(), nn.Linear(64, 5))

    def forward(self, event, slots):
        """Logits for unrelated, assignment, replacement, confirmation and clear."""
        return self.net(torch.cat((event, slots), -1))

    @staticmethod
    def update(live, empty, probabilities, state=None):
        """Update independent reserves and select the latent slots to decode."""
        shape = live.shape[:2]
        if (live.ndim != 3 or empty.shape != shape or empty.dtype != torch.bool
                or probabilities.shape != (*shape, 5)):
            raise ValueError("expected aligned slots, empty masks and five action probabilities")
        if state is None:
            saved = torch.zeros_like(live)
            valid = locked = recalled = torch.zeros_like(empty)
        else:
            saved, valid, locked, recalled = state
            if saved.shape != live.shape or any(x.shape != shape for x in (valid, locked, recalled)):
                raise ValueError("reserve and live slots must agree")

        change = ~empty & (probabilities[..., 2] >= .7)
        clear = empty & (probabilities[..., 4] > .5)
        evidence = probabilities[..., 1:4].sum(-1) >= .85
        write = change | (~empty & evidence & ~locked)
        locked = (locked | change) & ~clear
        valid = (valid | write) & ~clear
        saved = torch.where(write[..., None], live, saved).masked_fill(clear[..., None], 0)
        # Keep the live answer until the field disappears, then recall until a new write.
        recalled = valid & (recalled | empty) & ~write
        return torch.where(recalled[..., None], saved, live), (saved, valid, locked, recalled)

    @torch.no_grad()
    def step(self, model, tokens, state=None):
        """Consume one turn using a matching Dialogue and a separate reserve."""
        history, reserve = (None, None) if state is None else state
        event = model.encode(tokens[:, None])[:, 0]
        live, history = model.core.step(event, history)
        empty = model.decode(live).softmax(-1).argmax(-1) == 0
        slots, reserve = self.update(live, empty, self(event, live).softmax(-1), reserve)
        return model.decode(slots), (history, reserve)
