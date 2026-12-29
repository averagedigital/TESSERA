"""Experimental fixed-size state for streams of encoded observations."""
import torch
from torch import nn

from baseline.exchange import Exchange


class Situation(nn.Module):
    """Read each slot in parallel after integrating the current and preceding events."""

    def __init__(self, d, concepts=32):
        super().__init__()
        self.previous = nn.Linear(d, d, bias=False)
        self.dictionary = nn.Parameter(torch.randn(concepts, d) * .2)
        self.keys = nn.LayerNorm(d)
        self.memory = nn.GRU(d, d, batch_first=True)
        self.core = Exchange(d)
        self.scale = nn.Parameter(torch.tensor(.1))

    def _run(self, x, previous, hidden):
        b, t, slots, d = x.shape
        z = x + self.previous(previous)
        weights = (self.keys(z) @ self.dictionary.T).softmax(-1)
        z = z + weights @ self.dictionary
        sequence = z.transpose(1, 2).reshape(b * slots, t, d)
        initial = None if hidden is None else hidden.reshape(1, b * slots, d)
        history, final = self.memory(sequence, initial)
        h = history.view(b, slots, t, d).transpose(1, 2).reshape(b * t, slots, d)
        return h, final.view(b, slots, d)

    def _refine(self, h, stop=None):
        first = self.core.step(h, h, 0)
        if stop is not None:
            result = h + self.scale * (first - h)
            done = stop(h, result)
            if done.shape != (len(h),) or done.dtype != torch.bool or done.device != h.device:
                raise ValueError("stop must return one boolean per stream on the input device")
            active = (~done).nonzero().flatten()
            if active.numel():
                source = h[active]
                second = self.core.step(source, first[active], 1)
                result[active] = source + self.scale * (second - source)
            return result, 2 - done.long()
        second = self.core.step(h, first, 1)
        return h + self.scale * (second - h), h.new_full((len(h),), 2, dtype=torch.long)

    def forward(self, x):
        """Train on [batch, time, slots, features] without looking ahead."""
        return self.sequence(x)[0]

    def sequence(self, x, stop=None):
        """Refine a sequence. The optional stop callback sees flattened batch and time."""
        previous = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), 1)
        result, depth = self._refine(self._run(x, previous, None)[0], stop)
        return result.reshape_as(x), depth.view(x.shape[:2])

    @torch.no_grad()
    def update(self, event, state=None):
        """Consume one [batch, slots, features] event. Pass None for a new stream."""
        if state is None:
            previous, hidden = torch.zeros_like(event), None
        else:
            previous, hidden = state
            if previous.shape != event.shape or hidden.shape != event.shape:
                raise ValueError("state and event shapes must agree")
        _, final = self._run(event[:, None], previous[:, None], hidden)
        return event.clone(), final

    @torch.no_grad()
    def read(self, state, stop=None):
        """Return slots and depths. Treat both inputs to stop(initial, first) as read-only."""
        return self._refine(state[1], stop)

    def step(self, event, state=None):
        """Update and immediately read every stream at full depth."""
        state = self.update(event, state)
        return self.read(state)[0], state
