"""Recurrent comparison and sum estimation from two aligned latent vectors."""

import torch
from torch import nn
from torch.nn import functional as F

from baseline.exchange import Exchange


class PairSolver(nn.Module):
    """Predict an order logit and a continuous sum estimate after each round."""

    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 96))
        self.slots = nn.Parameter(torch.randn(3, 96) * .2)
        self.decoder = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 2))
        self.core = Exchange(96)

    def _initial(self, left, right):
        if left.shape != right.shape or left.ndim != 2 or left.size(1) != 96 or not len(left):
            raise ValueError("expected two matching nonempty batches of width 96")
        pair = self.project(torch.stack((left, right), 1))
        answer = torch.zeros_like(pair[:, :1])
        return torch.cat((pair[:, :1], answer, pair[:, 1:]), 1) + self.slots

    def forward(self, left, right, rounds=4):
        if not 1 <= rounds <= 4:
            raise ValueError("expected one to four rounds")
        x = h = self._initial(left, right)
        states = []
        for i in range(rounds):
            h = self.core.step(x, h, i)
            states.append(h[:, 1])
        return self.decoder(torch.stack(states, 1))

    @staticmethod
    def objective(trace, greater, total):
        if trace.ndim != 3 or trace.size(2) != 2 or not trace.numel():
            raise ValueError("expected a batch of two-output traces")
        if greater.shape != (len(trace),) or total.shape != (len(trace),):
            raise ValueError("expected one comparison and sum per pair")
        order, estimate = trace.unbind(-1)
        comparison = F.binary_cross_entropy_with_logits(order, greater.to(order)[:, None].expand_as(order))
        regression = F.mse_loss(estimate, total.to(estimate)[:, None].expand_as(estimate))
        return comparison + regression / 16

    @torch.no_grad()
    def predict(self, left, right):
        """Stop stable pairs independently. Return predictions and one-based depths."""
        x = h = self._initial(left, right)
        ids = torch.arange(len(x), device=x.device)
        outputs = x.new_empty(len(x), 2)
        depths = torch.empty_like(ids)
        h = self.core.step(x, h, 0)
        previous = self.decoder(h[:, 1])
        for i in range(1, 4):
            h = self.core.step(x, h, i)
            current = self.decoder(h[:, 1])
            a, b = previous.unbind(-1)
            c, d = current.unbind(-1)
            done = (((a > 0) == (c > 0)) & (b.round() == d.round())
                    & ((a.sigmoid() - c.sigmoid()).abs() <= .1) & ((b - d).abs() <= .25))
            if i == 3:
                done.fill_(True)
            outputs[ids[done]] = current[done]
            depths[ids[done]] = i + 1
            keep = ~done
            if not keep.any():
                break
            x, h, ids, previous = x[keep], h[keep], ids[keep], current[keep]
        return outputs, depths
