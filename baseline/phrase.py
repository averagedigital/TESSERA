"""Parallel description of eight ordered, padded fields."""

import torch
from torch import nn
from torch.nn import functional as F

from baseline.parallel_text import ParallelText


class PhraseText(ParallelText):
    """Select a sentence plan and copy related source words with a common shift."""

    def __init__(self, vocab, max_length):
        if vocab < 5:
            raise ValueError("reserve IDs 0 through 3 and at least one word")
        super().__init__(vocab, 96, max_length)
        D = self.query.size(-1)
        tgt = max_length
        self.route = nn.Linear(D, 4)
        self.story = nn.Parameter(torch.randn(4, tgt, D) * 0.35)
        self.style = nn.Parameter(torch.randn(4, D) * 0.4)
        self.field = nn.Linear(D, D)
        self.skip = nn.Linear(2 * D, 1)
        self.relative = nn.Linear(3, D)
        self.register_buffer("time", torch.arange(tgt))
        self.register_buffer("offset", torch.arange(12))

    def _candidates(self, h, x, all_plans):
        h = self.final(h)
        summary = h.mean(1)
        route = self.route(summary)
        plans = (
            torch.arange(4, device=h.device)[None]
            if all_plans
            else route.argmax(1, keepdim=True)
        )
        context = summary[:, None] + self.style[plans]
        length = self.length(context)
        dist = length.float().softmax(-1)
        remaining = dist.flip(-1).cumsum(-1).flip(-1)
        avg = (dist * (1 + self.time)).sum(-1, keepdim=True)
        timing = torch.stack(
            (
                ((self.time + 0.5) / avg).clamp_max(2),
                remaining,
                (avg - self.time - 1).tanh(),
            ),
            -1,
        )
        q = (
            self.query
            + self.story[plans]
            + self.plan(context)[:, :, None]
            + self.relative(timing)
        )
        z = (
            q
            + (
                q @ self.project(h).transpose(1, 2)[:, None] / h.size(-1) ** 0.5
            ).softmax(-1)
            @ h[:, None]
        )
        local = self.mix((z * remaining[..., None]).flatten(0, 1).transpose(1, 2))
        z = self.output_norm(z + local.transpose(1, 2).reshape_as(z))
        valid = x.reshape(-1, 8, 12).ne(0)
        facts = (self.encode(x).unflatten(1, (8, 12)) * valid[..., None]).sum(2)
        facts = facts / valid.sum(-1, keepdim=True).clamp_min(1)
        onset = self.field(facts)[:, None] @ z.transpose(-1, -2) / h.size(-1) ** 0.5
        a, b = torch.broadcast_tensors(facts[:, None], context[:, :, None])
        skip = self.skip(torch.cat((a, b), -1))
        starts = torch.cat((onset, skip), -1).float()
        # One start distribution per fact. Every word inherits the same shift.
        t = self.time[:, None] - self.offset
        mass = starts.softmax(-1)[:, :, :, t.clamp_min(0)] * t.ge(0)
        mass = mass.transpose(2, 3).flatten(3) * x[:, None, None].ge(4)
        total = mass.sum(-1, keepdim=True)
        keep = (-2 * total).exp()
        copy = mass * (-torch.expm1(-2 * total) / total.clamp_min(1e-20))
        logits = self.out(z).float()
        logits[..., 0] = -1e9
        logits[..., 2:4] = -1e9
        return route, length, starts, logits.softmax(-1), keep, copy

    def read(self, h, x):
        _, length, _, base, keep, copy = self._candidates(h, x, False)
        p = base[:, 0] * keep[:, 0]
        p.scatter_add_(2, x[:, None].expand_as(copy[:, 0]), copy[:, 0])
        return p.clamp_min(1e-30).log(), length[:, 0]

    def loss(self, x, y, rounds=4):
        """Assign each complete reference to plans without teacher inputs."""
        if y.shape != (len(x), len(self.query)) or y.dtype != torch.long:
            raise ValueError("expected padded token targets")
        if (y[:, 0] == 0).any() or ((y[:, 1:] != 0) & (y[:, :-1] == 0)).any():
            raise ValueError("targets must be nonempty and right padded")
        if ((y == 2) | (y == 3) | (y < 0) | (y >= self.words.num_embeddings)).any():
            raise ValueError("invalid output symbol")
        h = self.solve(x, rounds=rounds)
        route, length, starts, base, keep, copy = self._candidates(h, x, True)
        targets = y[:, None, :, None].expand(-1, route.size(1), -1, 1)
        p = keep * base.gather(3, targets)
        p = p + (copy * (x[:, None, None] == targets)).sum(3, keepdim=True)
        mask = y.ne(0)
        n = mask.sum(-1, keepdim=True)
        words = -(p.squeeze(-1).clamp_min(1e-30).log() * mask[:, None]).sum(-1) / n
        size = (
            -length.log_softmax(-1)
            .gather(2, (n - 1).expand_as(route)[..., None])
            .squeeze(2)
        )
        # Learn the first exact mention, or the null slot for a paraphrased field.
        facts = x.reshape(-1, 8, 12)
        windows = F.pad(y, (0, 11)).unfold(1, 12, 1)
        same = ((windows[:, None] == facts[:, :, None]) | facts[:, :, None].eq(0)).all(
            -1
        )
        first = same.int().argmax(-1).masked_fill(~same.any(-1), y.size(1))
        present = facts.ne(0).any(-1)
        align = -starts.log_softmax(-1).gather(
            3, first[:, None, :, None].expand_as(starts[..., :1])
        )
        spans = (align.squeeze(-1) * present[:, None]).sum(-1) / present.sum(
            -1, keepdim=True
        )
        cost = words + 0.3 * size + 0.3 * spans
        with torch.no_grad():
            weights = (-cost / 0.1).softmax(1)
            for _ in range(4):
                weights = F.normalize(weights, p=1, dim=0)
                weights = F.normalize(weights, p=1, dim=1)
        return ((cost - 0.15 * route.log_softmax(1)) * weights).sum(1).mean()
