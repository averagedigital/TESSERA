"""Parallel dialogue state prediction over a fixed field vocabulary."""
import torch
from torch import nn
from torch.nn import functional as F

from loops.situation import Situation


class Dialogue(nn.Module):
    """Encode previous system and current user tokens, with zero used for padding."""

    def __init__(self, vocabulary, sizes, d=384):
        super().__init__()
        if not sizes or min(sizes) < 1:
            raise ValueError("each field needs at least one class")
        self.word = nn.EmbeddingBag(vocabulary, d, padding_idx=0, mode="sum")
        self.embed = nn.Sequential(nn.LayerNorm(2*d), nn.Linear(2*d, d), nn.GELU(),
                                   nn.Linear(d, len(sizes)*d))
        self.slot = nn.Parameter(torch.randn(len(sizes), d) * .2)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, max(sizes))
        self.register_buffer("invalid", torch.arange(max(sizes))[None] >= torch.tensor(sizes)[:, None])
        self.core = Situation(d)

    def encode(self, tokens):
        if tokens.ndim != 4 or tokens.size(2) != 2:
            raise ValueError("expected [batch, turns, two speakers, tokens]")
        b, t = tokens.shape[:2]
        utterances = self.word(tokens.flatten(0, 2).long()).view(b, t, -1)
        return self.embed(utterances).view(b, t, *self.slot.shape) + self.slot

    def decode(self, slots):
        scores = self.head(self.norm(slots))
        return scores.masked_fill(self.invalid, torch.finfo(scores.dtype).min)

    def forward(self, tokens):
        return self.decode(self.core(self.encode(tokens)))

    @torch.no_grad()
    def step(self, tokens, state=None):
        """Read one turn. Start a new dialogue by passing None."""
        output, state = self.core.step(self.encode(tokens[:, None])[:, 0], state)
        return self.decode(output), state


def correction_loss(logits, targets, teacher_logits):
    """Fine-tune a tracker on corrections while preserving its prior predictions.

    Supply [batch, turns, fields, classes] logits from the student and its
    frozen starting checkpoint. Targets use -1 for padding and 0 for empty.
    Only transitions between distinct nonempty values count as corrections.
    """
    if logits.ndim != 4 or teacher_logits.shape != logits.shape or targets.shape != logits.shape[:-1]:
        raise ValueError("expected aligned dialogue logits and per-field targets")
    previous = F.pad(targets[:, :-1], (0, 0, 1, 0))
    changed = (previous > 0) & (targets > 0) & (previous != targets)
    teacher = (teacher_logits.detach().float() / 2).softmax(-1)
    scores = logits.float()
    divergence = F.kl_div((scores / 2).log_softmax(-1), teacher, reduction="none").sum(-1)
    weight = torch.where(targets == 0, .12, 1.) * ((targets >= 0) & ~changed)
    anchor = 4 * (divergence * weight).sum() / weight.sum().clamp_min(1)

    def score(labels):
        return scores.gather(-1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)

    ce = F.cross_entropy(scores.flatten(0, 2), targets.flatten(), ignore_index=-1, reduction="none")
    penalty = F.softplus(1 + score(previous) - score(targets))
    correction = ((ce.view_as(targets) + penalty) * changed).sum() / changed.sum().clamp_min(1)
    return anchor + .05 * correction
