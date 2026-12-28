"""Non-autoregressive CTC generation from eight latent field representations."""

import torch
from torch import nn
from torch.nn import functional as F

from baseline.parallel_text import ParallelText


def align_mentions(logits, widths, blank_penalty):
    """Choose distinct positions for the two predicted nonempty mentions."""
    scores = logits.clone()
    scores[:, :, 0] -= blank_penalty
    scores[:, :, 2:4] = -torch.inf
    best, tokens = scores.max(-1)
    gain = (logits[:, :, 2:4] - best[:, :, None]).masked_fill(widths[:, None] == 0, 0)
    joint = gain[:, :, 0, None] + gain[:, None, :, 1]
    joint.diagonal(dim1=1, dim2=2).fill_(-torch.inf)
    pair = joint.flatten(1).argmax(1)
    n = logits.size(1)
    pos = torch.arange(n, device=logits.device)
    for i, index in enumerate((pair // n, pair % n)):
        active = (pos == index[:, None]) & (widths[:, i, None] > 0)
        tokens = torch.where(active, 2 + i, tokens)
    return tokens


def _compact(ids, length):
    live = ids.ne(0)
    positions = live.long().cumsum(1) - 1
    # Reserve the last column for padding and overflow.
    out = ids.new_zeros(len(ids), length + 1)
    out.scatter_(1, positions.masked_fill(~live, length).clamp_max(length), ids)
    return out[:, :length]


def collapse(path, mentions):
    """Merge consecutive labels, remove blanks and expand predicted token spans."""
    path = path.masked_fill(path == F.pad(path[:, :-1], (1, 0)), 0)
    spans = F.pad(path[:, :, None], (0, mentions.size(-1) - 1))
    for i, words in enumerate(mentions.unbind(1)):
        spans = torch.where((path == 2 + i)[:, :, None], words[:, None], spans)
    return _compact(spans.flatten(1), path.size(1))


def _targets(facts, y):
    for i, words in enumerate(facts.unbind(1)):
        mask = words.ne(0)
        size = mask.sum(-1, keepdim=True)
        windows = F.pad(y, (0, 11)).unfold(1, 12, 1)
        match = ((windows == words[:, None]) | ~mask[:, None]).all(-1) & (size > 0)
        start = match.int().argmax(1, keepdim=True)
        offset = torch.arange(y.size(1), device=y.device) - start
        inside = (offset >= 0) & (offset < size) & match.any(1, keepdim=True)
        y = torch.where(inside, (offset == 0).long() * (2 + i), y)
    return _compact(y, y.size(1))


class AlignedText(ParallelText):
    """Fields 0 and 7 hold mentions. Reserve IDs 0 (blank) and 2–3 (mentions)."""

    def __init__(self, vocab, max_length, field_classes):
        if vocab < 5 or max_length < 2 or field_classes < 1:
            raise ValueError("invalid vocabulary, alignment length or field class count")
        super().__init__(vocab, 96, max_length)
        del self.length  # CTC supplies the length.
        d = self.query.size(-1)
        self.field = nn.Sequential(nn.Linear(2*d, d), nn.GELU(), nn.LayerNorm(d))
        self.recover = nn.Linear(d, field_classes)
        self.size = nn.Linear(d, 13)
        self.spell = nn.Linear(d, 12*32)
        self.lexicon = nn.Linear(32, vocab)

    def solve(self, x, preview=None, rounds=4):
        if not 1 <= rounds <= 4:
            raise ValueError("expected one to four rounds")
        if x.ndim != 2 or x.size(1) != 96 or not len(x) or (x == 0).all(1).any():
            raise ValueError("expected nonempty records with eight twelve-token fields")
        records = x.reshape(-1, 8, 12)
        if ((records[:, :, :-1] == 0) & (records[:, :, 1:] != 0)).any():
            raise ValueError("each field must be right-padded")
        e = self.encode(x)
        scores = (self.slots @ self.keys(e).transpose(1, 2)) / e.size(-1)**.5
        weights = scores.masked_fill(x[:, None] == 0, -torch.inf).softmax(-1)
        anchors = (e * x.ne(0).unsqueeze(-1)).reshape(len(x), 16, 6, -1).sum(2)
        initial = h = self.first(weights @ e + self.slots + anchors)
        for i in range(rounds):
            h = self.core.step(initial, h, i)
            if preview is not None:
                preview(self.decode(h))
        return h

    def read(self, h):
        panel = self.field(self.final(h).reshape(len(h), 8, -1))
        subjects = panel[:, [0, 7]]
        spelling = self.lexicon(self.spell(subjects).reshape(-1, 2, 12, 32))
        spelling[..., 0] = -torch.inf
        spelling[..., 2:4] = -torch.inf
        q = self.query + self.plan(panel.mean(1))[:, None]
        u = q + (q @ self.project(panel).transpose(1, 2) / q.size(-1)**.5).softmax(-1) @ panel
        u = self.output_norm(u + self.mix(u.transpose(1, 2)).transpose(1, 2))
        return self.out(u), self.size(subjects), spelling, self.recover(panel)

    def forward(self, x, rounds=4):
        return self.read(self.solve(x, rounds=rounds))

    @torch.no_grad()
    def decode(self, h, blank_penalty=1.0):
        logits, sizes, spelling, _ = self.read(h)
        widths = sizes.argmax(-1)
        pad = torch.arange(12, device=h.device) >= widths[:, :, None]
        words = spelling.argmax(-1).masked_fill(pad, 0)
        return collapse(align_mentions(logits, widths, blank_penalty), words)

    @torch.no_grad()
    def generate(self, x, rounds=4, blank_penalty=1.0):
        return self.decode(self.solve(x, rounds=rounds), blank_penalty)

    def loss(self, x, y, field_ids, rounds=4):
        return self._loss(x, y, field_ids, rounds, paired=False)

    def paired_loss(self, x, y, field_ids, rounds=4):
        """Match corresponding rows across batch halves. One field must differ."""
        return self._loss(x, y, field_ids, rounds, paired=True)

    def _loss(self, x, y, field_ids, rounds, paired):
        if y.shape != (len(x), len(self.query)) or field_ids.shape != (len(x), 8):
            raise ValueError("expected padded sentences and eight field classes per row")
        if ((y[:, :-1] == 0) & (y[:, 1:] != 0)).any():
            raise ValueError("sentences must be right-padded")
        h = self.solve(x, rounds=rounds)
        logits, sizes, spelling, fields = self.read(h)
        facts = x.reshape(-1, 8, 12)[:, [0, 7]]
        if ((y == 2) | (y == 3)).any() or ((facts == 2) | (facts == 3)).any():
            raise ValueError("IDs 2 and 3 are reserved for internal alignment")
        targets = _targets(facts, y)
        lengths = targets.ne(0).sum(1)
        repeats = ((targets[:, 1:] == targets[:, :-1]) & targets[:, 1:].ne(0)).sum(1)
        if (lengths == 0).any() or (lengths + repeats > y.size(1)).any():
            raise ValueError("empty or unalignable CTC target")
        align = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), targets,
                           torch.full((len(x),), y.size(1)), lengths.cpu())
        recover = F.cross_entropy(fields.transpose(1, 2), field_ids)
        width = F.cross_entropy(sizes.transpose(1, 2), facts.ne(0).sum(-1))
        word_cost = F.cross_entropy(spelling.flatten(0, 2), facts.flatten(), ignore_index=0, reduction="sum")
        cost = align + .3 * (recover + width + word_cost / facts.ne(0).sum().clamp_min(1))

        if paired:
            cost = cost + self._contrast(h, logits, x.reshape(-1, 8, 12))
        return cost

    @staticmethod
    def _contrast(h, logits, records):
        if len(h) % 2:
            raise ValueError("expected two equal batch halves")
        left, right = records.chunk(2)
        changed = (left != right).any(-1)
        if (changed.sum(1) != 1).any():
            raise ValueError("each pair must differ in one field")
        index = changed.long().argmax(1)
        words = records[torch.arange(len(h), device=h.device), index.repeat(2)]
        if (words == 0).all(1).any():
            raise ValueError("both values of the changed field must be present")

        a, b = h.reshape(len(h), 8, -1).chunk(2)
        distance = 1 - F.cosine_similarity(a, b, dim=-1)
        local = F.cross_entropy(8 * distance, index) + distance.mean()

        # Only type, cuisine and area have literal, non-mention labels.
        literal = ((index == 1) | (index == 2) | (index == 5)).repeat(2)
        other = words.roll(len(left), 0)
        unique = (words[:, :, None] != other[:, None]).all(-1)
        active = words.ne(0) & unique & literal[:, None]

        def evidence(ids):
            token = logits.gather(-1, ids[:, None].expand(-1, logits.size(1), -1))
            return (token - logits[:, :, :1]).amax(1)

        positive = evidence(words)
        negative = evidence(other).roll(len(left), 0)
        penalty = F.softplus(1.5 - positive) + F.softplus(1.5 + negative)
        return .2 * local + .35 * (penalty * active).sum() / active.sum().clamp_min(1)
