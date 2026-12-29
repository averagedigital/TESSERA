"""Optional per-value readout for consolidated dialogue streams."""
from copy import deepcopy
import re

import torch
from torch import nn


class ValueRanker(nn.Module):
    """Rescore nonempty candidates without changing the decision to fill a field."""

    def __init__(self, stream):
        super().__init__()
        if stream.revision is None:
            raise ValueError("expected an adaptive consolidated stream")
        self.schema = deepcopy((stream.vocab, stream.fields, stream.values))
        ids = torch.full(stream.dialogue.invalid.shape, -1, dtype=torch.long)
        for field, values in enumerate(stream.values):
            for value, index in values.items():
                words = re.findall(r"\w+|[^\w\s]", value.casefold())
                if len(words) == 1:
                    ids[field, index] = stream.vocab.get(words[0], -1)
        self.register_buffer("ids", ids, persistent=False)
        self.cell = nn.GRU(17, 16, batch_first=True)
        self.read = nn.Linear(16, 1)
        self.to(stream.dialogue.slot)

    def forward(self, stream, tokens, reading, revision):
        if self.schema != (stream.vocab, stream.fields, stream.values):
            raise ValueError("incompatible dialogue schema")
        z = reading.logits
        reserve, valid, locked, recalled = reading.state[1]
        saved = stream.dialogue.decode(reserve).softmax(-1) * valid.unsqueeze(-1)
        match = (tokens[:, :, None, None, :] == self.ids[..., None]).any(-1)
        centered = (z - z.amax(-1, keepdim=True)).clamp_min(-20) / 4
        empty = torch.zeros_like(z)
        empty[..., 0] = 1
        local = torch.stack((centered, z.softmax(-1), saved, empty, match[:, 0], match[:, 1]), -1)
        flags = torch.stack((reading.trust, reading.conflict, valid, locked, recalled, revision), -1)
        context = torch.cat((reading.actions, flags), -1).unsqueeze(-2).expand(*z.shape, -1)
        # Each candidate gets a single step with a fresh hidden state.
        h, _ = self.cell(torch.cat((local, context), -1).reshape(-1, 1, 17))
        scores = 2 * centered + self.read(h).view_as(z)
        invalid = stream.dialogue.invalid[:, 1:]
        values = scores[..., 1:].masked_fill(invalid, torch.finfo(z.dtype).min)
        # Preserve the original margin between the empty class and best value.
        values = values - values.amax(-1, keepdim=True) + z[..., 1:].amax(-1, keepdim=True)
        return torch.cat((z[..., :1], values.masked_fill(invalid, torch.finfo(z.dtype).min)), -1)
