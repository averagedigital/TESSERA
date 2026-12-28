"""Fixed-capacity retrieval of bounded vectors by cosine similarity."""
import torch
from torch.nn.functional import normalize


class EpisodeBuffer:
    """One stream of keys and values in [-1, 1]. Ties favor the oldest retained key."""

    def __init__(self, key_size, value_size, capacity, bits, device="cpu"):
        width = key_size + value_size
        if bits not in (4, 8) or min(key_size, value_size, capacity) <= 0:
            raise ValueError("expected positive dimensions and four or eight bits")
        if bits == 4 and width % 2:
            raise ValueError("packed records must have even width")
        self.key_size = key_size
        self.width = width
        self.scale = 7 if bits == 4 else 127
        self.storage = torch.empty(capacity, width * bits // 8, device=device, dtype=torch.uint8)
        self.clear()

    def clear(self):
        self.cursor = self.count = 0

    @torch.no_grad()
    def append(self, key, value):
        if key.shape != (self.key_size,) or value.shape != (self.width - self.key_size,):
            raise ValueError("invalid key or value shape")
        record = torch.cat((key, value)).to(self.storage.device, torch.float32)
        if not (record.abs() <= 1).all():
            raise ValueError("record must be finite and in [-1, 1]")
        code = (record * self.scale).round()
        if not code[:self.key_size].any():
            raise ValueError("key is zero after quantization")
        code = (code + self.scale).byte()
        if self.scale == 7:
            code = code[::2] | (code[1::2] << 4)
        self.storage[self.cursor].copy_(code)
        self.cursor = (self.cursor + 1) % len(self.storage)
        self.count = min(self.count + 1, len(self.storage))

    @torch.no_grad()
    def lookup(self, query):
        """Return decoded values for a single key or batch of keys."""
        if not self.count:
            raise ValueError("empty buffer")
        if query.ndim not in (1, 2) or query.size(-1) != self.key_size:
            raise ValueError("invalid query shape")
        query = query.to(self.storage.device, torch.float32)
        if not query.isfinite().all() or not query.any(-1).all():
            raise ValueError("queries must be finite and nonzero")
        code = self.storage[:self.count]
        if self.count == len(self.storage):
            code = code.roll(-self.cursor, 0)
        if self.scale == 7:
            code = torch.stack((code & 15, code >> 4), -1).flatten(1)
        records = (code.float() - self.scale) / self.scale
        keys = normalize(records[:, :self.key_size], dim=-1)
        query = query / query.abs().amax(-1, keepdim=True)
        best = (query @ keys.T).argmax(-1)
        return records[best, self.key_size:]
