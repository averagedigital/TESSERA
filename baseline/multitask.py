"""Recurrent classifiers over a shared workspace of sixteen slots."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from baseline.exchange import Exchange


class Multiscale(nn.Module):
    """Combine neighboring slots, quarters and the full workspace per channel."""

    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.project = nn.Linear(d, 5 * d)
        self.local = nn.Conv1d(d, d, 3, padding=1, groups=d)
        self.out = nn.Linear(d, d)
        self.ff_norm = nn.LayerNorm(d)
        hidden = 7 * d // 2
        self.expand = nn.Linear(d, 2 * hidden)
        self.reduce = nn.Linear(hidden, d)

    def step(self, x, h, i):
        z = self.norm(h if i == 0 else h + x)
        v, importance, window, scope, write = self.project(z).chunk(5, -1)
        near = self.local(v.transpose(1, 2)).transpose(1, 2)
        pieces = v.unflatten(1, (4, 4))
        edges = importance.unflatten(1, (4, 4))
        segment = (pieces * edges.softmax(2)).sum(2, keepdim=True)
        segment = segment.expand_as(pieces).flatten(1, 2)
        summary = (v * importance.softmax(1)).sum(1, keepdim=True)
        context = torch.lerp(near, segment, window.sigmoid())
        context = torch.lerp(context, summary, scope.sigmoid())
        h = h + self.out(write.sigmoid() * context)
        value, gate = self.expand(self.ff_norm(h)).chunk(2, -1)
        return h + self.reduce(value * F.silu(gate))


class Timbre(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.local = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 12, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d((1, 4)),
        )
        self.project = nn.Linear(12 * 8, base[-1].out_features + 1)
        nn.init.normal_(self.project.weight, std=0.01)
        nn.init.zeros_(self.project.bias)

    def forward(self, x):
        baseline = self.base(x).unflatten(1, (16, 2)).mean(2)
        bands = torch.stack((x, x - x.mean(1, keepdim=True)), 1)
        patterns = self.local(bands).transpose(1, 2).flatten(2)
        signal = self.project(patterns)
        return baseline + signal[..., :-1] * signal[..., -1:].sigmoid()


def adapter(width):
    if width == "spectrum":
        return Timbre(adapter(64))
    if width == "tokens":
        return nn.Sequential(
            nn.Embedding(16384, 48, padding_idx=0),
            nn.Linear(48, 96),
            nn.GELU(),
            nn.Linear(96, 96),
        )
    if type(width) is not int or width < 1:
        raise ValueError("expected a feature width, spectrum or tokens")
    return nn.Sequential(nn.Linear(width, 96), nn.GELU(), nn.Linear(96, 96))


class MultiTask(nn.Module):
    """Task specs pair one or two input widths with the number of classes."""

    def __init__(self, kind, tasks):
        super().__init__()
        cores = {"exchange": Exchange, "multiscale": Multiscale}
        if kind not in cores or not tasks:
            raise ValueError("expected a supported core and at least one task")
        self.kind = kind
        self.tasks = {}
        self.calibration = None
        self.adapters = nn.ModuleDict()
        self.head = nn.ModuleDict()
        self.pos = nn.Parameter(torch.randn(16, 96) * 0.05)
        self.task = nn.ParameterDict()
        self.norm = nn.LayerNorm(96)
        self.final = nn.LayerNorm(96)
        self.vote = nn.Linear(96, 1)
        self.verify = nn.Sequential(nn.Linear(98, 48), nn.GELU(), nn.Linear(48, 1))
        for name, (widths, classes) in tasks.items():
            if len(widths) not in (1, 2) or type(classes) is not int or classes < 2:
                raise ValueError(
                    "expected one or two channels and at least two classes"
                )
            self.tasks[name] = (tuple(widths), classes)
            self.adapters[name] = nn.ModuleList(adapter(w) for w in widths)
            self.task[name] = nn.Parameter(torch.randn(1, 96) * 0.05)
            self.head[name] = nn.Linear(96, classes)
        self.core = cores[kind](96)

    def encode(self, name, inputs):
        widths, _ = self.tasks[name]
        count = 16 // len(widths)
        parts = []
        batch = next((len(x) for x in inputs if x is not None and x.ndim), 0)
        if not batch:
            raise ValueError("missing all observations")
        for x, width, layer in zip(inputs, widths, self.adapters[name], strict=True):
            if x is None:
                parts.append(self.pos.new_zeros(batch, count, 96))
                continue
            if x.ndim < 2 or x.size(0) != batch or not x.size(1):
                raise ValueError(
                    "expected nonempty sequences with matching batch sizes"
                )
            if width == "tokens":
                if x.ndim != 2 or x.dtype != torch.long:
                    raise ValueError("expected integer token sequences")
                values = layer(x) * (x != 0).unsqueeze(-1)
            else:
                if width == "spectrum":
                    if x.shape[1:] != (32, 64):
                        raise ValueError("expected 32 frames of 64 frequency bands")
                    width = 64
                if x.ndim != 3 or x.size(2) != width or not x.is_floating_point():
                    raise ValueError("expected floating-point feature sequences")
                values = layer(x)
            parts.append(
                F.adaptive_avg_pool1d(values.transpose(1, 2), count).transpose(1, 2)
            )
        return self.norm(torch.cat(parts, 1) + self.pos + self.task[name])

    def read(self, name, h):
        h = self.final(h)
        pooled = (h * self.vote(h).softmax(1)).sum(1)
        z = self.head[name](pooled)
        top = z.detach().float().softmax(1).topk(2).values
        features = torch.cat((pooled.detach().float(), top), 1)
        return z, self.verify(features.to(pooled.dtype)).squeeze(1)

    def forward(self, name, inputs, rounds=8):
        if not 1 <= rounds <= 8:
            raise ValueError("expected one to eight rounds")
        x = h = self.encode(name, inputs)
        records = []
        for i in range(rounds):
            h = self.core.step(x, h, i)
            records.append(self.read(name, h))
        return tuple(torch.stack(v, 1) for v in zip(*records))

    @staticmethod
    def objective(logits, verifier, labels):
        """Supervise every round and fit the detached correctness estimate."""
        targets = labels[:, None].expand_as(verifier)
        errors = F.cross_entropy(
            logits.float().transpose(1, 2), targets, reduction="none"
        )
        hits = logits.detach().argmax(-1) == targets
        check = F.binary_cross_entropy_with_logits(verifier.float(), hits.float())
        return errors.mean() + 0.25 * check

    @torch.no_grad()
    def predict(self, name, inputs, threshold, rounds=8):
        """Return class IDs and one-based depths using a verifier logit threshold."""
        if not 1 <= rounds <= 8 or not math.isfinite(threshold):
            raise ValueError("invalid round count or threshold")
        x = h = self.encode(name, inputs)
        ids = torch.arange(len(x), device=x.device)
        pred, at = torch.empty_like(ids), torch.empty_like(ids)
        finite = torch.ones((), dtype=torch.bool, device=x.device)
        for i in range(rounds):
            h = self.core.step(x, h, i)
            z, c = self.read(name, h)
            finite &= z.isfinite().all() & c.isfinite().all()
            # Overwrite active rows. Only the next active set needs a device sync.
            pred.index_copy_(0, ids, z.argmax(1))
            at.index_fill_(0, ids, i + 1)
            if i + 1 == rounds:
                break
            live = torch.where(c < threshold)[0]
            if not len(live):
                break
            if len(live) < len(ids):
                ids, h, x = (v.index_select(0, live) for v in (ids, h, x))
        if not finite:
            raise ValueError("nonfinite class or verifier logits")
        return pred, at

    def calibrate(self, stats, thresholds):
        if stats.keys() != self.tasks.keys() or thresholds.keys() != self.tasks.keys():
            raise ValueError("incomplete calibration")
        for name, (widths, _) in self.tasks.items():
            if not math.isfinite(thresholds[name]) or len(stats[name]) != len(widths):
                raise ValueError("invalid calibration")
            for width, pair in zip(widths, stats[name]):
                if width == "spectrum":
                    width = 64
                if width == "tokens" and pair is None:
                    continue
                if width == "tokens" or pair is None or len(pair) != 2:
                    raise ValueError("invalid channel calibration")
                if (
                    any(t.shape != (width,) or not t.isfinite().all() for t in pair)
                    or (pair[1] <= 0).any()
                ):
                    raise ValueError("invalid calibration scale")
        self.calibration = {"stats": stats, "thresholds": thresholds}

    @torch.no_grad()
    def predict_raw(self, name, inputs, rounds=8):
        """Apply stored feature standardization and the validation threshold."""
        if self.calibration is None:
            raise ValueError("missing calibration")
        normalized = []
        for x, pair in zip(inputs, self.calibration["stats"][name], strict=True):
            if x is not None and pair is not None:
                if (
                    not x.is_floating_point()
                    or x.ndim != 3
                    or x.size(-1) != len(pair[0])
                ):
                    raise ValueError("invalid raw feature shape or type")
                mean, scale = pair
                x = (x - mean.to(x)) / scale.to(x)
            normalized.append(x)
        return self.predict(
            name, normalized, self.calibration["thresholds"][name], rounds
        )

    def checkpoint(self):
        record = {"kind": self.kind, "tasks": self.tasks, "state": self.state_dict()}
        if self.calibration is not None:
            record.update(self.calibration)
        return record


def restore(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = MultiTask(checkpoint["kind"], checkpoint["tasks"])
    model.load_state_dict(checkpoint["state"])
    if "stats" in checkpoint or "thresholds" in checkpoint:
        model.calibrate(checkpoint.get("stats", {}), checkpoint.get("thresholds", {}))
    return model.eval()
