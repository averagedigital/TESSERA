"""Delayed two-channel decisions with frozen GRID sensors."""
import argparse
from copy import deepcopy
import json

import torch
from torch import nn
from torch.nn import functional as F

from loops.joint import Visual
from loops.multimodal import sensor
from loops.situation import Situation


def prepare(v, a, split, speakers):
    n = len(split)
    if (v.shape != (n, 6, 12, 256) or a.shape != (n, 6, 12, 96)
            or len(speakers) != n or set(split.tolist()) != {0, 1, 2}):
        raise ValueError("expected six paired GRID windows and three folds")
    groups = [set(s for s, f in zip(speakers, split.tolist()) if f == i) for i in range(3)]
    if sum(map(len, groups)) != len(set(speakers)):
        raise ValueError("speaker crosses folds")
    inputs, future = [], []
    for x in (v, a):
        if not x.isfinite().all():
            raise ValueError("nonfinite GRID features")
        future.append(x[:, -1].diff(dim=1).abs().mean((1, 2)))
        seen = x[:, :-1]
        sd, mu = torch.std_mean(seen[split == 0], dim=(0, 1, 2), correction=0)
        inputs.append((seen - mu) / sd.clamp_min(.005))
    return *inputs, torch.stack(future, 1)


def quartets(split, speakers, fold, g):
    rows = []
    for name in sorted(set(speakers)):
        ids = torch.tensor([i for i, s in enumerate(speakers) if s == name])
        if split[ids[0]] == fold:
            if len(ids) < 4:
                raise ValueError("need four clips per speaker")
            rows.append(ids[torch.randperm(len(ids), generator=g)[:len(ids)//4*4]].view(-1, 4))
    rows = torch.cat(rows)
    if fold == 0 and len(rows) < 960:
        raise ValueError("need at least 960 training quartets")
    return rows


def episodes(v, a, future, ids, task):
    i, j, k, l = ids.T
    if task == 'order':
        video, audio = v[i][:, [0, 4]], a[k][:, [0, 4]]
        agree = torch.ones_like(i, dtype=torch.bool)
    elif task == 'forecast':
        # Reversing a tie cannot invert the ranking. Remove all four variants.
        ids = ids[(future[i, 0] != future[j, 0]) & (future[k, 1] != future[l, 1])]
        if not len(ids):
            raise ValueError("all future rankings tied")
        i, j, k, l = ids.T
        video, audio = v[ids[:, :2], 0], a[ids[:, 2:], 1]
        agree = (future[i, 0] > future[j, 0]) == (future[k, 1] > future[l, 1])
    else:
        raise ValueError(task)
    rv, ra = video.flip(1), audio.flip(1)
    x = torch.stack((torch.cat((video, video, rv, rv)), torch.cat((audio, ra, audio, ra))), 2)
    return x, torch.cat((agree, ~agree, ~agree, agree)).float()


def stream(x, delay):
    z = x.new_zeros(len(x), 6 + delay, 2, x.size(-1))
    z[:, :2, 0] = x[:, :, 0]
    z[:, 4:6, 1] = x[:, :, 1]
    return z


class Transformer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(
            d, 4, 3*d, 0., 'gelu', batch_first=True, norm_first=True) for _ in range(3))
        phase = torch.arange(14)[:, None] * 10000 ** (-torch.arange(0, d, 2) / d)
        self.register_buffer('pos', torch.stack([phase.sin(), phase.cos()], -1).flatten(1))

    def forward(self, x):
        time = torch.arange(x.size(1), device=x.device).repeat_interleave(2)
        h = x.flatten(1, 2) + self.pos[time]
        for layer in self.layers:
            h = layer(h, src_mask=time[:, None] < time[None, :])
        return h.reshape_as(x)


def reset(core, initial, part):
    if part == 'all':
        return deepcopy(initial)
    if part == 'bypass':
        result = deepcopy(core)
        with torch.no_grad():
            result.scale.zero_()
        return result
    if part != 'exchange':
        raise ValueError(part)
    result = deepcopy(core)
    result.core = deepcopy(initial.core)
    return result


def last(core, x, delay=4):
    return core(stream(x, delay))[:, -1].flatten(1)


@torch.no_grad()
def evaluate(core, head, train, test):
    x, y = test

    def features(x, delay=4):
        return torch.cat([last(core, b, delay) for b in x.split(128)])

    def accuracy(logits):
        return float(((logits.flatten() > 0) == y.bool()).float().mean() * 100)

    h = features(x)
    scores = dict(direct=accuracy(head(h)), long=accuracy(head(features(x, 8))))
    for channel in (0, 1):
        single = x.clone()
        single[:, :, channel] = 0
        scores['audio' if channel == 0 else 'video'] = accuracy(head(features(single)))
    # Refit a linear readout after each intervention to control for rotations.
    u = features(train[0]).double()
    z = h.double() - u.mean(0)
    u = u - u.mean(0)
    gram = u.T @ u
    gram.diagonal().add_(.01 * gram.diagonal().mean())
    w = torch.linalg.solve(gram, u.T @ (train[1].double() - .5))
    scores['refit'] = accuracy(z @ w)
    return scores


def run(data, split, speakers, seed, kind, task):
    torch.manual_seed(seed)
    device = data[0].device
    core = (Situation if kind == 'joint' else Transformer)(128).to(device)
    initial = deepcopy(core)
    torch.manual_seed(seed + 1)
    head = nn.Linear(256, 1).to(device)
    params = [*core.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1500)
    g = torch.Generator().manual_seed(seed)
    for step in range(1500):
        if step % 30 == 0:
            rows = quartets(split, speakers, 0, g)
            batches = rows[torch.randperm(len(rows), generator=g)[:960]].to(device).view(30, 32, 4)
        x, y = episodes(*data, batches[step % 30], task)
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(head(last(core, x)).flatten(), y)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
    samples = [episodes(*data, quartets(split, speakers, fold, g).to(device), task) for fold in (0, 2)]
    core.eval()
    result = dict(seed=seed, model=kind, task=task, n=len(samples[1][1]),
                  trained=evaluate(core, head, *samples))
    for part in (['all', 'exchange', 'bypass'] if kind == 'joint' else ['all']):
        result[part] = evaluate(reset(core, initial, part).eval(), head, *samples)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', help='GRID (video, audio, labels, split, speakers) tensor archive')
    parser.add_argument('--device', required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    v, a, _, split, speakers = torch.load(args.cache, weights_only=True, map_location='cpu')
    v, a, future = prepare(v, a, split, speakers)
    for seed in (17, 29, 41):
        torch.manual_seed(seed + 1000)
        with torch.no_grad():
            data = [layer.to(args.device)(x.flatten(2).to(args.device))
                    for layer, x in [(Visual(128), v), (sensor(12*96, 128), a)]]
            data.append(future.to(args.device))
        for task in ('order', 'forecast'):
            for kind in ('joint', 'transformer'):
                print(json.dumps(run(data, split, speakers, seed, kind, task)), flush=True)


if __name__ == '__main__':
    main()
