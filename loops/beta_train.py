"""Paired, video-disjoint MOSI next-clip forecasting experiment."""
import argparse
import copy
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from loops.beta import Beta
from loops.beta_data import streams


def align(raw, targets):
    result = []
    for (name, v, a, t, ids), row in zip(raw, targets, strict=True):
        if (name != row[0] or ids != row[-1] or len(ids) != len(v)
                or len(a) != len(v) or len(t) != len(v)):
            raise ValueError("unmatched clip sequence")
        result.append((v, a, t))
    return result


def data(raw, targets, device):
    features = streams(targets)
    groups = torch.load(targets, weights_only=True, map_location="cpu")
    inputs = torch.load(raw, weights_only=True, map_location="cpu")
    sd, mean = torch.std_mean(torch.cat([torch.cat(x, -1) for x in features[0]]), 0, correction=0)
    scale = sd.clamp_min(.05)
    folds = []
    for rows, keys, values in zip(inputs, groups, features, strict=True):
        batch = align(rows, keys)
        y = [(torch.cat(z, -1)-mean)/scale for z in values]
        lengths = torch.tensor([len(z) for z in y], device=device)
        tensors = [pad_sequence(z, batch_first=True).to(device) for z in (*zip(*batch), y)]
        folds.append((*tensors, lengths))
    return folds, mean, scale


def errors(pred, target):
    return torch.stack([x.square().mean(-1) for x in (pred-target).split(Beta.sizes, -1)], -1)


def objective(model, raw, target):
    x = model.encode(*raw)
    y, delta, first, stop, _ = model.sequence(x[:, :-1])
    if model.observations is not None:
        y = model.observations(y, target[:, :-1])
        first = model.observations(first, target[:, :-1])
    err = errors(y, target[:, 1:]).mean(-1)
    change = (x[:, 1:] - x[:, :-1]).detach().flatten(2)
    loss = err.mean() + .1*F.mse_loss(delta, change)
    early = errors(first, target[:, 1:]).mean(-1)
    loss = loss + .25*early.mean()
    if stop is not None:
        done = (early.detach() <= err.detach()*1.01).float()
        loss = loss + .02*F.binary_cross_entropy_with_logits(stop, done)
    return loss


@torch.no_grad()
def evaluate(m, fold, *, channels=(True, True, True), reset=False, cutoff=None, first=False):
    v, a, t, target, lengths = fold
    m.eval()
    x = m.encode(v[:, :-1], a[:, :-1], t[:, :-1], channels)
    b, n = x.shape[:2]
    if reset:
        x = x.flatten(0, 1).unsqueeze(1)
    y, _, early, _, depth = m.sequence(x, cutoff=cutoff)
    pred = (early if first else y).reshape(b, n, -1)
    if m.observations is not None:
        current = m.observations.mask(target[:, :-1], channels)
        if reset:
            pred = m.observations(pred.flatten(0, 1)[:, None],
                                  current.flatten(0, 1)[:, None]).reshape_as(pred)
        else:
            pred = m.observations(pred, current)
    mask = torch.arange(n, device=v.device)[None, :] < lengths[:, None]-1
    e = errors(pred, target[:, 1:])
    per_video = (e*mask[..., None]).sum(1)/(lengths-1)[:, None]
    result = dict(mse=float(e[mask].mean()), channels=e[mask].mean(0).tolist(),
                  video=per_video.mean(1).tolist())
    if depth is not None:
        result["rounds"] = float(depth.reshape(b, n)[mask].float().mean())
    return result


def fit(folds, mean, scale, seed, transformer, steps, out, observations):
    torch.manual_seed(seed)
    m = Beta(transformer=transformer, observations=observations).cuda()
    groups = [dict(params=[p for k, p in m.named_parameters() if not k.startswith("observations.")])]
    if observations:
        groups.append(dict(params=m.observations.parameters(), lr=.025))
    opt = torch.optim.AdamW(groups, lr=.001)
    gen = torch.Generator(device="cuda").manual_seed(1000+seed)
    *xy, lengths = folds[0]
    best = float("inf")
    torch.cuda.synchronize()
    start = time.monotonic()
    for step in range(1, steps+1):
        m.train()
        ids = torch.randint(len(lengths), (24,), device="cuda", generator=gen)
        offsets = (torch.rand(24, device="cuda", generator=gen)*(lengths[ids]-8)).long()
        times = offsets[:, None] + torch.arange(9, device="cuda")
        v, a, t, y = [z[ids[:, None], times] for z in xy]
        opt.zero_grad(set_to_none=True)
        loss = objective(m, (v, a, t), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 40 == 0 or step == steps:
            score = evaluate(m, folds[1])["mse"]
            if score < best:
                best, selected, state = score, step, copy.deepcopy(m.state_dict())
    torch.cuda.synchronize()
    seconds = time.monotonic()-start
    m.load_state_dict(state)
    name = "transformer" if transformer else "beta"
    path = out / f"{name}-{seed}"
    torch.save(dict(state=state, mean=mean, scale=scale, transformer=transformer, observations=observations), path.with_suffix(".pt"))
    results = dict(seed=seed, model=name, parameters=sum(p.numel() for p in m.parameters()),
                   seconds=seconds, validation=best, selected=selected, steps=steps)
    test = folds[2]
    results["full"] = evaluate(m, test)
    results["reset"] = evaluate(m, test, reset=True)
    for i, label in enumerate(("video", "audio", "text")):
        results[label] = evaluate(m, test, channels=tuple(i == j for j in range(3)))
    if not transformer:
        results["early"] = evaluate(m, test, cutoff=0.)
        results["adaptive"] = evaluate(m, test, cutoff=.5)
    path.with_suffix(".json").write_text(json.dumps(results, allow_nan=False))
    print(name, seed, selected, seconds, results["full"]["mse"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("targets", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--observations", action="store_true")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 41])
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    folds, mean, scale = data(args.raw, args.targets, "cuda")
    for seed in args.seeds:
        for tf in (False, True):
            fit(folds, mean, scale, seed, tf, args.steps, args.out, args.observations)


if __name__ == "__main__":
    main()
