"""Measure transfer from audiovisual GRID recordings to a new text channel."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from baseline.scan import SPECS, build
from transfer.frozen import adapt_text, encode, fit_order, freeze_for_text, order_accuracy, order_pairs, transcripts
from transfer.one_eval import unseen
from transfer.real import load, speakers


def budgets(split, seed):
    train = torch.where(split == 0)[0]
    if len(train) < 1024:
        raise ValueError("need 1024 training recordings")
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))
    return [train[order[:n]] for n in (64, 256, 1024)]


def audiovisual(model, inputs, ids):
    video, audio = inputs
    return (encode(model, "grid", [video[ids], None], 4),
            encode(model, "grid", [None, audio[ids]], 4))


def contrastive(left, right):
    logits = left @ right.T / .07
    target = torch.arange(len(left), device=left.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def align(model, inputs, train, seed, *, tokens=None):
    """Align AV recordings or fit text to both frozen channels at full budget."""
    if len(inputs) != 2 or len(inputs[0]) != len(inputs[1]) or not len(train):
        raise ValueError("expected paired recordings and a nonempty training split")
    if tokens is None:
        model.train()
        params = list(model.parameters())
    else:
        if len(tokens) != len(inputs[0]) or any(x.requires_grad for x in inputs):
            raise ValueError("expected paired transcripts and detached targets")
        params = freeze_for_text(model)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(params, lr=.001, fused=True)
    steps = 12 * ((len(train) + 255) // 256)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00002)
    for _ in range(12):
        order = torch.randperm(len(train), generator=generator)
        for ids in train[order].split(256):
            if tokens is None:
                loss = contrastive(*audiovisual(model, inputs, ids))
            else:
                z = encode(model, "text", [tokens[ids]], 4)
                loss = sum(contrastive(z, x[ids]) for x in inputs) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()


def run(root, kind, seed, fold):
    inputs, labels, split = load("grid")
    tokens, digits = transcripts(root, Path("runs/domains/grid.ids"), split, labels)
    speaker = speakers(Path("runs/domains"))
    held = split == fold
    if torch.isin(speaker[held], speaker[split == 0]).any() or not unseen(labels, split)[held].all():
        raise ValueError("overlapping GRID speakers or transcripts")
    train, test = order_pairs(digits, split, fold)
    subsets = budgets(split, seed)
    model = build(kind, seed).cuda()
    inputs = [x.cuda() for x in inputs]
    train_ids = torch.where(split == 0)[0]
    align(model, inputs, train_ids, seed)
    model.eval()
    with torch.no_grad():
        batches = (audiovisual(model, inputs, i) for i in torch.arange(len(split)).split(512))
        video, audio = [torch.cat(parts) for parts in zip(*batches)]
        direction = fit_order(video, digits, train)
        targets = F.normalize(video + audio)
    tokens = tokens.cuda()
    original = {k:v.clone() for k,v in model.state_dict().items()}

    def score(states):
        return order_accuracy((states.double() @ direction).cpu(), digits, test)

    @torch.no_grad()
    def text_score(words):
        states = torch.zeros_like(video)
        for ids in torch.where(held)[0].split(512):
            states[ids] = encode(model, "text", [words[ids]], 4)
        return score(states)

    result = dict(kind=kind, seed=seed, fold=fold, video=score(video), audio=score(audio),
                  before=text_score(tokens))
    for ids in [*subsets, train_ids]:
        model.load_state_dict(original)
        if ids is train_ids:
            align(model, (video, audio), train_ids, seed, tokens=tokens)
        else:
            adapt_text(model, tokens[ids], targets[ids], seed)
        for key, value in model.state_dict().items():
            if not key.startswith(("words.", "adapters.words.")) and not torch.equal(value,original[key]):
                raise RuntimeError(f"frozen state changed: {key}")
        result[str(len(ids))] = dict(text=text_score(tokens),
                                     ablate=text_score(tokens[:,[0,1,2,3,5]]),
                                     coverage=digits[ids].unique().numel())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with GRID train.txt and test.txt")
    parser.add_argument("kind", choices=SPECS)
    parser.add_argument("seed", type=int)
    parser.add_argument("fold", type=int, choices=(1, 2))
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False))
