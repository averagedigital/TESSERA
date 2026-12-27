"""Frozen-core transfer and pair-balanced evaluation of digit order."""
import torch
from torch.nn import functional as F


def freeze_for_text(model):
    """Keep the core in evaluation mode and expose only the text input parameters."""
    model.eval()
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    model.words.requires_grad_(True)
    model.adapters["words"].requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def encode(model, name, inputs, rounds):
    """Read the normalized workspace before the task head, retaining gradients."""
    x, _, h, valid = model.initial(name, inputs, rounds)
    for i in range(rounds):
        h, state, _ = model.step(x, h, valid, i)
    return F.normalize(state)


def order_pairs(digits, split, fold):
    """Return CPU train and held-out pairs for digit values in numerical order."""
    if fold not in (1, 2) or digits.ndim != 1 or digits.shape != split.shape:
        raise ValueError("expected matching vectors and a validation or test fold")
    if digits.dtype != torch.long or not ((digits >= 0) & (digits < 10)).all():
        raise ValueError("expected integer digit values from 0 to 9")
    generator = torch.Generator().manual_seed(717)
    pairs = []
    for part in (0, fold):
        left = torch.where(split == part)[0]
        right = left[torch.randperm(len(left), generator=generator)]
        gap = (digits[left] - digits[right]).abs()
        # Withhold entire unordered pair types, including both directions.
        keep = (gap > 0) & ((gap % 3 == 1) == (part == fold))
        if not keep.any():
            raise ValueError("empty comparison split")
        a, b = left[keep], right[keep]
        keys = torch.stack((digits[a],digits[b]),1).sort(1).values
        if len(keys.unique(dim=0)) != (27 if part == 0 else 18):
            raise ValueError("incomplete digit pair coverage")
        pairs.append((a, b))
    return tuple(pairs)


def order_accuracy(scores, digits, pair):
    """Average accuracy over observed unordered digit pairs, counting ties as half."""
    a, b = pair
    if digits.ndim != 1 or scores.shape != digits.shape or a.ndim != 1 or b.shape != a.shape:
        raise ValueError("expected one score per digit and equally sized index vectors")
    if not len(a) or (digits[a] == digits[b]).any() or not torch.isfinite(scores).all():
        raise ValueError("expected finite scores and nonempty unequal digit pairs")
    signs = (scores[a] - scores[b]).sign() * (digits[a] - digits[b]).sign()
    key = 10 * torch.minimum(digits[a], digits[b]) + torch.maximum(digits[a], digits[b])
    return float(torch.stack([signs[key == k].float().mean() for k in key.unique()]).mean()/2 + .5)


def transcripts(root, index, split, labels):
    """Match original GRID annotations to cached rows and tokenize from train only."""
    from loops.domains import annotations
    records = annotations(line for name in ("train", "test")
                          for line in (root / f"{name}.txt").read_text().splitlines())
    ids = index.read_text().splitlines()
    if set(ids) != set(records) or len(ids) != len(records) or len(ids) != len(split):
        raise ValueError("GRID transcript index mismatch")
    rows = [records[key] for key in ids]
    vocab = sorted({word for i in torch.where(split == 0)[0].tolist() for word in rows[i]})
    lookup = {word:i+1 for i,word in enumerate(vocab)}
    tokens = torch.tensor([[lookup[word] for word in row] for row in rows])
    for j in range(6):
        if not torch.equal(tokens[:,j].unique(return_inverse=True)[1], labels[:,j]):
            raise ValueError("GRID transcript order disagrees with cached labels")
    names = "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE".split()
    return tokens, torch.tensor([names.index(row[4]) for row in rows])


def adapt_text(model, tokens, targets, seed):
    """Align unpadded training transcripts to frozen paired states at fixed compute."""
    if (tokens.ndim != 2 or len(tokens) < 64 or targets.shape != (len(tokens),model.width)
            or tokens.dtype != torch.long or not (tokens > 0).all()
            or targets.requires_grad or not torch.isfinite(targets).all()):
        raise ValueError("expected at least 64 unpadded transcripts and detached paired states")
    params = freeze_for_text(model)
    optimizer = torch.optim.AdamW(params,lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,160,eta_min=.00003)
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(64,device=tokens.device)
    for _ in range(160):
        idx = torch.randperm(len(tokens),generator=generator)[:64]
        states = encode(model,"text",[tokens[idx]],4)
        scores = states @ targets[idx].T / .07
        loss = (F.cross_entropy(scores,labels) + F.cross_entropy(scores.T,labels))/2
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()


def fit_order(video, digits, pair):
    """Fit a single ridge direction on differences of frozen video representations."""
    a, b = pair
    if digits.ndim != 1 or video.ndim != 2 or len(video) != len(digits) or a.ndim != 1 or a.shape != b.shape:
        raise ValueError("expected one video vector per digit and equally sized index vectors")
    if not len(a) or (digits[a] == digits[b]).any():
        raise ValueError("expected nonempty comparisons between different digits")
    target = (digits[a] - digits[b]).sign().to(video.device,torch.double)
    x = (video[a].double() - video[b].double())
    return torch.linalg.solve(x.T @ x + torch.eye(x.size(1),device=x.device),x.T @ target)
