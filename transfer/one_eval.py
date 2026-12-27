"""Paired depth and input interventions on the same held-out records."""
import torch


def _sample(split,split_id,limit):
    ids = torch.where(split==split_id)[0]
    if limit<1 or not len(ids):
        raise ValueError("positive sample size and nonempty split required")
    order = torch.randperm(len(ids),generator=torch.Generator().manual_seed(113))
    return ids[order[:limit]]


@torch.no_grad()
def _measure(model,name,xs,y,ids,rounds,swap=None,omit=None):
    if rounds<1 or (model.kind=="untied" and rounds>8):
        raise ValueError("unsupported round budget")
    model.eval()
    hits,exits = [],[]
    totals = 0
    finite = []
    other = ids.roll(len(ids)//2)
    for batch,shifted in zip(ids.split(128),other.split(128),strict=True):
        inputs = [None if i==omit else x[shifted if i==swap else batch].cuda()
                  for i,x in enumerate(xs)]
        logits,stop,stats,_ = model(name,inputs,rounds)
        finite.append(torch.isfinite(logits).all() & torch.isfinite(stop).all() & torch.isfinite(stats).all())
        parts = logits.split(model.classes[name],2)
        pred = torch.stack([head.argmax(2) for head in parts],2)
        if stop.shape!=pred.shape or pred.shape!=(len(batch),rounds,y.size(1)):
            raise ValueError("rounds, heads or stop scores disagree")
        hits.append(pred==y[batch].cuda()[:,None])
        done = stop>=0
        done[:,-1] = True
        exits.append(done.long().argmax(1))
        totals = totals+stats.float()*len(batch)
    if not torch.stack(finite).all():
        raise ValueError("nonfinite predictions")
    hit = torch.cat(hits)
    at = torch.cat(exits)
    chosen = hit.gather(1,at[:,None]).squeeze(1)
    return dict(count=len(ids),curve=hit.float().mean((0,2)).tolist(),
                exact=hit.all(2).float().mean(0).tolist(),
                repaired=(~hit[:,:-1]&hit[:,1:]).sum((0,2)).tolist(),
                broken=(hit[:,:-1]&~hit[:,1:]).sum((0,2)).tolist(),
                adaptive=chosen.float().mean().item(),
                adaptive_exact=chosen.all(1).float().mean().item(),
                mean_rounds=(at+1).float().mean().item(),
                sample_rounds=(at.amax(1)+1).float().mean().item(),
                forced=(at==rounds-1).float().mean().item(),
                stats=(totals/len(ids)).tolist())


def evaluate(model,data,split_id,limit,rounds):
    return {name:_measure(model,name,xs,y,_sample(split,split_id,limit),rounds)
            for name,(xs,y,split) in data.items()}


def interventions(model,data,split_id,limit,rounds):
    results = {}
    for name,channels in (("grid",("video","audio")),("gqa",("image","question"))):
        if name not in data:
            continue
        xs,y,split = data[name]
        ids = _sample(split,split_id,limit)
        if len(ids)<2:
            raise ValueError("swapping channels requires multiple records")
        conditions = {}
        for i,channel in enumerate(channels):
            conditions["swap_"+channel] = _measure(model,name,xs,y,ids,rounds,swap=i)
            if name=="grid":
                conditions[channel+"_only"] = _measure(model,name,xs,y,ids,rounds,omit=1-i)
        results[name] = conditions
    return results


@torch.no_grad()
def operator_effects(model,data,split_id,limit):
    from copy import deepcopy
    results = {}
    for condition in ("no_basis","uniform_bank","no_transition_links"):
        m = deepcopy(model)
        if condition=="no_basis":
            m.bank.zero_()
        elif condition=="uniform_bank":
            m.select.weight.zero_()
            m.select.bias.zero_()
        else:
            m.core.router.weight.zero_()
            m.core.router.bias.zero_()
        results[condition] = evaluate(m,data,split_id,limit,8)
    return results


def unseen(y,split):
    _,ids = torch.unique(y,dim=0,return_inverse=True)
    return (split!=0)&~torch.isin(ids,ids[split==0])


@torch.inference_mode()
def profile(model,name,features):
    from statistics import median
    from time import perf_counter

    def timed(call):
        elapsed = []
        for i in range(13):
            torch.cuda.synchronize()
            start = perf_counter()
            call()
            torch.cuda.synchronize()
            if i>=3:
                elapsed.append((perf_counter()-start)*1000)
        return median(elapsed)

    model.eval()
    _,used = model.predict(name,features,8)
    return dict(samples=len(used),rounds=used.amax(1).float().mean().item(),
                fixed_ms=timed(lambda:model(name,features,8)),
                compact_ms=timed(lambda:model.predict(name,features,8)))
