"""Paired terminal-loss fine-tuning with and without recurrent slot writes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from baseline.latent_one import LatentOne,restore
from baseline.program_one import restore as teacher
from loops.graph_exit import probabilities
from transfer.one_program import calibrate,stopped,hits
from transfer.one_train import tasks_for
from transfer.real import load


def partition(y,split,sizes,seed):
    g = torch.Generator().manual_seed(seed)
    train = torch.where(split==0)[0]
    train = train[torch.randperm(len(train),generator=g)]
    labels = torch.cat([v[:,None]==torch.arange(n) for v,n in zip(y[train].T,sizes,strict=True)],1)
    if labels.sum(0).min()<12:
        raise ValueError("need twelve training records per class")
    pool = torch.cat([torch.where(col)[0][:12] for col in labels.T]).unique()
    rows = []
    for col in labels[pool].T:
        neg = torch.where(~col)[0]
        rows.append(torch.cat((torch.where(col)[0][:12],neg[torch.randperm(len(neg),generator=g)[:12]])))
    keep = torch.ones(len(train),dtype=torch.bool)
    keep[pool] = False
    if not keep.any():
        raise ValueError("no independent training queries")
    return train[pool],torch.stack(rows),train[keep]


def loss(m,name,xs,y,w):
    logits,stop,parts = m(name,xs,w,8)
    errors = torch.stack([F.cross_entropy(z.transpose(1,2),v[:,None].expand(-1,8),reduction="none")
                          for z,v in zip(logits.split(m.base.classes[name],2),y.T,strict=True)],2)
    risk = errors.detach()+.005*torch.arange(8,device=y.device)[None,:,None]
    prob = probabilities(stop[:,:-1].transpose(1,2)).transpose(1,2)
    result = errors[:,-1].mean()+(prob*risk).sum(1).mean()+.0001*w.abs().sum(1).mean()
    if name=="grid":
        a,b = [F.normalize(p.mean(1),dim=1) for p in parts]
        same = (y[:,None]==y[None]).all(2)
        sim = (a@b.T)/.1
        target = same.float()/same.sum(1,keepdim=True)
        result = result+.025*(F.cross_entropy(sim,target)+F.cross_entropy(sim.T,target))
    return result


@torch.no_grad()
def evaluate(m,data,support):
    m.eval()
    bank,report = {},{}
    for name,(xs,y,split) in data.items():
        w = m.induce(name,*support[name])
        bank[name] = w.cpu()
        sizes = m.base.classes[name]
        def collect(part):
            ids = torch.where(split==part)[0]
            scores,stops = [],[]
            for idx in ids.split(256):
                z,s,_ = m(name,[x[idx].cuda() for x in xs],w,8)
                scores.append(torch.cat([v.softmax(2) for v in z.split(sizes,2)],2))
                stops.append(s)
            return torch.cat(scores),torch.cat(stops),y[ids].cuda()
        threshold = calibrate(collect(1),sizes)
        test = collect(2)
        if not (torch.isfinite(test[0]).all() and torch.isfinite(test[1]).all()):
            raise ValueError("nonfinite evaluation")
        hit = hits(test[0],test[2][:,None],sizes)
        report[name] = dict(count=len(hit),native=stopped(test,sizes,0)[1],
                            calibrated=stopped(test,sizes,threshold)[1],
                            curve=hit.float().mean((0,2)).tolist(),
                            repaired=(~hit[:,:-1]&hit[:,1:]).float().mean((0,2)).tolist(),
                            broken=(hit[:,:-1]&~hit[:,1:]).float().mean((0,2)).tolist())
        m.base.stop[name].bias.sub_(threshold)
    return bank,report


def fit(root,source,data,seed,retain,address=None):
    torch.manual_seed(seed)
    m = LatentOne(source.base.width,retain,address=address)
    m.program.load_state_dict(source.state_dict())
    m.base.stats = source.base.stats
    m.cuda().train()
    support,queries = {},{}
    for name,(xs,y,split) in data.items():
        ids,rows,queries[name] = partition(y,split,m.base.classes[name],seed)
        support[name] = [x[ids].cuda() for x in xs],y[ids].cuda(),rows.cuda()
    opt = torch.optim.AdamW([dict(params=m.base.parameters(),lr=.0001),
                             dict(params=m.solver.parameters(),lr=.0003),
                             dict(params=m.write.parameters(),lr=.002)])
    if m.slots is not None:
        opt.add_param_group(dict(params=m.slots.parameters(),lr=.002))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,300)
    rng = torch.Generator().manual_seed(seed)
    start = perf_counter()
    for i in range(300):
        name = list(data)[i%len(data)]
        xs,y,_ = data[name]
        pool = queries[name]
        ids = pool[torch.randint(len(pool),(128,),generator=rng)]
        opt.zero_grad(set_to_none=True)
        w = m.induce(name,*support[name])
        value = loss(m,name,[x[ids].cuda() for x in xs],y[ids].cuda(),w)
        value.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
    torch.cuda.synchronize()
    seconds = perf_counter()-start
    kind = address if address is not None else ("latent" if retain else "readout")
    tag = root/f"{kind}-{seed}"
    print(tag,seconds,value.item(),flush=True)
    bank,report = evaluate(m,data,support)
    torch.save(m.checkpoint(bank),tag.with_suffix(".pt"))
    saved,bank = restore(tag.with_suffix(".pt"))
    saved.cuda()
    for name,(xs,y,split) in data.items():
        ids = torch.where(split==2)[0][:64]
        obs = [x[ids].cuda() for x in xs]
        with torch.no_grad():
            z,s,_ = m(name,obs,bank[name].cuda(),8)
            done = s>=0
            done[:,-1] = True
            at = done.long().argmax(1)
            pred = torch.stack([v.argmax(2) for v in z.split(m.base.classes[name],2)],2)
            result,used = saved.predict(name,obs,bank)
            torch.testing.assert_close(result,pred.gather(1,at[:,None])[:,0])
            torch.testing.assert_close(used,at+1)
    tag.with_suffix(".json").write_text(json.dumps(dict(seconds=seconds,test=report),allow_nan=False))
    print(tag,sum(v["calibrated"]["accuracy"] for v in report.values())/len(report),flush=True)


def run(root,checkpoint,*,addressed=False,fixed=False):
    torch.set_num_threads(3)
    source,_ = teacher(checkpoint)
    if source.kind!="discovery" or set(source.base.stats)!=set(tasks_for("recorded")):
        raise ValueError("expected recorded Discovery checkpoint")
    root.mkdir(parents=True)
    stats = {}
    data = {name:load(name,stats=stats) for name in tasks_for("recorded")}
    torch.testing.assert_close(source.base.stats,stats)
    for seed in (17,29,41):
        if fixed:
            fit(root,source,data,seed,True,"fixed")
        elif addressed:
            for mode in ("learned","uniform"):
                fit(root,source,data,seed,True,mode)
        else:
            for retain in (True,False):
                fit(root,source,data,seed,retain)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("checkpoint",type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--addressed",action="store_true")
    mode.add_argument("--fixed",action="store_true")
    args = parser.parse_args()
    run(args.output,args.checkpoint,addressed=args.addressed,fixed=args.fixed)
