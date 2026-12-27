"""Fit reusable operators on real, class-conditioned workspace trajectories."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from baseline.one import restore
from baseline.program_one import ProgramOne
from transfer.one_eval import _sample
from transfer.real import load
from transfer.one_train import tasks_for


def episode(labels,k):
    n,size = labels.shape
    counts = labels.sum(1)
    if k%2 or size<k+32 or (counts<k//2).any() or (size-counts<k//2).any():
        raise ValueError("insufficient distinct records for balanced support and queries")
    draw = torch.rand(n,size,device=labels.device)
    support = torch.cat([draw.masked_fill(mask,-1).topk(k//2).indices
                         for mask in (labels,~labels)],1)
    query = torch.rand_like(draw).scatter_(1,support,-1).topk(32).indices
    return support,query


def terminal_loss(kind,pred,target,w):
    loss = (pred[-1]-target).square().mean()
    return loss+.0001*w.abs().sum(1).mean() if kind=="discovery" else loss


def train(m,data):
    discovery = m.kind=="discovery"
    opt = torch.optim.AdamW(m.solver.parameters(),lr=.003 if discovery else .002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,1200)
    names = list(data)
    for i in range(1200):
        name = names[i%len(names)]
        source,scores,labels = data[name][0]
        width = 4+(i//4)%3 if discovery else 4
        k = (8,16,24)[(i//12)%3] if discovery else 24
        c = torch.randint(labels.size(1),(64,1),device=labels.device)
        s,q = episode(labels.T[c[:,0]],k)
        w = m.fit_scores(source[s,c],scores[s,:width-1,c],labels[s,c])
        t = torch.cat((scores[q,:width-1,c],labels[q,c,None]),2)
        pred = m.solver.execute(w,F.pad(source[q,c,:width-1],(0,1)),width-1)
        loss = terminal_loss(m.kind,pred,t,w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.solver.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
    return loss.item()


@torch.no_grad()
def cache(m,name,limit,control):
    stats = {}
    xs,y,split = load(name,stats=stats)
    for a,b in zip(stats[name],m.base.stats[name],strict=True):
        torch.testing.assert_close(a,b)
    comparison = calibrate_control(control,name,xs,y,split,limit)
    result = []
    for part in range(3):
        ids = _sample(split,part,8192 if part==0 else limit)
        states = torch.cat([m.encode(name,[x[idx].cuda() for x in xs],11 if part==0 else 8)
                            for idx in ids.split(256)])
        scores = m.scores(name,states)
        source = m.source(name,states[:,0])
        if part==0:
            labels = torch.cat([v[:,None]==torch.arange(n) for v,n in
                                zip(y[ids].T,m.base.classes[name],strict=True)],1)
            result.append((source,scores,labels.cuda()))
        else:
            result.append((scores,m.base.stop[name](states),y[ids].cuda(),source))
    return result,comparison


def hits(scores,y,sizes):
    return torch.stack([head.argmax(-1) for head in scores.split(sizes,-1)],-1)==y


def exits(stop,threshold):
    done = stop>=threshold
    done[:,-1] = True
    return done.long().argmax(1)


def calibrate(val,sizes):
    scores,stop,y = val[:3]
    correct = hits(scores,y[:,None],sizes)
    options = torch.cat((stop.flatten(0,1).amin(0,keepdim=True),
                         torch.quantile(stop.flatten(0,1),torch.linspace(0,1,21,device=y.device),dim=0),
                         stop.new_zeros(1,len(sizes)),stop.amax((0,1))[None]+1))
    steps = torch.stack([exits(stop,t) for t in options],1)
    accuracy = correct.gather(1,steps).float().mean(0)
    cost = steps.float().mean(0).masked_fill(accuracy<accuracy.amax(0)-.0025,torch.inf)
    return options.gather(0,cost.argmin(0,keepdim=True))[0]


def stopped(batch,sizes,threshold):
    scores,stop,y = batch[:3]
    at = exits(stop,threshold)
    chosen = torch.cat([part[torch.arange(len(y),device=y.device),idx] for part,idx in
                        zip(scores.split(sizes,-1),at.T,strict=True)],1)
    return chosen,dict(accuracy=hits(chosen,y,sizes).float().mean().item(),
                       rounds=1+at.amax(1).float().mean().item())


@torch.no_grad()
def calibrate_control(model,name,xs,y,split,limit):
    device = next(model.parameters()).device
    sizes = model.classes[name]
    def collect(part):
        ids = _sample(split,part,limit)
        scores,stop = [],[]
        for idx in ids.split(256):
            z,s,_,_ = model(name,[x[idx].to(device) for x in xs],8)
            scores.append(torch.cat([h.softmax(2) for h in z.split(sizes,2)],2))
            stop.append(s)
        return torch.cat(scores),torch.cat(stop),y[ids].to(device)
    threshold = calibrate(collect(1),sizes)
    test = collect(2)
    model.stop[name].bias.sub_(threshold)
    return dict(native=stopped(test,sizes,0)[1],calibrated=stopped(test,sizes,threshold)[1],
                threshold=threshold.tolist())


@torch.no_grad()
def measure(m,w,batch,sizes):
    scores,_,y,source = batch
    pred = torch.cat([m.solver.execute(w,first.transpose(0,1),11)[...,-1]
                      for first in source.split(256)],2).transpose(1,2)
    if not torch.isfinite(pred).all():
        raise ValueError("nonfinite predictions")
    hit = hits(pred,y,sizes)
    return pred,dict(count=len(y),curve=hit.float().mean((1,2)).tolist(),
                repaired=(~hit[:-1]&hit[1:]).float().mean((1,2)).tolist(),
                broken=(hit[:-1]&~hit[1:]).float().mean((1,2)).tolist())


@torch.no_grad()
def evaluate(m,data):
    bank,report = {},{}
    for name,((source,scores,labels),val,test) in data.items():
        sizes = m.base.classes[name]
        c = torch.arange(labels.size(1),device=labels.device)[:,None]
        s,_ = episode(labels.T,24)
        args = source[s,c],scores[s,:,c],labels[s,c]
        w = m.fit_scores(*args)
        bank[name] = w.cpu()
        vp,vmetrics = measure(m,w,val,sizes)
        tp,tmetrics = measure(m,w,test,sizes)
        base_val,_ = stopped(val,sizes,0)
        base_test,calibrated = stopped(test,sizes,0)
        weights = (.01,.05,.1,.25)
        acc = torch.stack([hits(base_val+r*vp,val[2],sizes).float().mean((1,2)) for r in weights])
        i,j = divmod(acc.argmax().item(),11)
        m.policy[name] = dict(rounds=j+1,weight=weights[i])
        joint = hits(base_test+weights[i]*tp[j],test[2],sizes).float().mean().item()
        first = hits(test[0][:,0],test[2],sizes).float().mean().item()
        report[name] = dict(val=vmetrics,test=tmetrics,first=first,calibrated=calibrated,
                            joint=joint,weight=weights[i],rounds=j+1,
                            dense=measure(m,m.fit_scores(*args,dense=True),test,sizes)[1])
    return bank,report


def run(root,checkpoint,limit,control_path):
    base = restore(checkpoint)
    if set(base.stats)!=set(tasks_for("recorded")):
        raise ValueError("expected recorded five-task checkpoint")
    control = restore(control_path)
    if control.kind!="looped" or control.stats.keys()!=base.stats.keys():
        raise ValueError("expected recorded looped control")
    torch.testing.assert_close(control.stats,base.stats)
    control.cuda()
    root.mkdir(parents=True)
    torch.set_num_threads(3)
    base.cuda()
    encoder = ProgramOne(base,"discovery").eval()
    data,cal,reference = {},{},{}
    for name in tasks_for("recorded"):
        sizes = base.classes[name]
        data[name],reference[name] = cache(encoder,name,limit,control)
        _,val,test = data[name]
        threshold = calibrate(val,sizes)
        cal[name] = dict(native=stopped(test,sizes,0)[1],calibrated=stopped(test,sizes,threshold)[1],
                         threshold=threshold.tolist())
        with torch.no_grad():
            base.stop[name].bias.sub_(threshold)
            for batch in (val,test):
                batch[1].sub_(threshold)
        print(name,cal[name],flush=True)
    (root/"stop.json").write_text(json.dumps(cal,allow_nan=False))
    (root/"looped.json").write_text(json.dumps(reference,allow_nan=False))
    torch.save(control.checkpoint(),root/"looped.pt")
    torch.save(base.checkpoint(),root/"calibrated.pt")
    for seed in (17,29,41):
        for kind in ("discovery","shared"):
            torch.manual_seed(seed)
            m = ProgramOne(base,kind).cuda().eval()
            loss = train(m,data)
            torch.manual_seed(seed)
            bank,report = evaluate(m,data)
            tag = root/f"{kind}-{seed}"
            torch.save(m.checkpoint(bank),tag.with_suffix(".pt"))
            tag.with_suffix(".json").write_text(json.dumps(report,allow_nan=False))
            print(tag,loss,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("control",type=Path)
    parser.add_argument("--limit",type=int,required=True)
    args = parser.parse_args()
    run(args.output,args.checkpoint,args.limit,args.control)
