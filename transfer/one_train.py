"""Joint training and continual learning on the same six Hugging Face splits."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from baseline.one import One
from loops.graph_exit import probabilities
from loops.reasoning import SEEDS
from transfer.one_eval import evaluate, interventions, operator_effects, profile, unseen
from transfer.real import load


# Shared and untied widths at approximately 1, 10, 50 and 100 million parameters.
WIDTHS = ((112,56),(608,256),(1456,600),(2080,856))


def schedule(tasks,steps,replay):
    return [tasks[(i//4)%(len(tasks)-1)] if replay and len(tasks)>1 and i%4==3 else tasks[-1]
            for i in range(steps)]


def objective(m,name,xs,y):
    z,s,_,parts = m(name,xs,8)
    losses = [F.cross_entropy(a.transpose(1,2),b[:,None].expand(-1,8),reduction="none")
              for a,b in zip(z.split(m.classes[name],2),y.T,strict=True)]
    error = torch.stack(losses,2)
    risk = error.detach()+.005*torch.arange(8,device=y.device)[None,:,None]
    exit_prob = probabilities(s[:,:-1].transpose(1,2)).transpose(1,2)
    loss = error.mean()+(exit_prob*risk).sum(1).mean()
    if name=="grid":
        a,b = [F.normalize(p.mean(1),dim=1) for p in parts]
        same = (y[:,None]==y[None]).all(2)
        sim = (a@b.T)/.1
        target = same.float()/same.sum(1,keepdim=True)
        loss = loss+.025*(F.cross_entropy(sim,target)+F.cross_entropy(sim.T,target))
    return loss


def streams(seed):
    return {name:torch.Generator().manual_seed(seed+i) for i,name in enumerate(One.classes)}


def epochs(ids,count,batch,generator):
    for _ in range(count):
        yield from ids[torch.randperm(len(ids),generator=generator)].split(batch)


def batches(data,sequence,generators,batch):
    groups = {name:torch.where(split==0)[0] for name,(_,_,split) in data.items()}
    for name in sequence:
        train = groups[name]
        yield name,train[torch.randint(len(train),(batch,),generator=generators[name])]


def fit(m,data,sequence,batch):
    opt = torch.optim.AdamW(m.parameters(),lr=.002*112/m.width,fused=True)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(sequence),eta_min=.00002)
    m.train()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    for name,ids in sequence:
        xs,y,_ = data[name]
        opt.zero_grad(set_to_none=True)
        loss = objective(m,name,[x[ids].cuda() for x in xs],y[ids].cuda())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        decay.step()
    torch.cuda.synchronize()
    return dict(seconds=perf_counter()-start,peak_mb=torch.cuda.max_memory_allocated()/2**20,
                params=sum(p.numel() for p in m.parameters()),steps=len(sequence),batch=batch)


def record(path,result):
    path.with_suffix(".json").write_text(json.dumps(result,allow_nan=False))
    print(path,result["train"],flush=True)


def joint(data,root,kind,seed,width,cycles,batch,deep,*,save=False):
    torch.manual_seed(seed)
    m = One(kind,width).cuda()
    tag = root/f"{kind}-{width}-{seed}"
    train = fit(m,data,list(batches(data,list(data)*cycles,streams(seed),batch)),batch)
    print(tag,"train",train,flush=True)
    val = evaluate(m,data,1,512,8)
    test = evaluate(m,data,2,512,8)
    long = evaluate(m,data,2,512,128) if deep and kind!="untied" else {}
    changes = interventions(m,data,2,512,8) if deep else {}
    if deep or save:
        torch.save(m.checkpoint(),tag.with_suffix(".pt"))
    record(tag,dict(train=train,val=val,test=test,long=long,interventions=changes))


def continual(data,root,seed,replay,steps):
    torch.manual_seed(seed)
    m = One("operator",112).cuda()
    results = []
    learned = []
    generators = streams(seed)
    for name in data:
        learned.append(name)
        train = fit(m,data,list(batches(data,schedule(learned,steps,replay),generators,128)),128)
        results.append(dict(task=name,train=train,test=evaluate(m,data,2,512,8)))
        m.pos.requires_grad_(False)
        m.input_norm.requires_grad_(False)
        for key in m.streams[name]:
            m.adapters[key].requires_grad_(False)
            if key=="words":
                m.words.requires_grad_(False)
    (root/f"replay-{replay}-{seed}.json").write_text(json.dumps(results,allow_nan=False))


def selected_rounds(val):
    selected = {}
    for name,metrics in val.items():
        curve = metrics["curve"]
        if not curve or not all(map(math.isfinite,curve)):
            raise ValueError("invalid validation curve")
        selected[name] = curve.index(max(curve))
    return selected


def full(data,root,kind,seed,stats,*,scan=False):
    if scan:
        from baseline.scan import build,checkpoint
        m = build(kind,seed).cuda()
        torch.manual_seed(seed)
    else:
        torch.manual_seed(seed)
        m = One(kind,112).cuda()
    counts = dict(image=12,numbers=1,text=4,audio=80,grid=20,gqa=3)
    generators = streams(seed)
    # Interleave complete passes while keeping each task's internal order.
    sequence = []
    for name,(_,_,split) in data.items():
        ids = torch.where(split==0)[0]
        order = list(epochs(ids,counts[name],512,generators[name]))
        sequence.extend(((i+1)/len(order),name,idx) for i,idx in enumerate(order))
    sequence.sort(key=lambda row:row[0])
    train = fit(m,data,[(name,idx) for _,name,idx in sequence],512)
    tag = root/f"{kind}-{seed}"
    if not scan:
        torch.save(m.checkpoint(stats),tag.with_suffix(".pt"))
    limit = max(len(y) for _,y,_ in data.values())
    val = evaluate(m,data,1,limit,8)
    if scan:
        at = selected_rounds(val)
        m.stats = stats
        item = checkpoint(m,seed,at)
        torch.save(item,tag.with_suffix(".pt"))
        test = evaluate(m,data,2,limit,8)
        def score(metrics):
            return 100*sum(v["curve"][at[k]] for k,v in metrics.items())/len(metrics)
        record(tag,dict(spec=item["spec"],seed=seed,train=train,val=val,test=test,at=at,
                        val_score=score(val),test_score=score(test)))
        return
    test = evaluate(m,data,2,limit,8)
    xs,y,split = data["grid"]
    held = split.masked_fill(~unseen(y,split),-1)
    novel = evaluate(m,{"grid":(xs,y,held)},2,limit,8)
    effects = operator_effects(m,data,2,2048) if kind=="operator" else {}
    timing = {}
    for name,(xs,_,split) in data.items():
        ids = torch.where(split==2)[0][:128]
        timing[name] = profile(m,name,[x[ids].cuda() for x in xs])
    record(tag,dict(train=train,val=val,test=test,novel=novel,effects=effects,timing=timing,
                    matched=evaluate(m,data,2,2048,8),interventions=interventions(m,data,2,2048,8)))


def tasks_for(study):
    tasks = ("image","numbers","text","audio","grid")
    return tasks if study in ("recorded","scan") else tasks+("gqa",)


def run(output,study):
    output.mkdir(parents=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    data,stats = {},{}
    for name in tasks_for(study):
        data[name] = load(name,stats=stats)
        print(name,data[name][2].bincount().tolist(),flush=True)
    if study=="scan":
        for seed in SEEDS:
            for kind in ("scan","looped"):
                full(data,output,kind,seed,stats,scan=True)
        full(data,output,"untied",SEEDS[0],stats,scan=True)
        return
    if study in ("full","recorded"):
        for kind in ("operator","looped"):
            full(data,output,kind,SEEDS[0],stats)
        return
    for seed in SEEDS:
        if study=="joint":
            for kind in ("operator","looped","gated","dynamic","untied"):
                joint(data,output,kind,seed,112,192,128,True)
        elif study=="continual":
            for replay in (False,True):
                continual(data,output,seed,replay,192)
            for name in data:
                (output/name).mkdir(exist_ok=True)
                joint({name:data[name]},output/name,
                      "operator",seed,112,192,128,False)
        elif study=="capacity":
            joint(data,output,"unanchored",seed,112,192,128,False)
            if seed==SEEDS[0]:
                for width,untied in WIDTHS:
                    if width!=112:
                        for kind in ("operator","looped"):
                            joint(data,output,kind,seed,width,192,128,False,save=True)
                    joint(data,output,"untied",seed,untied,192,128,False,save=True)
        elif study=="scale":
            for width,untied in WIDTHS:
                for kind in ("operator","looped"):
                    joint(data,output,kind,seed,width,20,16,False)
                joint(data,output,"untied",seed,untied,20,16,False)
            break


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("study",choices=("joint","continual","scale","full","capacity","recorded","scan"))
    run(**vars(parser.parse_args()))
