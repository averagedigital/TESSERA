"""Frozen transfer on a discrete ring with elastic contact and uniform drift."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from loops.reasoning import SEEDS
from loops.real_operators import make_solver
from loops.tournament import KINDS, Reader, costs

SIZE = 19
WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen".split()


def scenes():
    x = torch.cartesian_prod(torch.arange(SIZE),torch.arange(SIZE),torch.arange(-2,3),torch.arange(-2,3))
    x = x[x[:,0]!=x[:,1]]
    key = x[:,0]*5+x[:,2]+2
    other = x[:,1]*5+x[:,3]+2
    held = torch.rand(SIZE*5,SIZE*5,generator=torch.Generator().manual_seed(113))<.2
    mask = held[key.minimum(other),key.maximum(other)]
    return x[~mask],x[mask]


def contact(x):
    p,v = x.chunk(2,1)
    return ((p+v)%SIZE).diff(dim=1).squeeze(1)==0


def future(x,drift):
    p,v = x.chunk(2,1)
    return (p+v+torch.where(contact(x)[:,None],v.flip(1),v)+drift)%SIZE


def observe(x,mode,drift):
    p,v = x.chunk(2,1)
    cell = (p[:,None]+torch.arange(-3,1)[None,:,None]*v[:,None]).flatten(1)%SIZE
    if mode=="numbers":
        angle = cell*(2*torch.pi/SIZE)
        z = torch.stack((angle.cos(),angle.sin()),-1)
    elif mode=="video":
        z = (-(cell[...,None]-torch.arange(SIZE)).float().square()).exp()
    elif mode=="text":
        vocab = sorted(WORDS)
        ids = torch.tensor([vocab.index(w) for w in WORDS])
        z = F.one_hot(ids[cell],SIZE).float()
    elif mode=="sound":
        z = ((cell[...,None]+1)*torch.arange(40)*(2*torch.pi/40)).sin()
    else:
        raise ValueError(mode)
    return torch.cat((z,torch.full_like(z[...,:1],drift)),2)


def calibrate(m,x,source,target,explicit,*,nonlinear=False,long=False):
    # Each row is an isolated observation. Neither velocity nor future is a target.
    a = deepcopy(m)
    src,dst = [torch.cat([observe(x,k,d) for d in (0,1)]).flatten(0,1) for k in (source,target)]
    pairs = torch.cat((dst,src),1).unique(dim=0)
    dst,src = pairs.split((dst.size(1),src.size(1)),1)
    project = a.inputs[0]
    goal = src if explicit else F.gelu(project(src)).detach()
    layer = nn.Linear(dst.size(1),src.size(1) if explicit else 32)
    if nonlinear:
        layer = nn.Sequential(nn.Linear(dst.size(1),64),nn.GELU(),nn.Linear(64,goal.size(1)))
    long = long or nonlinear
    opt = torch.optim.AdamW(layer.parameters(),lr=.01 if long else .04)
    for _ in range(1000 if long else 250):
        z = layer(dst)
        loss = F.mse_loss(z if explicit else F.gelu(z),goal)
        opt.zero_grad()
        loss.backward()
        opt.step()
    a.inputs[0] = nn.Sequential(layer,project) if explicit else layer
    return a


def fit(m,x,y,seed,steps):
    opt = torch.optim.AdamW(m.parameters(),lr=.003)
    g = torch.Generator().manual_seed(seed)
    m.train()
    for _ in range(steps):
        ids = torch.randint(len(x),(128,),generator=g)
        loss = F.cross_entropy(m([x[ids]]).view(-1,SIZE),y[ids].flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite loss")
    return m.eval()


@torch.no_grad()
def score(m,x,y,hit):
    pred = m([x]).view(-1,2,SIZE).argmax(2)
    ok = (pred==y).all(1).float()
    return dict(exact=ok.mean().item(),contact=ok[hit].mean().item(),free=ok[~hit].mean().item())


def trial(kind,seed,root):
    torch.manual_seed(seed)
    train,test = scenes()
    hit = contact(test)
    stats = dict(train=len(train),test=len(test),contacts=int(hit.sum()),flops=costs(kind))
    y = future(test,0)
    def evaluate(m,mode,d=0):
        return score(m,observe(test,mode,d),future(test,d),hit)
    for source,target in (("numbers","video"),("video","numbers")):
        x = observe(train,source,0)
        m = Reader(kind,[x.size(2)],[SIZE,SIZE])
        fit(m,x,future(train,0),seed,800)
        stats[source] = evaluate(m,source)
        torch.save(m.state_dict(),root/f"{kind}-{seed}-{source}.pt")
        if source=="video":
            stats["reverse"] = evaluate(calibrate(m,train,source,target,False),target)
            continue
        adapters = {}
        for mode in ("video","text","sound"):
            a = calibrate(m,train,source,mode,False)
            stats["to_"+mode] = evaluate(a,mode)
            stats["explicit_"+mode] = evaluate(calibrate(m,train,source,mode,True),mode)
            adapters[mode] = a.inputs[0]
            if mode=="video":
                stats["shuffled"] = score(a,observe(test,mode,0).roll(1,0),y,hit)
                video = a
        vx = observe(train,"video",0)
        ids = torch.randperm(len(train),generator=torch.Generator().manual_seed(seed))
        for n in (32,256,1024):
            torch.manual_seed(seed)
            fresh = Reader(kind,[vx.size(2)],[SIZE,SIZE])
            random = deepcopy(fresh).requires_grad_(False)
            random.head.requires_grad_(True)
            for name,model in (("transfer",deepcopy(video)),("scratch",fresh),("random",random)):
                fit(model,vx[ids[:n]],future(train[ids[:n]],0),seed,200)
                stats[f"{name}_{n}"] = evaluate(model,"video")
        # Rehearse old scenes, excluding contact from every new-law example.
        free = train[~contact(train)]
        fit(m,torch.cat((x,observe(free,source,1))),
            torch.cat((future(train,0),future(free,1))),seed,400)
        stats["retained"] = evaluate(m,source)
        stats["drift"] = evaluate(m,source,1)
        for mode,layer in adapters.items():
            a = deepcopy(m)
            a.inputs[0] = layer
            stats["drift_"+mode] = evaluate(a,mode,1)
    return stats


def balanced(x,seed):
    hit = contact(x)
    g = torch.Generator().manual_seed(seed)
    return torch.cat([pool[torch.randint(len(pool),(len(x)//2,),generator=g)]
                      for pool in (x[hit],x[~hit])])


@torch.no_grad()
def program(m,support,query):
    # Four independent scalar targets share the same demonstrations.
    x = observe(support,"numbers",0)[:,:,:2].flatten(1)
    q = query[:,:,:2].flatten(1)
    angle = future(support,0)*(2*torch.pi/SIZE)
    y = torch.stack((angle.cos(),angle.sin()),-1).flatten(1)
    if m is None:
        z = q@torch.linalg.pinv(x)@y
    else:
        def augment(v):
            return F.pad(v,(0,1)).expand(4,-1,-1)
        src = augment(x)
        dst = src.clone()
        dst[:,:,-1] = y.T
        w = m.induce(src,dst,dense=m.dense)
        z = m.execute(w,augment(q),1)[0,:,:,-1].T
    c,s = z.view(-1,2,2).unbind(2)
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite solver output")
    return (torch.atan2(s,c)*(SIZE/(2*torch.pi))).round().long()%SIZE


def controls(root,seed):
    train,test = scenes()
    x = balanced(train,seed)
    hit = contact(test)
    query = observe(test,"numbers",0)
    y = future(test,0)
    results = {}
    for kind in KINDS:
        torch.manual_seed(seed)
        m = fit(Reader(kind,[3],[SIZE,SIZE]),observe(x,"numbers",0),future(x,0),seed,800)
        results[kind] = score(m,query,y,hit)
    for kind in ("shared","transformer","dense","linear"):
        m = None
        if kind!="linear":
            m = make_solver(kind).eval()
            name = "shared" if kind=="dense" else kind
            m.load_state_dict(torch.load(root/"frozen"/f"{seed}-{name}.pt",map_location="cpu",weights_only=True))
        g = torch.Generator().manual_seed(seed)
        ok = torch.stack([(program(m,train[torch.randperm(len(train),generator=g)[:24]],query)==y).all(1)
                          for _ in range(16)]).float()
        results[kind+"_24"] = dict(exact=ok.mean().item(),contact=ok[:,hit].mean().item(),
                                   free=ok[:,~hit].mean().item())
    (root/f"controls-{seed}.json").write_text(json.dumps(results,allow_nan=False))


def stability(root,seed):
    train,test = scenes()
    free = train[~contact(train)]
    x = torch.cat((observe(train,"numbers",0),observe(free,"numbers",1)))
    y = torch.cat((future(train,0),future(free,1)))
    for kind in KINDS:
        torch.manual_seed(seed)
        stats = {}
        def load(source):
            m = Reader(kind,[observe(test[:1],source,0).size(2)],[SIZE,SIZE])
            m.load_state_dict(torch.load(root/f"{kind}-{seed}-{source}.pt",weights_only=True))
            return m.eval()
        def evaluate(m,mode,d):
            return score(m,observe(test,mode,d),future(test,d),contact(test))
        v = load("video")
        stats["reverse"] = evaluate(calibrate(v,train,"video","numbers",False,nonlinear=True),"numbers",0)
        base = load("numbers")
        modes = ("video","text","sound")
        adapters = {mode:calibrate(base,train,"numbers",mode,False).inputs[0] for mode in modes}
        for name in ("open","locked"):
            m = deepcopy(base)
            m.inputs.requires_grad_(name=="open")
            fit(m,x,y,seed,400)
            stats[name] = evaluate(m,"numbers",1)
            stats[name+"_old"] = evaluate(m,"numbers",0)
            for mode in modes:
                a = deepcopy(m)
                a.inputs[0] = adapters[mode]
                stats[name+"_"+mode] = evaluate(a,mode,1)
            stats[name+"_refit"] = evaluate(calibrate(m,train,"numbers","video",False),"video",1)
        stats["reverse_linear"] = evaluate(calibrate(v,train,"video","numbers",False,long=True),"numbers",0)
        for mode in modes:
            for nonlinear in (False,True):
                a = deepcopy(m)
                a.inputs[0] = calibrate(base,train,"numbers",mode,False,nonlinear=nonlinear,long=True).inputs[0]
                stats[f"{mode}_long_{nonlinear}"] = evaluate(a,mode,1)
        (root/f"stability-{kind}-{seed}.json").write_text(json.dumps(stats,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("--study",choices=("main","controls","stability"),default="main")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.study=="controls":
        controls(args.output,args.seed)
    elif args.study=="stability":
        stability(args.output,args.seed)
    else:
        for kind in KINDS:
            result = trial(kind,args.seed,args.output)
            (args.output/f"{kind}-{args.seed}.json").write_text(json.dumps(result,allow_nan=False))
            print(kind,result["numbers"],flush=True)
