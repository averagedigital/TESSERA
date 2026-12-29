"""Answer-only routing on shuffled chains and spatial label propagation."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from core.adaptive import Transition
from loops.graph_exit import probabilities
from loops.library import Waves
from loops.reasoning import SEEDS

KINDS = ("mlp","gru","transformer","perceiver","operator","transition")
N,D = 48,8


def sample(n,seed,device="cpu",*,spatial=False,depths=(1,4,12)):
    g = torch.Generator(device=device).manual_seed(seed)
    row = torch.arange(n,device=device)
    d = torch.tensor(depths,device=device)[row%len(depths)]
    label = (row//len(depths))%3
    order = torch.rand(n,N,generator=g,device=device).argsort(1)
    i = torch.arange(N,device=device)
    parent = (i-(i%16!=0).long()).expand(n,-1)
    if spatial:
        # Three 4x4 regions with a seed at one corner and paths toward it.
        side = i%4
        up = (i%16)//4
        left = (side>0)&((up==0)|(torch.rand(n,N,generator=g,device=device)<.5))
        parent = torch.where(left,i-1,torch.where(up>0,i-4,i))
        level = side+up
        d = torch.tensor((1,4,6),device=device)[row%3]
        pick = torch.rand(n,16,generator=g,device=device).masked_fill(level[:16]!=d[:,None],-1)
        offset = pick.argmax(1)
    else:
        offset = d
    refs = torch.empty_like(order).scatter_(1,order,order.gather(1,parent))
    values = torch.zeros(n,N,3,device=device)
    values[row[:,None],order[:,::16]] = torch.eye(3,device=device)
    q = order[row,16*label+offset]
    return refs,values,q,label,d


def temporal(n,seed,device="cpu"):
    # Read the last write to a register through intervening reads.
    g = torch.Generator(device=device).manual_seed(seed)
    reg = torch.randint(4,(n,N),generator=g,device=device)
    write = torch.rand(n,N,generator=g,device=device)<.2
    reg[:,:4] = torch.arange(4,device=device)
    write[:,:4] = True
    write[:,-1] = False
    values = F.one_hot(torch.randint(2,(n,N),generator=g,device=device),3).float()*write[:,:,None]
    refs = torch.empty_like(reg)
    previous = torch.zeros(n,4,dtype=torch.long,device=device)
    rows = torch.arange(n,device=device)
    for t in range(N):
        refs[:,t] = torch.where(write[:,t],t,previous[rows,reg[:,t]])
        previous[rows,reg[:,t]] = t
    same = reg==reg[:, -1:]
    last = ((same&write)*torch.arange(N,device=device)).amax(1)
    d = (same&(torch.arange(N,device=device)>last[:,None])).sum(1)
    return refs,values,torch.full_like(last,N-1),values[rows,last].argmax(1),d


def disguise(refs,values):
    permutation = torch.randperm(N,generator=torch.Generator().manual_seed(997)).to(refs.device)
    blank = values.clone()
    blank[:,:,2] = 0
    return permutation[refs],blank


def macs(kind):
    cross = 4*D*D+2*N*D
    # Per node per round, including dense pointer read. Excludes shared heads.
    latent = 12
    bridge = 2*(N+latent)*D*D+2*N*latent*D
    inner = latent*(4*D*D+2*latent*D+2*D*408)
    return N*D+dict(transition=cross+8*D*D+4*D+2*N*D,
                    transformer=cross+2*D*82,mlp=3*D*97,
                    gru=3*D*81+6*D*D,gated=2*N*D+4*D*49,operator=2*N*D+4*D*46+D*12,
                    perceiver=(2*bridge+inner)//N)[kind]


class Router(nn.Module):
    def __init__(self,kind,hidden=False):
        super().__init__()
        self.kind = kind
        self.encode = nn.Linear(3,D)
        self.head = nn.Linear(D,3)
        self.stop = nn.Linear(D,1)
        self.match = nn.Parameter(torch.zeros(N,N) if hidden else torch.full((N,),.3))
        self.norm = nn.LayerNorm(D)
        if kind=="transition":
            self.block = Transition(D,N)
        elif kind=="transformer":
            self.block = nn.TransformerEncoderLayer(D,2,82,dropout=0.,batch_first=True)
        elif kind=="perceiver":
            self.seed = nn.Parameter(torch.randn(12,D)*.2)
            self.read = nn.MultiheadAttention(D,2,batch_first=True)
            self.block = nn.TransformerEncoderLayer(D,2,408,dropout=0.,batch_first=True)
            self.write = nn.MultiheadAttention(D,2,batch_first=True)
        elif kind in ("mlp","gru","operator","gated"):
            width = {"mlp":97,"gru":81,"operator":46,"gated":49}[kind]
            self.block = nn.Sequential(nn.Linear(2*D,width),nn.GELU(),
                                       nn.Linear(width,2*D if kind in ("operator","gated") else D))
            if kind=="gru":
                self.cell = nn.GRUCell(D,D)
            if kind=="operator":
                self.basis = Waves()
                self.coef = nn.Parameter(torch.randn(12)*.2)
        else:
            raise ValueError(kind)

    def forward(self,refs,values,q,rounds):
        x = self.encode(values)
        h = x
        rows = torch.arange(len(x),device=x.device)
        scores = self.match[refs] if self.match.ndim==2 else F.one_hot(refs,N)*self.match
        weights = (scores*16).softmax(2)
        states,updates,edges = [],[],[]
        for _ in range(rounds):
            msg = weights@h
            z = msg+x
            if self.kind=="transition":
                candidate,on,links = self.block.advance(x,z,False)
                h = h+on.unsqueeze(2)*(candidate-h)
                updates.append(on.mean(1))
                edges.append(links.mean((1,2)))
            elif self.kind=="transformer":
                h = self.block(z)
            elif self.kind=="perceiver":
                a = self.read(self.seed.expand(len(x),-1,-1),z,z,need_weights=False)[0]
                a = self.block(a)
                h = z+self.write(z,a,a,need_weights=False)[0]
            elif self.kind in ("operator","gated"):
                route = (z@z.transpose(1,2)/D**.5).softmax(2)
                v,gate = self.block(torch.cat((z,route@z),2)).chunk(2,2)
                value = self.basis(v.unsqueeze(-1))@self.coef if self.kind=="operator" else F.gelu(v)
                h = z+gate.sigmoid()*value
            else:
                h0 = self.block(torch.cat((msg,x),2))
                h = self.cell(h0.flatten(0,1),h.flatten(0,1)).view_as(h) if self.kind=="gru" else h0
            h = self.norm(h)
            states.append(h[rows,q])
        trace = torch.stack(states,1)
        stop = self.stop(trace.detach()).squeeze(2)
        active = torch.stack(updates,1) if updates else torch.ones_like(stop)
        return self.head(trace),stop,active,torch.stack(edges,1) if edges else None


def exit_round(s):
    return torch.cat((s[:,:-1]>=0,torch.ones_like(s[:,:1],dtype=torch.bool)),1).long().argmax(1)


@torch.no_grad()
def measure(m,data,rounds,fixed=None):
    refs,values,q,y,d = data
    if m.match.ndim==2:
        refs,values = disguise(refs,values)
    z,s,u,e = m(refs,values,q,rounds)
    correct = z.argmax(2)==y[:,None]
    curve = correct.float().mean(0)
    if fixed is None:
        return int(curve.argmax())+1
    stops = exit_round(s)
    ok = correct.gather(1,stops[:,None]).flatten()
    def group(mask):
        if not mask.any():
            return None
        return dict(n=int(mask.sum()),accuracy=float(ok[mask].float().mean()),
                    rounds=float(stops[mask].float().mean()+1))
    confidence = z.softmax(2).amax(2).masked_fill(torch.arange(rounds,device=d.device)>stops[:,None],-1)
    history = correct.gather(1,confidence.argmax(1,keepdim=True))
    stats = dict(history=float(history.float().mean()),curve=curve.tolist(),fixed=float(curve[fixed-1]),chosen=group(d>0),
                 repaired=int((~correct[:,:-1]&correct[:,1:]).sum()),
                 broken=int((correct[:,:-1]&~correct[:,1:]).sum()),
                 lost=int((correct.any(1)&~ok).sum()),active=float(u.mean()),
                 edges=None if e is None else float(e.mean()),missing=group(y==2),
                 depth={int(k):group(d==k) for k in d.unique()})
    return stats


@torch.no_grad()
def confirm(m,device):
    out = []
    for i in range(801,811):
        refs,v,q,y,d = temporal(900,i,device)
        z,s,_,_ = m(refs,v,q,12)
        stops = exit_round(s)
        pred = z.argmax(2)
        swapped = m(refs.roll(1,0),v,q,12)[0].argmax(2)
        chosen = pred.gather(1,stops[:,None]).flatten()
        out.append(torch.stack([y,d,chosen,pred[:,-1],swapped[:,-1],stops+1],1).cpu())
    return torch.cat(out)


def trial(kind,seed,device,output,hidden=False):
    torch.manual_seed(seed)
    m = Router(kind,hidden).to(device)
    opt = torch.optim.AdamW(m.parameters(),lr=.004)
    for i in range(400):
        refs,values,q,y,_ = sample(90,seed*1000+i,device)
        if hidden:
            refs,values = disguise(refs,values)
        z,s,_,_ = m(refs,values,q,12)
        error = F.cross_entropy(z.transpose(1,2),y[:,None].expand(-1,12),reduction="none")
        risk = error.detach()+.02*torch.arange(12,device=device)
        loss = error.mean()+(probabilities(s[:,:-1])*risk).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")
    m.eval()
    fixed = measure(m,sample(900,113,device),12)
    test = sample(900,114,device)
    result = dict(fixed=fixed,macs=macs(kind),params=sum(p.numel() for p in m.parameters()),
                  test=measure(m,test,12,fixed),
                  deeper=measure(m,sample(900,115,device,depths=(13,14,15)),15,fixed),
                  spatial=measure(m,sample(900,116,device,spatial=True),12,fixed))
    result["temporal"] = measure(m,temporal(900,117,device),12,fixed)
    if hidden:
        keys = torch.arange(N,device=device)
        ids,_ = disguise(keys,test[1])
        result["recovered"] = int((m.match[ids].argmax(1)==keys).sum())
    swapped = (test[0].roll(1,0),*test[1:])
    result["swapped"] = measure(m,swapped,12,fixed)
    if kind=="transition":
        for name,layer,replace in (
                ("no_links",m.block.router,lambda a,b,z: torch.zeros_like(z)),
                ("all_on",m.block.activate,lambda a,b,z: torch.zeros_like(z)+z.new_tensor([0,1]))):
            hook = layer.register_forward_hook(replace)
            result[name] = measure(m,test,12,fixed)
            hook.remove()
    tag = output/f"{kind}-{seed}"
    if not hidden:
        torch.save(confirm(m,device),tag.with_suffix(".confirm"))
    torch.save(m.state_dict(),tag.with_suffix(".pt"))
    tag.with_suffix(".json").write_text(json.dumps(result,allow_nan=False))
    print(tag,result["test"]["chosen"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),required=True)
    parser.add_argument("--hidden",action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    for seed in SEEDS:
        for kind in (KINDS if args.hidden else (*KINDS,"gated")):
            trial(kind,seed,args.device,args.output,args.hidden)
