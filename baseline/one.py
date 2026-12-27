"""One shared workspace for six real-data tasks."""
import torch
from torch import nn
from torch.nn import functional as F

from core.adaptive import Transition
from core.dynamic import Population
from loops.library import Waves


class One(nn.Module):
    classes = {"image": (10,), "text": (4,), "numbers": (7,), "audio": (50,),
               "grid": (4,4,4,25,10,4), "gqa": (2,)}
    streams = {"image": ("image",), "text": ("words",), "numbers": ("numbers",),
               "audio": ("sound",), "grid": ("video","sound"), "gqa": ("scene","words")}

    def __init__(self,kind,width):
        super().__init__()
        self.kind,self.width = kind,width
        self.stats = {}
        dims = dict(image=192,words=16,numbers=6,sound=64,video=768,scene=768)
        self.words = nn.Embedding(32768,16,padding_idx=0)
        self.adapters = nn.ModuleDict({k:nn.Sequential(nn.Linear(d,width),nn.GELU(),
                                                      nn.Linear(width,width)) for k,d in dims.items()})
        self.input_norm = nn.LayerNorm(width)
        self.pos = nn.Parameter(torch.randn(8,width)*.1)
        self.fuse = nn.Linear(2*width,1)
        self.norm = nn.LayerNorm(width)
        self.vote = nn.Linear(width,1)
        self.head = nn.ModuleDict({k:nn.Linear(width,sum(c)) for k,c in self.classes.items()})
        self.stop = nn.ModuleDict({k:nn.Linear(width,len(c)) for k,c in self.classes.items()})
        if kind in ("looped","untied"):
            self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(
                width,4,6*width,batch_first=True,dropout=0.,activation="gelu")
                for _ in range(8 if kind=="untied" else 1))
        elif kind in ("operator","dynamic","gated","unanchored"):
            self.core = Transition(width,4 if kind=="dynamic" else 8)
            with torch.no_grad():
                self.core.activate.bias[1] += 1
            if kind=="dynamic":
                self.population = Population(width,8)
            self.propose = nn.Linear(2*width,2*width)
            if kind!="gated":
                self.basis = Waves()
                self.select = nn.Linear(width,8)
                self.bank = nn.Parameter(torch.randn(8,12)*.2)
        else:
            raise ValueError(kind)

    def encode(self,name,xs):
        parts = []
        for key,x in zip(self.streams[name],xs,strict=True):
            if x is None:
                if name!="grid":
                    raise ValueError("only GRID permits missing streams")
                continue
            if key=="words":
                x = self.words(x)
            h = self.adapters[key](x)
            n = 4 if name=="gqa" else 8
            parts.append(F.adaptive_avg_pool1d(h.transpose(1,2),n).transpose(1,2))
        if not parts:
            raise ValueError("missing observations")
        if name=="grid" and len(parts)==2:
            video,audio = parts
            gate = self.fuse(torch.cat(parts,2)).sigmoid()
            if self.training:
                draw = torch.rand(len(video),1,1,device=video.device)
                gate = torch.where(draw<.1,0.,torch.where(draw>.9,1.,gate))
            x = torch.lerp(audio,video,gate)
        else:
            x = torch.cat(parts,1)
        return self.input_norm(x+self.pos),parts

    def initial(self,name,xs,rounds):
        if rounds<1 or (self.kind=="untied" and rounds>8):
            raise ValueError("invalid round budget")
        x,parts = self.encode(name,xs)
        h = x
        if hasattr(self,"core"):
            initial = x.reshape(len(x),len(self.core.seed),-1,self.width).mean(2)
            h = self.core.seed.expand_as(initial) if self.kind=="unanchored" else initial+self.core.seed
        valid = torch.ones(h.shape[:2],dtype=torch.bool,device=x.device)
        return x,parts,h,valid

    def step(self,x,h,valid,i):
        if hasattr(self,"blocks"):
            h = self.blocks[i if self.kind=="untied" else 0](h if i==0 else self.norm(h+x))
            stats = h.new_ones(3)
            stats[2] = 8
        else:
            z,on,links = self.core.advance(x,h,False,valid)
            route = (z@z.transpose(1,2)/self.width**.5).masked_fill(~valid[:,None],-torch.inf)
            value,gate = self.propose(torch.cat((z,route.softmax(2)@z),2)).chunk(2,2)
            if self.kind=="gated":
                update = F.gelu(value)
            else:
                coeff = self.select(z).softmax(2)@self.bank
                update = (self.basis(value.unsqueeze(-1))*coeff.unsqueeze(2)).sum(-1)
            proposal = self.norm(z+gate.sigmoid()*update)
            h = torch.lerp(h,h+.25*proposal,on.unsqueeze(2))
            count = valid.float().sum(1)
            stats = torch.stack(((on.sum(1)/count).mean(),
                                      (links.sum((1,2))/count.square()).mean(),count.mean())).detach()
        trust = self.vote(h).squeeze(2).masked_fill(~valid,-torch.inf).softmax(1)
        return h,(h*trust[:,:,None]).sum(1),stats

    def forward(self,name,xs,rounds):
        x,parts,h,valid = self.initial(name,xs,rounds)
        states,stats = [],[]
        for i in range(rounds):
            h,state,work = self.step(x,h,valid,i)
            states.append(state)
            stats.append(work)
            if self.kind=="dynamic" and i+1<rounds:
                h,valid,_,_ = self.population(h,valid)
        states = torch.stack(states,1)
        return self.head[name](states),self.stop[name](states.detach()),torch.stack(stats),parts

    @torch.inference_mode()
    def predict(self,name,xs,rounds=8,*,refine=None):
        """Finalize each head once and remove completed samples between rounds."""
        if self.training:
            raise ValueError("prediction requires eval mode")
        x,_,h,valid = self.initial(name,xs,rounds)
        ids = torch.arange(len(x),device=x.device)
        used = ids.new_zeros(len(x),len(self.classes[name]))
        out = torch.empty_like(used)
        for i in range(rounds):
            h,state,_ = self.step(x,h,valid,i)
            z = self.head[name](state)
            scores = self.stop[name](state)
            if not (torch.isfinite(z).all() & torch.isfinite(scores).all()):
                raise ValueError("nonfinite predictions")
            heads = z.split(self.classes[name],1)
            if refine is not None:
                if i==0:
                    correction = refine(state)
                    if correction.shape!=z.shape or not torch.isfinite(correction).all():
                        raise ValueError("invalid score correction")
                heads = [head.softmax(1)+delta for head,delta in
                         zip(heads,correction[ids].split(self.classes[name],1),strict=True)]
            pred = torch.stack([head.argmax(1) for head in heads],1)
            done = (scores>=0) | (i+1==rounds)
            first = done & (used[ids]==0)
            rows,heads = first.nonzero(as_tuple=True)
            out[ids[rows],heads] = pred[rows,heads]
            used[ids[rows],heads] = i+1
            keep = (used[ids]==0).any(1)
            ids = ids[keep]
            if not len(ids):
                break
            x,h,valid = x[keep],h[keep],valid[keep]
            if self.kind=="dynamic":
                h,valid,_,_ = self.population(h,valid)
        return out,used

    def normalize(self,name,xs):
        if name not in self.stats:
            raise ValueError("no training statistics for this task")
        result = []
        for x,moments in zip(xs,self.stats[name],strict=True):
            if x is None or moments is None:
                result.append(x)
            else:
                mean,scale = moments
                result.append((x-mean.to(x.device))/scale.to(x.device))
        return result

    def checkpoint(self,stats=None):
        return dict(kind=self.kind,width=self.width,state=self.state_dict(),
                    stats=self.stats if stats is None else stats)


def restore(path):
    item = torch.load(path,weights_only=True,map_location="cpu")
    model = One(item["kind"],item["width"])
    model.load_state_dict(item["state"])
    model.stats = item.get("stats",{})
    return model.eval()
