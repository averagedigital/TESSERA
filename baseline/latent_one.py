"""Recurrent writes from differentiably induced class programs."""
import torch
from torch import nn
from torch.nn import functional as F

from baseline.one import One
from baseline.program_one import ProgramOne


class SlotMemory(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        if mode not in ("learned","uniform","fixed"):
            raise ValueError("invalid address policy")
        self.mode = mode
        self.read = nn.Linear(width,width,bias=False)
        self.write = nn.Linear(width,width,bias=False)
        self.replace = nn.Linear(width,1)
        self.value = nn.Linear(width,width)

    def address(self,slots,query,layer):
        keys = F.layer_norm(slots,(slots.size(-1),))
        logits = (keys*layer(query)[:,None]).sum(2)/slots.size(-1)**.5
        weights = logits.softmax(1)
        if self.mode=="uniform":
            return weights.mean(1,keepdim=True).expand_as(weights)
        if layer is self.write:
            # One destination in the forward pass, soft gradient in training.
            if self.mode=="fixed":
                return F.pad(torch.ones_like(weights[:,:1]),(0,slots.size(1)-1))
            hard = F.one_hot(weights.argmax(1),slots.size(1)).to(weights.dtype)
            weights = hard+(weights-weights.detach())
        if ((self.mode=="shift_read" and layer is self.read) or
                (self.mode=="shift_write" and layer is self.write)):
            weights = weights.roll(1,1)
        return weights

    def recall(self,previous,state):
        weights = self.address(previous,state,self.read)
        return state+.1*(weights[:,:,None]*previous).sum(1)

    def update(self,slots,state,delta):
        query = state+delta
        weights = self.address(slots,query,self.write)
        amount = weights*self.replace(query).sigmoid()
        value = self.value(state).tanh()+delta
        return torch.lerp(slots,value[:,None],amount[:,:,None])


class LatentOne(nn.Module):
    def __init__(self,width,retain,*,address=None):
        super().__init__()
        self.program = ProgramOne(One("operator",width),"discovery")
        self.base.requires_grad_(True)
        self.write = nn.Linear(4,1,bias=False)
        self.retain = retain
        if address is not None and not retain:
            raise ValueError("addressing requires retention")
        self.slots = SlotMemory(width,address) if address is not None else None

    @property
    def base(self):
        return self.program.base

    @property
    def solver(self):
        return self.program.solver

    def induce(self,name,xs,y,rows):
        x,_,h,valid = self.base.initial(name,xs,3)
        states = []
        for i in range(3):
            h,state,_ = self.base.step(x,h,valid,i)
            states.append(state)
        labels = torch.cat([v[:,None]==torch.arange(n,device=y.device)
                            for v,n in zip(y.T,self.base.classes[name],strict=True)],1)
        classes = torch.arange(labels.size(1),device=y.device)
        return self.program.induce(name,torch.stack(states,1)[rows],
                                   labels[rows,classes[:,None]],classes)

    def step(self,name,w,x,h,valid,i,prev):
        previous = h
        h,state,_ = self.base.step(x,h,valid,i)
        if self.slots is not None and i>0:
            state = self.slots.recall(previous,state)
        src = F.pad(self.program.source(name,state)[:,:,:3],(0,1)).transpose(0,1)
        memory = self.solver.step(w,src,src if prev is None else prev)
        strength = self.write(memory.tanh()).squeeze(2).T
        delta = .1*strength@F.normalize(self.base.head[name].weight,dim=1)
        if self.slots is not None:
            h = self.slots.update(h,state,delta)
        elif self.retain:
            h = h+delta[:,None]
        return h,state+delta,memory

    def forward(self,name,xs,w,rounds):
        x,parts,h,valid = self.base.initial(name,xs,rounds)
        states,prev = [],None
        for i in range(rounds):
            h,state,prev = self.step(name,w,x,h,valid,i,prev)
            states.append(state)
        z = torch.stack(states,1)
        return self.base.head[name](z),self.base.stop[name](z.detach()),parts

    @torch.inference_mode()
    def predict(self,name,xs,bank,rounds=8):
        if self.training:
            raise ValueError("prediction requires eval mode")
        x,_,h,valid = self.base.initial(name,xs,rounds)
        ids = torch.arange(len(x),device=x.device)
        w,prev = bank[name].to(x.device),None
        used = ids.new_zeros(len(x),len(self.base.classes[name]))
        out = torch.empty_like(used)
        for i in range(rounds):
            h,state,prev = self.step(name,w,x,h,valid,i,prev)
            z = self.base.head[name](state)
            stop = self.base.stop[name](state)
            if not (torch.isfinite(z).all() and torch.isfinite(stop).all()):
                raise ValueError("nonfinite predictions")
            pred = torch.stack([p.argmax(1) for p in z.split(self.base.classes[name],1)],1)
            done = ((stop>=0)|(i+1==rounds))&(used[ids]==0)
            rows,heads = done.nonzero(as_tuple=True)
            out[ids[rows],heads] = pred[rows,heads]
            used[ids[rows],heads] = i+1
            keep = (used[ids]==0).any(1)
            ids = ids[keep]
            if not len(ids):
                break
            x,h,valid,prev = x[keep],h[keep],valid[keep],prev[:,keep]
        return out,used

    def checkpoint(self,bank):
        if self.slots is not None and self.slots.mode in ("shift_read","shift_write"):
            raise ValueError("cannot save an address intervention")
        return dict(width=self.base.width,state=self.state_dict(),stats=self.base.stats,
                    retain=self.retain,bank=bank,address=self.slots.mode if self.slots is not None else None)


def restore(path):
    item = torch.load(path,weights_only=True,map_location="cpu")
    model = LatentOne(item["width"],item["retain"],address=item.get("address"))
    model.load_state_dict(item["state"])
    model.base.stats = item["stats"]
    return model.eval(),item["bank"]
