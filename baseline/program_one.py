"""Class programs fitted on real training trajectories, reused without labels."""
import torch
from torch import nn
from torch.nn import functional as F

from baseline.one import One
from loops.discovery import Discovery
from loops.library import Library


class ProgramOne(nn.Module):
    def __init__(self,base,kind):
        super().__init__()
        if base.kind!="operator" or kind not in ("discovery","shared"):
            raise ValueError("expected operator and discovery or shared")
        self.base = base.eval().requires_grad_(False)
        self.kind = kind
        self.policy = {}
        self.solver = Discovery() if kind=="discovery" else Library("shared")

    @torch.no_grad()
    def encode(self,name,xs,rounds=11):
        x,_,h,valid = self.base.initial(name,xs,rounds)
        states = []
        for i in range(rounds):
            h,state,_ = self.base.step(x,h,valid,i)
            states.append(state)
        return torch.stack(states,1)

    def scores(self,name,states):
        logits = self.base.head[name](states)
        return torch.cat([z.softmax(-1) for z in logits.split(self.base.classes[name],-1)],-1)

    def source(self,name,first):
        # Decompose each class logit into contributions from ten channel groups.
        weight = self.base.head[name].weight
        parts = torch.stack([first[:,i::10]@weight[:,i::10].T for i in range(10)],2)
        return F.pad(torch.cat((self.scores(name,first).unsqueeze(2),parts.tanh()),2),(0,1))

    def induce(self,name,pairs,targets,cls):
        scores = self.scores(name,pairs)
        rows = torch.arange(len(cls),device=cls.device)
        source = self.source(name,pairs[:,:,0].flatten(0,1)).unflatten(0,pairs.shape[:2])
        return self.fit_scores(source[rows,:,cls],scores[rows,:,:,cls],targets)

    def fit_scores(self,source,scores,targets,*,dense=False):
        if targets.dtype!=torch.bool or targets.shape!=scores.shape[:2]:
            raise ValueError("expected boolean class membership per demonstration")
        if not (targets.any(1)&(~targets).any(1)).all():
            raise ValueError("each program needs both positive and negative examples")
        x = F.pad(source[:,:,:scores.size(2)],(0,1))
        y = torch.cat((scores,targets.unsqueeze(2)),2)
        return self.solver.induce(x,y,dense=dense,prune=not dense)

    def execute(self,name,w,q,rounds):
        x = self.source(name,q).transpose(0,1)
        return self.solver.execute(w,x,rounds)[...,-1].transpose(1,2)

    @torch.inference_mode()
    def predict(self,name,xs,bank,rounds=11):
        q = self.encode(name,xs,1)[:,0]
        scores = self.execute(name,bank[name].to(q.device),q,rounds)[-1]
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite program output")
        return torch.stack([head.argmax(1) for head in scores.split(self.base.classes[name],1)],1)

    @torch.inference_mode()
    def joint(self,name,xs,bank,rounds,weight):
        def refine(first):
            return weight*self.execute(name,bank[name].to(first.device),first,rounds)[-1]
        return self.base.predict(name,xs,refine=refine)[0]

    def answer(self,name,xs,bank):
        return self.joint(name,xs,bank,**self.policy[name])

    def checkpoint(self,bank):
        return dict(width=self.base.width,state=self.state_dict(),stats=self.base.stats,
                    kind=self.kind,bank=bank,policy=self.policy)


def restore(path):
    item = torch.load(path,weights_only=True,map_location="cpu")
    model = ProgramOne(One("operator",item["width"]),item["kind"])
    model.load_state_dict(item["state"])
    model.policy = item["policy"]
    model.base.stats = item["stats"]
    return model.eval(),item["bank"]
