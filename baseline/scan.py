"""Bidirectional recurrent scan and Transformer controls with shared feature adapters."""
import torch
from torch import nn
from torch.nn import functional as F

from baseline.one import One


SPECS = {
    "scan":"operator+scan_skip+feature_moments",
    "looped":"looped+feature_moments",
    "untied":"untied+feature_moments",
}


class Columns(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.project = nn.Linear(3*54,8*width)
        self.mix = nn.Sequential(nn.GELU(),nn.Linear(width,width))

    def forward(self,x):
        flat = x.flatten(1)
        features = torch.cat((flat,flat.abs(),flat.tanh()),1)
        return self.mix(self.project(features).reshape(len(x),8,-1))


class Spectrum(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(3*64,width),nn.GELU(),nn.Linear(width,width))

    def forward(self,x):
        frames = x.unflatten(1,(8,4))
        std,mean = torch.std_mean(frames,dim=2,correction=0)
        return self.project(torch.cat((mean,std,frames[:,:,3]-frames[:,:,0]),2))


class Scan(One):
    def __init__(self,base):
        nn.Module.__init__(self)
        self.kind,self.width,self.stats = "scan",base.width,base.stats
        for key in ("words","adapters","input_norm","pos","fuse","vote","head","stop","norm"):
            setattr(self,key,getattr(base,key))
        d = self.width
        self.mix = nn.Linear(d,3*d)
        self.out = nn.Linear(d,d)
        self.ff_norm = nn.LayerNorm(d)
        self.expand = nn.Linear(d,8*d)
        self.reduce = nn.Linear(4*d,d)
        self.shortcut = nn.Linear(d,8)

    def interaction(self,z):
        n,t,d = z.shape
        a,b,v = self.mix(z).view(n,t,3,4,d//4).permute(2,0,3,1,4).unbind()
        # Distance accumulates learned decay along the path between two slots.
        pos = F.softplus(a.mean(-1)).cumsum(-1)
        distance = (pos[:,:,:,None]-pos[:,:,None,:]).abs()
        local = (-distance).softmax(-1)@v
        source,receiver = self.shortcut(z).transpose(1,2).chunk(2,1)
        global_value = (source.softmax(-1).unsqueeze(-1)*v).sum(2,keepdim=True)
        context = torch.lerp(local,global_value,receiver.sigmoid().unsqueeze(-1))
        return self.out((b.sigmoid()*context).transpose(1,2).reshape(n,t,d))

    def step(self,x,h,valid,i):
        state = self.norm(h if i==0 else h+x)
        h = h+self.interaction(state)
        value,gate = self.expand(self.ff_norm(h)).chunk(2,-1)
        h = h+self.reduce(value*F.silu(gate))
        z = self.norm(h)
        trust = self.vote(z).squeeze(2).masked_fill(~valid,-torch.inf).softmax(1)
        stats = h.new_ones(3)
        stats[2] = h.size(1)
        return h,(z*trust[:,:,None]).sum(1),stats


def build(kind,seed):
    if kind not in SPECS:
        raise ValueError("unsupported scan comparison")
    torch.manual_seed(seed)
    # Construct the original base first to preserve the initialization sequence.
    model = Scan(One("operator",112)) if kind=="scan" else One(kind,112)
    torch.manual_seed(seed+500)
    model.adapters["numbers"] = Columns(model.width)
    model.adapters["sound"] = Spectrum(model.width)
    return model


def restore(path):
    """Return an evaluation model and zero-based validation-selected round indices."""
    item = torch.load(path,weights_only=True,map_location="cpu")
    kind = next((k for k,spec in SPECS.items() if spec==item["spec"]),None)
    if kind is None:
        raise ValueError("unsupported checkpoint specification")
    at = item["at"]
    if set(at)!={"image","numbers","audio","text","grid"} or any(
            type(i) is not int or not 0<=i<8 for i in at.values()):
        raise ValueError("invalid round indices")
    model = build(kind,item["seed"])
    model.load_state_dict(item["state"])
    model.stats = item["stats"]
    return model.eval(),at


def checkpoint(model,seed,at):
    """Package a scan study model with its validation round selection."""
    return dict(spec=SPECS[model.kind],seed=seed,at=at,state=model.state_dict(),stats=model.stats)


@torch.inference_mode()
def predict_fixed(model,at,name,xs):
    """Read each head at the selected depth, independent of the exit controller."""
    if model.training or not 0<=at[name]<8:
        raise ValueError("expected evaluation mode and a valid round index")
    logits = model(name,xs,at[name]+1)[0][:,-1]
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite predictions")
    return torch.stack([head.argmax(1) for head in logits.split(model.classes[name],1)],1)
