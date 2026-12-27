"""Conservative adjacent-slot exchange and gated global communication."""
import torch
from torch import nn
from torch.nn import functional as F


class Exchange(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.edge = nn.Linear(2*d,2*d)
        self.publish = nn.Linear(d,2*d)
        self.receive = nn.Linear(d,2*d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,4*d), nn.GELU(), nn.Linear(4*d,d))

    def exchange(self,z):
        pairs = torch.cat((z[:,:-1],z[:,1:]),-1)
        message,gate = self.edge(pairs).chunk(2,-1)
        flux = message * gate.sigmoid()
        # Every edge adds as much to one endpoint as it removes from the other.
        return F.pad(flux,(0,0,1,0)) - F.pad(flux,(0,0,0,1))

    def step(self,x,h,i):
        z = self.norm(h if i==0 else h+x)
        local = self.exchange(z)
        value,offer = self.publish(z).chunk(2,-1)
        summary = (value*offer.softmax(1)).sum(1,keepdim=True)
        request,scale = self.receive(z).chunk(2,-1)
        h = h+local+request.sigmoid()*summary
        return h+scale.sigmoid()*self.ff(h)
