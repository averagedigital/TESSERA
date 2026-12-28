"""Experimental fixed-budget parallel readout from a continuous workspace."""
import torch
from torch import nn

from baseline.exchange import Exchange


class ParallelText(nn.Module):
    """Use zero for padding. All nonzero vocabulary IDs are output symbols."""

    def __init__(self,vocab,source_length,max_length):
        super().__init__()
        if vocab < 2 or min(source_length,max_length)<1:
            raise ValueError("invalid vocabulary or sequence length")
        d = 96
        self.words = nn.Embedding(vocab,d,padding_idx=0)
        self.position = nn.Parameter(torch.randn(source_length,d)*.3)
        self.query = nn.Parameter(torch.randn(max_length,d)*.3)
        self.out = nn.Linear(d,vocab)
        self.norm = nn.LayerNorm(d)
        self.slots = nn.Parameter(torch.randn(16,d)*.3)
        self.keys = nn.Linear(d,d)
        self.first = nn.LayerNorm(d)
        self.final = nn.LayerNorm(d)
        self.length = nn.Linear(d,max_length)
        self.plan = nn.Linear(d,d)
        self.project = nn.Linear(d,d)
        self.mix = nn.Sequential(nn.Conv1d(d,2*d,5,padding=2),nn.GELU(),nn.Conv1d(2*d,d,3,padding=1))
        self.output_norm = nn.LayerNorm(d)
        self.core = Exchange(d)

    def encode(self,x):
        return self.norm(self.words(x)+self.position)

    def solve(self,x,preview=None,rounds=4):
        if not 1<=rounds<=4:
            raise ValueError("expected one to four rounds")
        if x.ndim!=2 or x.size(1)!=len(self.position) or not x.size(0) or (x==0).all(1).any():
            raise ValueError("expected a batch of nonempty padded inputs")
        e = self.encode(x)
        scores = (self.slots@self.keys(e).transpose(1,2))/e.size(-1)**.5
        weights = scores.masked_fill(x[:,None]==0,-torch.inf).softmax(-1)
        initial = h = self.first(weights@e+self.slots)
        for i in range(rounds):
            h = self.core.step(initial,h,i)
            if preview is not None:
                preview(*self.read(h,x))
        return h

    def read(self,h,x=None):
        h = self.final(h)
        summary = h.mean(1)
        q = self.query+self.plan(summary)[:,None]
        weights = (q@self.project(h).transpose(1,2)/h.size(-1)**.5).softmax(-1)
        z = q+weights@h
        z = self.output_norm(z+self.mix(z.transpose(1,2)).transpose(1,2))
        return self.out(z),self.length(summary)

    def forward(self,x,rounds=4):
        return self.read(self.solve(x,rounds=rounds),x)

    @torch.no_grad()
    def generate(self,x,rounds=4):
        z,length = self(x,rounds)
        ids = z[:,:,1:].argmax(2)+1
        return ids.masked_fill(torch.arange(z.size(1),device=z.device)>length.argmax(1)[:,None],0)
