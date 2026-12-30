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

    @staticmethod
    def _check_mask(z, valid):
        if valid is not None and (valid.shape != z.shape[:2] or valid.dtype != torch.bool
                                  or valid.device != z.device):
            raise ValueError("expected a boolean slot mask on the input device")

    def exchange(self,z, *, valid=None):
        self._check_mask(z, valid)
        if valid is not None:
            z = z.masked_fill(~valid[..., None], 0)
        pairs = torch.cat((z[:,:-1],z[:,1:]),-1)
        message,gate = self.edge(pairs).chunk(2,-1)
        flux = message * gate.sigmoid()
        if valid is not None:
            connected = valid[:, :-1] & valid[:, 1:]
            flux = flux.masked_fill(~connected[..., None], 0)
        # Every edge adds as much to one endpoint as it removes from the other.
        return F.pad(flux,(0,0,1,0)) - F.pad(flux,(0,0,0,1))

    def step(self,x,h,i, *, valid=None):
        """Exclude invalid slots from communication and zero their outputs."""
        if valid is not None:
            self._check_mask(h, valid)
            h = h.masked_fill(~valid[..., None], 0)
            if i:
                x = x.masked_fill(~valid[..., None], 0)
        z = self.norm(h if i==0 else h+x)
        local = self.exchange(z, valid=valid)
        value,offer = self.publish(z).chunk(2,-1)
        if valid is not None:
            # Empty rows must stay finite even when every offer is masked.
            offer = offer.masked_fill(~valid[..., None], torch.finfo(offer.dtype).min)
            value = value.masked_fill(~valid[..., None], 0)
        summary = (value*offer.softmax(1)).sum(1,keepdim=True)
        request,scale = self.receive(z).chunk(2,-1)
        h = h+local+request.sigmoid()*summary
        result = h+scale.sigmoid()*self.ff(h)
        if valid is not None:
            result = result.masked_fill(~valid[..., None], 0)
        return result
