from pathlib import Path

import pytest
import torch

from transfer.real import load, speakers


@pytest.mark.parametrize("name,widths,classes",[
    ("text",[0],[4]),("numbers",[6],[7]),("image",[192],[10]),("audio",[64],[50]),
    ("grid",[768,64],[4,4,4,25,10,4]),("gqa",[768,0],[2]),
])
def test_real_splits(name,widths,classes):
    root = Path("runs/domains")
    if not (root/("gqa" if name=="gqa" else f"{name}.pt")).exists():
        pytest.skip("requires Hugging Face feature cache")
    xs,y,split = load(name,root)
    assert split.unique().tolist()==[0,1,2]
    assert y.dtype==split.dtype==torch.long
    assert y[split==0].amax(0).add(1).tolist()==classes
    assert all(len(x)==len(y)==len(split) for x in xs)
    for x,width in zip(xs,widths,strict=True):
        if width:
            assert x.ndim==3 and x.size(2)==width
            assert torch.isfinite(x).all()
            assert x[split==0].mean((0,1)).abs().max()<.001
        else:
            assert x.ndim==2 and x.dtype==torch.long
            assert 0<=x.min() and x.max()<32768
    if name in ("grid","audio"):
        groups = speakers(root) if name=="grid" else torch.load(root/"audio.pt",weights_only=True)[2][:,1]
        assert all(split[groups==g].unique().numel()==1 for g in groups.unique())
    if name=="gqa":
        ids = torch.unique(xs[0],dim=0,return_inverse=True)[1]
        assert len(torch.unique(ids*3+split))==len(torch.unique(ids))


def test_unknown_domain():
    with pytest.raises(ValueError):
        load("unknown")
