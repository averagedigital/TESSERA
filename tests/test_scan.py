from pathlib import Path

import pytest
import torch

from baseline.scan import SPECS,build,restore


def test_paired_initialization():
    scan = build("scan",17)
    assert scan.width==112
    for kind in ("looped","untied"):
        control = build(kind,17)
        torch.testing.assert_close(control.adapters.state_dict(),scan.adapters.state_dict(),rtol=0,atol=0)
    torch.testing.assert_close(build("scan",17).state_dict(),scan.state_dict(),rtol=0,atol=0)
    assert not torch.equal(build("scan",29).adapters["numbers"].project.weight,
                           scan.adapters["numbers"].project.weight)
    with pytest.raises(ValueError):
        build("unknown",17)


def test_reject_unsupported_spec_and_invalid_round(tmp_path):
    path = tmp_path/"scan.pt"
    torch.save(dict(spec="unknown"),path)
    with pytest.raises(ValueError,match="spec"):
        restore(path)
    for index in (-1,8):
        at = dict.fromkeys(("image","numbers","audio","text","grid"),index)
        torch.save(dict(spec=SPECS["scan"],at=at,seed=17),path)
        with pytest.raises(ValueError,match="round"):
            restore(path)


@pytest.mark.parametrize("kind",["scan","looped","untied"])
def test_checkpoint_retains_paired_weights(kind,tmp_path):
    model = build(kind,17)
    at = dict(image=0,numbers=7,text=2,audio=1,grid=3)
    path = tmp_path/"model.pt"
    torch.save(dict(spec=SPECS[kind],seed=17,at=at,state=model.state_dict(),stats={}),path)
    loaded,selected = restore(path)
    assert not loaded.training and selected==at
    torch.testing.assert_close(loaded.state_dict(),model.state_dict(),rtol=0,atol=0)


@pytest.mark.skipif(not Path("runs/domains/grid.pt").exists(),reason="requires GRID")
@torch.no_grad()
def test_scan_compact_matches_grid_heads():
    xs,_,_ = torch.load("runs/domains/grid.pt",weights_only=True,mmap=True)
    obs = [x[:16] for x in xs]
    model = build("scan",17).eval()
    z,s,_,_ = model("grid",obs,8)
    torch.testing.assert_close(model("grid",obs,2)[0],z[:,:2])
    assert not torch.allclose(z[:,0],z[:,-1])
    done = s>=0
    done[:,-1] = True
    at = done.long().argmax(1)
    pred,used = model.predict("grid",obs,8)
    full = torch.stack([head.argmax(2) for head in z.split(model.classes["grid"],2)],2)
    assert torch.equal(used,at+1)
    assert torch.equal(pred,full.gather(1,at[:,None])[:,0])


@pytest.mark.skipif(not Path("runs/domains/audio.pt").exists(),reason="requires ESC-50")
@torch.no_grad()
@pytest.mark.parametrize("kind",["scan","looped","untied"])
def test_selected_round_is_not_an_early_exit(kind):
    from baseline.scan import predict_fixed
    from transfer.real import load
    xs,_,split = load("audio")
    obs = [xs[0][split==1][:16]]
    model = build(kind,17).eval()
    z = model("audio",obs,8)[0]
    for index in (0,3,7):
        got = predict_fixed(model,{"audio":index},"audio",obs)
        assert torch.equal(got,z[:,index].argmax(1,keepdim=True))


def test_pack_scan_checkpoint(tmp_path):
    from baseline.scan import checkpoint
    model = build("scan",17)
    at = dict(image=0,numbers=7,text=2,audio=1,grid=3)
    path = tmp_path/"scan.pt"
    torch.save(checkpoint(model,17,at),path)
    loaded,selected = restore(path)
    assert selected==at
    torch.testing.assert_close(loaded.state_dict(),model.state_dict(),rtol=0,atol=0)
