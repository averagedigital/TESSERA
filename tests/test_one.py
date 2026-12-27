from pathlib import Path

import pytest
import torch

from baseline.one import One, restore


def test_independent_and_shared_weights():
    assert sum(p.numel() for p in One("untied",64).parameters()) > sum(
        p.numel() for p in One("looped",64).parameters())
    with pytest.raises(ValueError):
        One("invalid",64)


@pytest.mark.skipif(not Path("runs/domains/grid.pt").exists(),reason="requires GRID")
def test_real_grid_rounds_and_checkpoint(tmp_path):
    xs,y,_ = torch.load("runs/domains/grid.pt",weights_only=True,mmap=True)
    xs = [a[:4] for a in xs]
    for kind in ("operator","dynamic","gated","looped","untied"):
        m = One(kind,64).eval()
        z,s,stats,_ = m("grid",xs,3)
        assert z.shape==(4,3,51) and s.shape==(4,3,6)
        assert torch.isfinite(z).all() and torch.isfinite(s).all()
        torch.testing.assert_close(m("grid",xs,1)[0],z[:,:1])
        assert not torch.equal(z,m("grid",[None,xs[1]],3)[0])
        assert not torch.equal(z,m("grid",[xs[0],None],3)[0])
        with pytest.raises(ValueError):
            m("grid",[None,None],1)
        path = tmp_path/"one.pt"
        torch.save(m.checkpoint(),path)
        torch.testing.assert_close(restore(path)("grid",xs,3)[0],z)
        with pytest.raises(ValueError):
            m("grid",xs,0)


@pytest.mark.skipif(not Path("runs/domains/grid.pt").exists(),reason="requires GRID")
def test_compact_inference_matches_first_exit_for_every_word():
    xs,_,_ = torch.load("runs/domains/grid.pt",weights_only=True,mmap=True)
    xs = [a[:11] for a in xs]
    torch.manual_seed(29)
    for kind in ("operator","dynamic","gated","looped","untied"):
        m = One(kind,64)
        with pytest.raises(ValueError):
            m.predict("grid",xs,4)
        m.eval()
        z,s,_,_ = m("grid",xs,4)
        end = s>=0
        end[:,-1] = True
        times = end.long().argmax(1)
        pred,used = m.predict("grid",xs,4)
        logits = z.split(m.classes["grid"],2)
        expected = torch.stack([head[torch.arange(len(head)),idx].argmax(1)
                                for head,idx in zip(logits,times.T,strict=True)],1)
        assert torch.equal(expected,pred)
        assert torch.equal(times+1,used)


@pytest.mark.skipif(not Path("runs/domains/grid.pt").exists(),reason="requires GRID")
def test_anchor_control_changes_only_initial_observations():
    xs,_,_ = torch.load("runs/domains/grid.pt",weights_only=True,mmap=True)
    xs = [a[:3] for a in xs]
    m = One("operator",64).eval()
    control = One("unanchored",64).eval()
    control.load_state_dict(m.state_dict())
    a,b = m.initial("grid",xs,8),control.initial("grid",xs,8)
    torch.testing.assert_close(a[0],b[0])
    torch.testing.assert_close(a[2]-b[2],a[0])
    assert not torch.equal(m("grid",xs,2)[0],control("grid",xs,2)[0])


@pytest.mark.skipif(not Path("runs/domains/audio.pt").exists(),reason="requires ESC-50")
def test_checkpoint_keeps_training_statistics(tmp_path):
    from transfer.real import load
    stats = {}
    xs,_,_ = load("audio",stats=stats)
    raw,_,_ = torch.load("runs/domains/audio.pt",weights_only=True,mmap=True)
    m = One("operator",64).eval()
    path = tmp_path/"one.pt"
    torch.save(m.checkpoint(stats),path)
    loaded = restore(path)
    torch.testing.assert_close(loaded.normalize("audio",[raw[0][:5]])[0],xs[0][:5])
    with pytest.raises(ValueError):
        loaded.normalize("grid",raw)
