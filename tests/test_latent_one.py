from pathlib import Path

import pytest
import torch

from baseline.latent_one import LatentOne, restore
from transfer.latent_one import partition
from transfer.real import load


@pytest.mark.skipif(not Path("runs/domains/audio.pt").exists(),reason="requires ESC-50")
def test_retention_and_end_to_end_gradient(tmp_path):
    xs,y,split = load("audio")
    torch.manual_seed(17)
    m = LatentOne(64,True).eval()
    ids,rows,train = partition(y,split,(50,),17)
    assert (split[ids]==0).all() and (split[train]==0).all()
    assert not torch.isin(ids,train).any()
    assert all(len(r.unique())==24 for r in ids[rows])
    idx = train[:16]
    obs = [xs[0][idx]]
    w = m.induce("audio",[xs[0][ids]],y[ids],rows)
    w.retain_grad()
    z,stop,_ = m("audio",obs,w,4)
    torch.nn.functional.cross_entropy(z[:,-1],y[idx,0]).backward()
    for p in (w,m.solver.route[0].weight,m.base.core.router.weight,
              m.base.adapters["sound"][0].weight,m.write.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    m.retain = False
    other = m("audio",obs,w,4)[0]
    torch.testing.assert_close(z[:,0],other[:,0])
    assert not torch.allclose(z[:,1:],other[:,1:])
    m.retain = True
    path = tmp_path/"latent.pt"
    torch.save(m.checkpoint({"audio":w.detach()}),path)
    model,bank = restore(path)
    got,used = model.predict("audio",obs,bank,4)
    done = stop>=0
    done[:,-1] = True
    at = done.long().argmax(1)
    assert torch.equal(used,at+1)
    assert torch.equal(got,z.argmax(2).gather(1,at))


def test_partition_rejects_missing_classes_and_exhausted_queries():
    from baseline.one import One
    path = Path("runs/domains/audio.pt")
    if not path.exists():
        pytest.skip("requires ESC-50")
    _,y,split = load("audio")
    sizes = One.classes["audio"]
    with pytest.raises(ValueError,match="twelve"):
        partition(y[1:12],split[1:12],sizes,17)
    ids,_,_ = partition(y,split,sizes,17)
    with pytest.raises(ValueError,match="queries"):
        partition(y[ids],split[ids],sizes,17)


@pytest.mark.skipif(not Path("runs/domains/audio.pt").exists(),reason="requires ESC-50")
def test_addressed_memory_updates_one_slot_and_survives_reload(tmp_path):
    torch.manual_seed(17)
    m = LatentOne(64,True,address="learned").eval()
    xs,y,split = load("audio")
    ids,rows,train = partition(y,split,(50,),17)
    obs = [xs[0][train[:24]]]
    w = m.induce("audio",[xs[0][ids]],y[ids],rows)
    x,_,h,valid = m.base.initial("audio",obs,4)
    before = m.base.step(x,h,valid,0)[0]
    after = m.step("audio",w,x,h,valid,0,None)[0]
    assert ((after!=before).any(2).sum(1)==1).all()
    z,s,_ = m("audio",obs,w,4)
    torch.nn.functional.cross_entropy(z[:,-1],y[train[:24],0]).backward()
    for layer in (m.slots.read,m.slots.write,m.slots.replace):
        grad = layer.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0
    with torch.no_grad():
        for intervention in ("shift_read","shift_write"):
            m.slots.mode = intervention
            shifted = m("audio",obs,w,4)[0]
            torch.testing.assert_close(z[:,0],shifted[:,0])
            assert not torch.allclose(z[:,1:],shifted[:,1:])
        m.slots.mode = "uniform"
        other = m.step("audio",w,x,h,valid,0,None)[0]
        assert (other!=before).any(2).all()
        m.slots.mode = "learned"
        path = tmp_path/"address.pt"
        torch.save(m.checkpoint({"audio":w.detach()}),path)
        model,bank = restore(path)
        got,used = model.predict("audio",obs,bank,4)
        done = s>=0
        done[:,-1] = True
        at = done.long().argmax(1)
        assert torch.equal(used,at+1)
        assert torch.equal(got,z.argmax(2).gather(1,at))


@pytest.mark.skipif(not Path("runs/domains/audio.pt").exists(),reason="requires ESC-50")
def test_fixed_write_keeps_learned_read_and_one_destination(tmp_path):
    torch.manual_seed(17)
    m = LatentOne(64,True,address="fixed").eval()
    xs,_,_ = load("audio")
    x,_,h,valid = m.base.initial("audio",[xs[0][:16]],2)
    slots,state,_ = m.base.step(x,h,valid,0)
    weights = m.slots.address(slots,state,m.slots.write)
    assert (weights[:,0]==1).all() and (weights[:,1:]==0).all()
    read = m.slots.address(slots,state,m.slots.read)
    assert read.std(1).min()>0
    m.slots.mode = "shift_write"
    with pytest.raises(ValueError,match="intervention"):
        m.checkpoint({})
