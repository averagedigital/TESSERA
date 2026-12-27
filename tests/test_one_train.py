from pathlib import Path

import pytest
import torch

from baseline.one import One
from transfer.one_train import objective, schedule


def test_rehearsal_and_paired_budget():
    tasks = list(One.classes)
    for i,task in enumerate(tasks[1:],1):
        window = schedule(tasks[:i+1],32,True)
        assert window.count(task)==24
        assert set(window)==set(tasks[:i+1])
        assert schedule(tasks[:i+1],32,False)==[task]*32


@pytest.mark.skipif(not Path("runs/domains/grid.pt").exists(),reason="requires GRID")
def test_real_loss_updates_routing_memory_and_verifier():
    xs,y,_ = torch.load("runs/domains/grid.pt",weights_only=True,mmap=True)
    torch.manual_seed(17)
    m = One("operator",64)
    loss = objective(m,"grid",[a[:16] for a in xs],y[:16])
    assert torch.isfinite(loss)
    loss.backward()
    for p in (m.bank,m.stop["grid"].weight,m.core.router.weight,m.adapters["video"][0].weight):
        assert p.grad is not None and p.grad.abs().sum()>0


@pytest.mark.skipif(not Path("runs/domains/grid.pt").exists(),reason="requires GRID")
def test_exit_distribution_is_independent_for_each_word():
    from transfer.one_train import probabilities
    xs,_,_ = torch.load("runs/domains/grid.pt",weights_only=True,mmap=True)
    torch.manual_seed(17)
    m = One("operator",64).eval()
    stop = m("grid",[a[:4] for a in xs],8)[1][:,:-1].transpose(1,2)
    p = probabilities(stop)
    torch.testing.assert_close(p.sum(2),torch.ones_like(p[:,:,0]))
    for j in range(stop.size(1)):
        torch.testing.assert_close(p[:,j],probabilities(stop[:,j]))


def test_scale_comparison_is_parameter_matched():
    from transfer.one_train import WIDTHS
    with torch.device("meta"):
        for target,(shared,untied) in zip((1,10,50,100),WIDTHS,strict=True):
            for kind in ("operator","looped","untied"):
                m = One(kind,untied if kind=="untied" else shared)
                assert abs(sum(p.numel() for p in m.parameters())/1e6-target)<.08*target


@pytest.mark.skipif(not Path("runs/domains/audio.pt").exists(),reason="requires ESC-50")
def test_full_pass_covers_the_training_split_only():
    from transfer.one_train import epochs
    from transfer.real import load
    _,_,split = load("audio")
    train = torch.where(split==0)[0]
    batches = list(epochs(train,2,128,torch.Generator().manual_seed(17)))
    expected = train.repeat(2).sort().values
    assert torch.equal(torch.cat(batches).sort().values,expected)
    assert all(0<len(b)<=128 for b in batches)
    assert torch.equal(torch.cat(batches)[:len(train)].sort().values,train)


def test_recorded_study_excludes_generated_questions():
    from transfer.one_train import tasks_for
    assert tasks_for("recorded")==("image","numbers","text","audio","grid")
    assert set(tasks_for("full"))==set(One.classes)


def test_scan_study_selects_depth_on_recorded_validation():
    from transfer.one_train import selected_rounds,tasks_for
    assert tasks_for("scan")==tasks_for("recorded")
    assert selected_rounds({"image":{"curve":[.4,.6,.6,.2]}})=={"image":1}
    with pytest.raises(ValueError):
        selected_rounds({"numbers":{"curve":[.5,float("nan")]}})
