from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(not Path("runs/domains/grid.pt").exists() or not torch.cuda.is_available(),
                    reason="requires the GRID feature cache and CUDA")
@torch.no_grad()
def test_grid_exits_match_independent_head_lookup():
    xs,y,split = torch.load("runs/domains/grid.pt",weights_only=True,mmap=True,map_location="cpu")
    ids = torch.where(split==1)[0][:129]
    inputs = [x[ids] for x in xs]
    target = y[ids]
    data = {"grid":(inputs,target,split[ids])}
    from transfer.one_eval import evaluate, interventions
    from baseline.one import One

    torch.manual_seed(17)
    m = One("operator",64).cuda().eval()
    z,s,stats,_ = m("grid",[x.cuda() for x in inputs],4)
    pred = torch.stack([head.argmax(2) for head in z.split(m.classes["grid"],2)],2).cpu()
    correct = pred==target[:,None]
    exit_at = torch.full_like(target,3)
    for t in (2,1,0):
        exit_at[s[:,t].cpu()>=0] = t
    chosen = correct.gather(1,exit_at[:,None]).squeeze(1)
    result = evaluate(m,data,1,256,4)["grid"]
    torch.testing.assert_close(torch.tensor(result["stats"]),stats.float().cpu(),atol=1e-5,rtol=1e-4)
    assert result["count"]==len(ids)==129
    assert result["curve"]==pytest.approx(correct.float().mean((0,2)).tolist())
    assert result["exact"]==pytest.approx(correct.all(2).float().mean(0).tolist())
    assert result["adaptive"]==pytest.approx(float(chosen.float().mean()))
    assert result["mean_rounds"]==pytest.approx(float((exit_at+1).float().mean()))
    assert result["forced"]==pytest.approx(float((exit_at==3).float().mean()))
    assert result["repaired"]==(~correct[:,:-1]&correct[:,1:]).sum((0,2)).tolist()
    assert result["broken"]==(correct[:,:-1]&~correct[:,1:]).sum((0,2)).tolist()
    assert evaluate(m,data,1,15,1)==evaluate(m,data,1,15,1)
    assert set(interventions(m,data,1,15,4)["grid"])=={
        "audio_only","video_only","swap_audio","swap_video"}
    with pytest.raises(ValueError):
        evaluate(m,data,2,15,4)


@pytest.mark.skipif(not Path("runs/domains/grid.pt").exists() or not torch.cuda.is_available(),
                    reason="requires the GRID feature cache and CUDA")
def test_nonfinite_predictions_rejected():
    from baseline.one import One
    from transfer.one_eval import evaluate
    xs,y,s = torch.load("runs/domains/grid.pt",weights_only=True,mmap=True)
    m = One("looped",64).cuda()
    with torch.no_grad():
        m.stop["grid"].bias.fill_(float("nan"))
    with pytest.raises(ValueError,match="nonfinite"):
        evaluate(m,{"grid":(xs,y,s)},1,2,2)


@pytest.mark.skipif(not Path("runs/domains/grid.pt").exists() or not torch.cuda.is_available(),
                    reason="requires the GRID feature cache and CUDA")
def test_basis_ablation_leaves_reference_intact():
    from baseline.one import One
    from transfer.one_eval import operator_effects
    xs,y,s = torch.load("runs/domains/grid.pt",weights_only=True,mmap=True)
    m = One("operator",64).cuda().eval()
    before = {k:v.clone() for k,v in m.state_dict().items()}
    report = operator_effects(m,{"grid":(xs,y,s)},1,32)
    assert set(report)=={"no_basis","uniform_bank","no_transition_links"}
    assert all(v["grid"]["count"]==32 for v in report.values())
    assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items())


@pytest.mark.skipif(not Path("runs/domains/grid.pt").exists(),reason="requires GRID")
def test_held_sentences_are_disjoint_from_train():
    from transfer.one_eval import unseen
    _,y,split = torch.load("runs/domains/grid.pt",weights_only=True,mmap=True)
    mask = unseen(y,split)
    assert (split[mask]==1).all() and mask.any()
    train = set(map(tuple,y[split==0].tolist()))
    assert not train.intersection(map(tuple,y[mask].tolist()))
    assert all(tuple(row) in train for row in y[(split==1)&~mask].tolist())


@pytest.mark.skipif(not Path("runs/domains/grid.pt").exists() or not torch.cuda.is_available(),
                    reason="requires the GRID feature cache and CUDA")
def test_profile_reports_measured_exits():
    from baseline.one import One
    from transfer.one_eval import profile
    xs,_,_ = torch.load("runs/domains/grid.pt",weights_only=True,mmap=True)
    m = One("operator",64).eval().cuda()
    features = [a[:32].cuda() for a in xs]
    result = profile(m,"grid",features)
    assert result["samples"]==32
    assert 1<=result["rounds"]<=8
    assert min(result["fixed_ms"],result["compact_ms"])>0
