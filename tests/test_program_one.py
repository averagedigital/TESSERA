from pathlib import Path

import pytest
import torch

from baseline.program_one import ProgramOne, restore
from baseline.one import One


@pytest.mark.skipif(not Path("runs/domains/audio.pt").exists(),reason="requires ESC-50")
@pytest.mark.parametrize("kind",["discovery","shared"])
@torch.no_grad()
def test_program_from_disjoint_real_pairs_survives_reload(kind,tmp_path):
    from transfer.real import load
    xs,y,split = load("audio")
    torch.manual_seed(17)
    m = ProgramOne(One("operator",64),kind).eval()
    ids = torch.stack([torch.where((y[:,0]==i)&(split==0))[0][:2] for i in range(50)])
    x = m.encode("audio",[xs[0][ids.flatten()]])
    cls = torch.arange(50)
    rows = torch.arange(100).view(50,2)
    rows = torch.cat((rows,rows.roll(1,0)),1)
    pairs = x[rows]
    targets = y[ids.flatten()][rows].squeeze(2)==cls[:,None]
    w = m.induce("audio",pairs,targets,cls)
    obs = [xs[0][split==2][:16]]
    q = m.encode("audio",obs,1)[:,0]
    trace = m.execute("audio",w,q,11)
    assert trace.shape==(11,16,50)
    assert torch.isfinite(trace).all() and not torch.equal(trace[0],trace[-1])
    torch.testing.assert_close(trace[:3],m.execute("audio",w,q,3))
    other = m.induce("audio",pairs[:,:3],targets[:,:3],cls)
    assert not torch.allclose(trace,m.execute("audio",other,q,11))
    with pytest.raises(ValueError):
        m.induce("audio",pairs[:,:1],targets[:,:1],cls)
    m.policy["audio"] = dict(rounds=3,weight=.05)
    path = tmp_path/"program.pt"
    torch.save(m.checkpoint({"audio":w}),path)
    model,bank = restore(path)
    got = model.predict("audio",obs,bank,11)
    assert torch.equal(got,trace[-1].argmax(1)[:,None])
    assert torch.equal(model.answer("audio",obs,bank),m.joint("audio",obs,bank,3,.05))


@pytest.mark.skipif(not Path("runs/domains/audio.pt").exists(),reason="requires ESC-50")
def test_real_episodes():
    from transfer.one_program import episode
    from transfer.real import load
    _,y,split = load("audio")
    labels = y[split==0]==torch.arange(50)
    for k in (8,16,24):
        support,query = episode(labels.T,k)
        assert torch.equal(labels.T.gather(1,support).sum(1),torch.full((50,),k//2))
        assert all(len(row.unique())==k+32 for row in torch.cat((support,query),1))
    with pytest.raises(ValueError):
        episode(labels.T,100)


def test_terminal_loss_ignores_intermediate_outputs():
    from transfer.one_program import terminal_loss
    pred = torch.arange(6.).reshape(3,1,1,2).requires_grad_()
    w = torch.ones(1,4,2)
    target = torch.tensor([[[4.,4.]]])
    assert terminal_loss("discovery",pred,target,w).item()==pytest.approx(.5004)
    loss = terminal_loss("shared",pred,target,w)
    assert loss.item()==.5
    loss.backward()
    assert pred.grad.flatten().tolist()==[0.,0.,0.,0.,0.,1.]


@pytest.mark.skipif(not Path("runs/domains/audio.pt").exists(),reason="requires ESC-50")
@torch.no_grad()
def test_joint_prediction_uses_first_workspace_and_stopped_base():
    from transfer.real import load
    from transfer.one_program import stopped
    xs,y,split = load("audio")
    m = ProgramOne(One("operator",64),"discovery").eval()
    ids = torch.stack([torch.where((y[:,0]==i)&(split==0))[0][:2] for i in range(50)])
    x = m.encode("audio",[xs[0][ids.flatten()]])
    cls = torch.arange(50)
    rows = torch.arange(100).view(50,2)
    rows = torch.cat((rows,rows.roll(1,0)),1)
    w = m.induce("audio",x[rows],y[ids.flatten()][rows].squeeze(2)==cls[:,None],cls)
    idx = torch.where(split==2)[0][:16]
    obs = [xs[0][idx]]
    states = m.encode("audio",obs,8)
    source = m.source("audio",states[:,0])
    assert source.shape==(16,50,12) and source[:,:,1:-1].std()>0
    batch = m.scores("audio",states),m.base.stop["audio"](states),y[idx]
    base,_ = stopped(batch,(50,),0)
    program = m.execute("audio",w,states[:,0],3)[-1]
    expected = (base+.1*program).argmax(1)[:,None]
    actual = m.joint("audio",obs,{"audio":w},3,.1)
    assert torch.equal(actual,expected)


@pytest.mark.skipif(not Path("runs/domains/audio.pt").exists(),reason="requires ESC-50")
@torch.no_grad()
def test_validation_exit_thresholds_match_compact_inference():
    from transfer.real import load
    from transfer.one_program import stopped,calibrate
    xs,y,split = load("audio")
    m = One("operator",64).eval()
    def batch(part):
        ids = torch.where(split==part)[0][:64]
        z,stop,_,_ = m("audio",[xs[0][ids]],8)
        return z.softmax(2),stop,y[ids]
    threshold = calibrate(batch(1),(50,))
    scores,metrics = stopped(batch(2),(50,),threshold)
    m.stop["audio"].bias.sub_(threshold)
    result,used = m.predict("audio",[xs[0][split==2][:64]])
    assert torch.equal(result[:,0],scores.argmax(1))
    assert used.float().mean()==metrics["rounds"]


def test_reject_checkpoint_with_generated_questions(tmp_path):
    from transfer.one_program import run
    m = One("operator",64)
    path = tmp_path/"six.pt"
    torch.save(m.checkpoint(dict.fromkeys(m.classes)),path)
    with pytest.raises(ValueError,match="recorded"):
        run(tmp_path/"out",path,128,path)


@pytest.mark.skipif(not Path("runs/domains/audio.pt").exists(),reason="requires ESC-50")
@torch.no_grad()
def test_looped_control_uses_same_calibration():
    from transfer.one_program import calibrate_control
    from transfer.real import load
    xs,y,split = load("audio")
    m = One("looped",64).eval()
    result = calibrate_control(m,"audio",xs,y,split,64)
    from transfer.one_eval import _sample
    ids = _sample(split,2,64)
    pred,used = m.predict("audio",[xs[0][ids]])
    assert result["calibrated"]["accuracy"]==(pred==y[ids]).float().mean().item()
    assert result["calibrated"]["rounds"]==used.float().mean().item()
