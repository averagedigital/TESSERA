import pytest
import torch

from loops.routes import sample, Router, KINDS, macs


@pytest.mark.parametrize("spatial",[False,True])
def test_depth_and_answer_follow_visible_references(spatial):
    refs,values,q,y,d = sample(90,17,spatial=spatial)
    initial = q
    rows = torch.arange(len(q))
    assert set(d.tolist())==({1,4,6} if spatial else {1,4,12})
    assert set(y.tolist())=={0,1,2}
    for t in range(13):
        assert torch.equal(values[rows,q].sum(1)>0,d<=t)
        q = refs[rows,q]
    assert torch.equal(values[rows,q].argmax(1),y)
    for a,b in zip((refs,values,initial,y,d),sample(90,17,spatial=spatial)):
        assert torch.equal(a,b)


@pytest.mark.parametrize("kind",KINDS)
def test_trace_does_not_read_depth_or_answers(kind):
    torch.manual_seed(17)
    m = Router(kind)
    data = sample(9,113)
    z,stop,active,links = m(*data[:3],3)
    assert z.shape==(9,3,3) and stop.shape==(9,3)
    assert (active>=0).all() and (active<=1).all()
    z.square().mean().backward()
    assert m.match.grad.abs().sum()>0
    assert max(map(macs,KINDS))<1.1*min(map(macs,KINDS))


def test_hidden_addresses_and_temporal_queries():
    from loops.routes import temporal, disguise
    refs,values,q,y,d = temporal(90,17)
    assert (refs<=torch.arange(refs.size(1))).all()
    rows = torch.arange(len(q))
    for _ in range(refs.size(1)):
        q = refs[rows,q]
    assert torch.equal(values[rows,q].argmax(1),y)
    hidden,blank = disguise(refs,values)
    assert blank[:,:,2].count_nonzero()==0
    assert not torch.equal(refs,hidden)
    assert hidden.unique().numel()==refs.unique().numel()
    m = Router("mlp",hidden=True)
    z = m(hidden,blank,q,2)[0]
    torch.testing.assert_close(z,m(hidden.roll(1,0),blank,q,2)[0])


def test_no_missing_labels_in_register_task():
    from loops.routes import measure, temporal
    stats = measure(Router("mlp"),temporal(27,117),12,12)
    assert stats["missing"] is None


def test_gated_control_has_equal_matmul_cost():
    assert macs("gated")==macs("operator")
    torch.manual_seed(29)
    m = Router("gated")
    z = m(*sample(9,113)[:3],4)[0]
    assert z.shape==(9,4,3) and torch.isfinite(z).all()
