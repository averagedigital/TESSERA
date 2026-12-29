import torch
from transfer.kinetics import scenes, future, observe, SIZE, calibrate
from loops.tournament import Reader


def test_exchange_and_wrap():
    x = torch.tensor([[2,4,1,-1],[0,7,-1,2]])
    assert future(x,0).tolist()==[[2,4],[SIZE-2,11]]
    assert future(x,1).tolist()==[[3,5],[SIZE-1,12]]


def test_split_keeps_swapped_pairs_together_and_has_collisions():
    train,test = scenes()
    assert len(train)+len(test)==SIZE*(SIZE-1)*25
    assert not set(map(tuple,train.tolist())) & set(map(tuple,test[:,[1,0,3,2]].tolist()))
    for x in train,test:
        assert ((x[:,0]+x[:,2]-x[:,1]-x[:,3])%SIZE==0).any()
        for mode in ('numbers','video','text','sound'):
            obs = observe(x,mode,0)
            assert obs.shape[:2]==(len(x),8)
            assert not torch.equal(obs,observe(x,mode,1))


def test_alignment_leaves_predictor_frozen():
    torch.manual_seed(17)
    m = Reader('mlp',[3],[SIZE,SIZE])
    before = {k:v.clone() for k,v in m.state_dict().items()}
    x = scenes()[0][:64]
    a = calibrate(m,x,'numbers','video',True)
    assert a([observe(x,'video',0)]).shape==(64,2*SIZE)
    assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items())
    assert torch.equal(a.head.weight,m.head.weight)


def test_contact_sampling_and_frozen_solver():
    from transfer.kinetics import balanced, program
    from loops.real_operators import make_solver
    x = scenes()[0]
    b = balanced(x,17)
    assert contact_rate(b)==.5
    assert set(map(tuple,b.tolist())) <= set(map(tuple,x.tolist()))
    m = make_solver("shared").eval()
    pred = program(m,x[:24],observe(x[25:32],"numbers",0))
    assert pred.shape==(7,2)
    assert ((pred>=0)&(pred<SIZE)).all()


def contact_rate(x):
    from transfer.kinetics import contact
    return contact(x).float().mean()


def test_nonlinear_calibration_recovers_static_video_features():
    from torch.nn import functional as F
    torch.manual_seed(29)
    m = Reader("mlp",[SIZE+1],[SIZE,SIZE])
    x = scenes()[0]
    a = calibrate(m,x,"video","numbers",False,nonlinear=True)
    with torch.no_grad():
        test = scenes()[1]
        z = F.gelu(m.inputs[0](observe(test,"video",0)))
        pred = F.gelu(a.inputs[0](observe(test,"numbers",0)))
        assert (z-pred).square().mean()<.001


def test_long_linear_calibration_keeps_the_same_capacity():
    torch.manual_seed(17)
    m = Reader("mlp",[3],[SIZE,SIZE])
    x = scenes()[0]
    a = calibrate(m,x,"numbers","sound",False,long=True)
    assert isinstance(a.inputs[0],torch.nn.Linear)
    assert a.inputs[0].out_features==m.inputs[0].out_features
    assert torch.equal(a.head.weight,m.head.weight)
