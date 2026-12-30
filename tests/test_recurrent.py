import pytest
import torch
from torch import nn

from loops.joint import Joint
from loops.recurrent import RecurrentSituation, Sensors, World


def checkpoint(tmp_path):
    torch.manual_seed(23)
    joint = Joint(vocab={"north": 2}, fields=("a", "b"), values=[{"": 0, "x": 1}] * 2,
                  vocabulary=tuple(map(str, range(512))), idf={}, unknown=1., d=16,
                  adaptive=True, continuous=True)
    path = tmp_path / "continuous.pt"
    joint.save(path)
    base = torch.load(path, weights_only=True)
    core = RecurrentSituation(16)
    fusion = {k: v for k, v in core.state_dict().items() if k not in joint.core.state_dict()}
    world = {k: v for k, v in World(core).state_dict().items() if not k.startswith("core.")}
    center = torch.randn(6, 2, 16)
    return dict(format="tessera-joint-recurrent-1", joint=base, fusion=fusion, world=world,
                pred=Sensors(joint, center).pred.state_dict(), center=center,
                order=nn.Linear(32, 1).state_dict(), stats={"x": 1.})


def test_recurrent_turns_and_shared_weights(tmp_path):
    data = checkpoint(tmp_path)
    path = tmp_path / "model.pt"
    data["joint"]["state"]["future.1.bias"].fill_(9.)
    torch.save(data, path)
    j, world, av, order, stats = Joint.load_extended(path)
    assert j.core is world.core is av.core and stats == {"x": 1.}
    assert order.in_features == 32
    torch.testing.assert_close(av.center, data["center"])
    assert j._reader.future[1].bias.eq(9.).all()
    x = torch.randint(0, 3, (3, 5, 2, 7))
    expected = Joint.load(path).dialogue(x)
    torch.testing.assert_close(j.dialogue(x), expected)
    state, outputs = None, []
    for event in x.unbind(1):
        output, depth, state = j.turn(event, state)
        assert ((depth == 1) | (depth == 2)).all()
        outputs.append(output)
    torch.testing.assert_close(torch.stack(outputs, 1), expected, atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="extended"):
        j.save(path)
    with pytest.raises(ValueError, match="format"):
        Joint.load_extended(tmp_path / "continuous.pt")


def test_recurrent_sequence_matches_step_and_uses_route(tmp_path):
    data = checkpoint(tmp_path)
    path = tmp_path / "model.pt"
    torch.save(data, path)
    j, world, av, _, _ = Joint.load_extended(path)
    x = torch.randn(4, 6, 2, 16)
    assert world(torch.randn(4, 6, 2, 256), torch.arange(4)).shape == x.shape
    for early, batch in zip((True, False), av.rounds(x), strict=True):
        def fixed(h, _):
            return h.new_full((len(h),), early, dtype=torch.bool)

        def last(h, y):
            done = j.core.halt(y.mean(1)).squeeze(-1) >= 0
            done.view(x.shape[:2])[:, -1] = early
            return done

        torch.testing.assert_close(batch, j.core.sequence(x, fixed)[0])
        state = None
        for event in x.unbind(1):
            state = j.core.update(event, state)
        # A custom read changes only the current output, preserving adaptive history.
        y, depth = j.core.read(state, fixed)
        assert depth.eq(1 if early else 2).all()
        torch.testing.assert_close(y, j.core.sequence(x, last)[0][:, -1], atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="shape"):
        j.core.update(x[:1, 0], state)
    data["fusion"]["route.weight"].zero_()
    torch.save(data, path)
    assert not torch.allclose(j.core(x), Joint.load(path).core(x))
    del data["fusion"]["route.weight"]
    torch.save(data, path)
    with pytest.raises(ValueError, match="fusion"):
        Joint.load(path)


@pytest.mark.parametrize(("slots", "domains"), [(1, [0, 1]), (2, [-1]), (2, [4]), (1, [0]), (2, [0, 1])])
def test_world_rejects_broadcast_and_invalid_domains(slots, domains):
    world = World(RecurrentSituation(16)).eval()
    with pytest.raises(ValueError):
        world(torch.randn(1, 3, slots, 256), torch.tensor(domains))


def test_world_validates_inputs_before_encoding():
    world = World(RecurrentSituation(16)).eval()
    x = torch.randn(2, 3, 2, 256)
    kind = torch.tensor([0, 3])
    hidden = torch.zeros(2, 3, 2, dtype=torch.bool)
    torch.testing.assert_close(world(x, kind.int(), hidden), world(x, kind))
    hidden[:, 1, 0] = True
    torch.testing.assert_close(world(x, kind, hidden), world(x.masked_fill(hidden[..., None], 1.), kind, hidden))
    for bad in (x[:, :0], x[..., :255], x[:, 0], x.double(), x.to("meta")):
        with pytest.raises(ValueError, match="input"):
            world(bad, kind)
    for bad in (kind[:, None], kind[:1], kind.float(), kind.bool(), kind.to("meta")):
        with pytest.raises(ValueError, match="kind"):
            world(x, bad)
    for bad in (hidden[:1], hidden[:, :, :1], hidden[:, 0], hidden.float(), hidden.to("meta")):
        with pytest.raises(ValueError, match="hidden"):
            world(x, kind, bad)
