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


def test_observation_checkpoint_and_shared_recall(tmp_path):
    from loops.recurrent import ObservationReader
    data = checkpoint(tmp_path)
    path = tmp_path / "model.pt"
    torch.save(data, path)
    original = Joint.load(path)
    events = torch.randn(3, 6, 2, 8)
    with pytest.raises(ValueError, match="observation"):
        original.recall(events)

    reader = ObservationReader(16)
    reader.mean.normal_()
    reader.scale.uniform_(0.5, 2)
    data.update(format="tessera-joint-recurrent-2", observations=reader.state_dict())
    torch.save(data, path)
    model, world, av, _, _ = Joint.load_extended(path)
    assert model.core is world.core is av.core
    assert sum(isinstance(m, RecurrentSituation) for m in model.modules()) == 1
    slots = world.core(reader.input(events))[:, -1]
    expected = reader.decoder(((slots - reader.mean) * reader.scale).flatten(1))
    torch.testing.assert_close(model.recall(events), expected)
    torch.testing.assert_close(Joint.load(path).recall(events), expected)
    points = torch.rand(3, 32, 2) * 2 - 1
    image = model.observations.pen_image(points)
    assert image.shape == (3, 1, 24, 24) and 0 <= image.min() < image.max() <= 1
    torch.testing.assert_close(model.calculate_images(image, image), original.calculate_images(image, image))
    for sensor in ("touch", "image"):
        z = model.observations.encode(image, sensor)
        torch.testing.assert_close(z.norm(dim=-1), torch.ones(3))
        torch.testing.assert_close(z, reader.encode(image, sensor))
    for bad in (events[:, :0], events[..., :7], events.double(), events * float("nan")):
        with pytest.raises(ValueError):
            model.recall(bad)
    with pytest.raises(ValueError):
        model.observations.encode(image, "other")
    with pytest.raises(ValueError):
        model.observations.encode(image + 2, "touch")
    with pytest.raises(ValueError):
        model.observations.pen_image(points[:, :0])
    del data["observations"]["input.weight"]
    torch.save(data, path)
    with pytest.raises(RuntimeError, match="input.weight"):
        Joint.load(path)


@pytest.mark.parametrize("defect", ["wrong_version", "missing", "nonfinite"])
def test_observation_checkpoint_rejects_bad_payload(tmp_path, defect):
    from loops.recurrent import ObservationReader
    data = checkpoint(tmp_path)
    if defect != "wrong_version":
        data["format"] = "tessera-joint-recurrent-2"
    if defect != "missing":
        data["observations"] = ObservationReader(16).state_dict()
    if defect == "nonfinite":
        data["observations"]["scale"][0, 0] = float("nan")
    path = tmp_path / "invalid.pt"
    torch.save(data, path)
    with pytest.raises(ValueError, match="observation"):
        Joint.load(path)


def test_baseline_rejects_unpinned_checkpoint(tmp_path):
    path = tmp_path / "other.pt"
    torch.save(checkpoint(tmp_path), path)
    with pytest.raises(ValueError, match="SHA-256"):
        Joint.load_baseline(path)


def test_feedback_stream_and_forecast():
    from loops.recurrent import Forecast

    torch.manual_seed(17)
    core = RecurrentSituation(16).eval()
    x = torch.randn(4, 7, 2, 16)
    original = core(x)
    core.feedback = nn.Linear(16, 16, bias=False)
    y, depth = core.sequence(x)
    torch.testing.assert_close(y[:, 0], original[:, 0])
    assert not torch.allclose(y[:, 1:], original[:, 1:])
    state = None
    for i, event in enumerate(x.unbind(1)):
        state = core.update(event, state)
        before, steps = core.read(state)
        core.read(state, lambda h, z: torch.ones(len(h), dtype=torch.bool))
        torch.testing.assert_close(core.read(state)[0], y[:, i], atol=2e-5, rtol=2e-5)
        assert torch.equal(steps, depth[:, i])
        assert torch.equal(before, core.read(state)[0])

    forecast = Forecast(core)
    maps = torch.randn(4, 8, 2, 256)
    assert forecast(maps).shape == (4, 4, 4)
    torch.testing.assert_close(forecast(maps[:, :5]), forecast(maps)[:, :1])
    assert forecast.relation(x[:, 0]).shape == (4,)
    with pytest.raises(ValueError):
        forecast.relation(x[:, 0] * torch.nan)
    with pytest.raises(ValueError):
        forecast(maps[:, :4])
