import pytest
import torch

from baseline.multitask import MultiTask, restore


def example(kind):
    torch.manual_seed(29)
    model = MultiTask(kind, {"pair": ((5, "tokens"), 3), "sound": ((8,), 4)})
    return model, (torch.randn(7, 11, 5), torch.randint(0, 100, (7, 24)))


@pytest.mark.parametrize("kind", ["exchange", "multiscale"])
def test_compact_matches_first_crossing(kind, tmp_path):
    model, x = example(kind)
    z, c = model("pair", x, 8)
    assert z.shape == (7, 8, 3) and c.shape == (7, 8)
    threshold = c[:, 0].median().item()
    hit = c >= threshold
    hit[:, -1] = True
    at = hit.long().argmax(1)
    assert at.min() == 0 and at.max() > 0
    before = model.predict("pair", x, threshold)
    assert torch.equal(before[0], z[torch.arange(7), at].argmax(1))
    assert torch.equal(before[1], at + 1)
    torch.testing.assert_close(model("pair", x, 2)[0], z[:, :2])
    path = tmp_path / "workspace.pt"
    torch.save(model.checkpoint(), path)
    after = restore(path).predict("pair", x, threshold)
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    z[:, -1].sum().backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.core.parameters()
    )
    assert all(p.grad is None for p in model.adapters["sound"].parameters())


def test_missing_channel_keeps_positions_and_rejects_bad_inputs():
    model, (photo, text) = example("exchange")
    both = model.encode("pair", (photo, text))
    torch.testing.assert_close(both[:, :8], model.encode("pair", (photo, None))[:, :8])
    torch.testing.assert_close(both[:, 8:], model.encode("pair", (None, text))[:, 8:])
    for obs in [
        (None, None),
        (photo,),
        (photo, text[:2]),
        (photo[:, :0], text),
        (photo, text.float()),
    ]:
        with pytest.raises(ValueError):
            model("pair", obs, 1)
    for count in (0, 9):
        with pytest.raises(ValueError):
            model.predict("pair", (photo, text), 0.0, count)
    with pytest.raises(ValueError):
        model.predict("pair", (photo, text), float("nan"))
    with pytest.raises(ValueError):
        MultiTask("other", {"a": ((4,), 2)})


def test_reloaded_calibration_uses_training_stats(tmp_path):
    model, (photo, text) = example("exchange")
    path = tmp_path / "calibrated.pt"
    with pytest.raises(ValueError, match="calibration"):
        model.predict_raw("pair", (photo, text))
    mean, scale = torch.arange(5).float(), torch.arange(1, 6).float()
    stats = {"pair": [(mean, scale), None], "sound": [(torch.zeros(8), torch.ones(8))]}
    thresholds = {"pair": -1.0, "sound": 2.5}
    torch.save(dict(**model.checkpoint(), stats=stats, thresholds=thresholds), path)
    loaded = restore(path)
    torch.save(loaded.checkpoint(), path)
    loaded = restore(path)
    for x in (photo, None):
        expected = model.predict(
            "pair", (None if x is None else (x - mean) / scale, text), -1.0
        )
        actual = loaded.predict_raw("pair", (x, text))
        assert all(torch.equal(a, b) for a, b in zip(expected, actual))
    stats["pair"][0] = (mean, torch.zeros_like(scale))
    torch.save(dict(**model.checkpoint(), stats=stats, thresholds=thresholds), path)
    with pytest.raises(ValueError, match="calibration"):
        restore(path)


def test_reject_nonfinite_decisions():
    model, (photo, text) = example("exchange")
    invalid = photo.clone()
    invalid[1, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        model.predict("pair", (invalid, text), 0.0)
    with torch.no_grad():
        model.verify[-1].bias.fill_(float("inf"))
    with pytest.raises(ValueError, match="nonfinite"):
        model.predict("pair", (photo, text), 0.0)


def test_spectrum_uses_local_context_with_fixed_core(tmp_path):
    torch.manual_seed(17)
    model = MultiTask("exchange", {"digit": (("spectrum",), 10)})
    model.requires_grad_(False)
    model.adapters["digit"].requires_grad_(True)
    audio = torch.randn(4, 32, 64, requires_grad=True)
    state = model.encode("digit", (audio,))
    assert state.shape == (4, 16, 96)
    (grad,) = torch.autograd.grad(state[:, 0, 0].sum(), audio)
    assert grad[:, 2:4].abs().sum() > 0
    z, _ = model("digit", (audio,))
    z.square().mean().backward()
    assert all(p.grad is None for p in model.core.parameters())
    assert all(p.grad is not None for p in model.adapters["digit"].parameters())
    path = tmp_path / "speech.pt"
    torch.save(model.checkpoint(), path)
    torch.testing.assert_close(restore(path)("digit", (audio,))[0], z)
    for bad in (audio[:, :-1], audio[:, :, :-1]):
        with pytest.raises(ValueError):
            model("digit", (bad,))


def test_supervise_every_round_and_isolate_verifier_gradients():
    model, x = example("multiscale")
    z, c = model("pair", x, 4)
    labels = torch.tensor([0, 1, 2, 0, 1, 2, 0])
    loss = model.objective(z, c, labels)
    dz, dc = torch.autograd.grad(loss, (z, c), retain_graph=True)
    assert (dz.abs().sum((0, 2)) > 0).all()
    assert torch.equal(dc < 0, z.argmax(2) == labels[:, None])
    check = torch.autograd.grad(
        c.sum(), tuple(model.core.parameters()), allow_unused=True
    )
    assert all(v is None for v in check)
    correct = torch.tensor([[[20.0, -20.0], [20.0, -20.0]]])
    high = torch.full((1, 2), 20.0)
    target = torch.tensor([0])
    assert model.objective(correct, high, target) < 1e-6
    assert torch.isclose(model.objective(correct, -high, target), torch.tensor(5.0))
