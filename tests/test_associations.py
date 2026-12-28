import torch
from loops.associations import Binding


def test_binding():
    torch.manual_seed(29)
    model = Binding(8)
    x = torch.randn(3, 7, 4, 8)
    evidence = torch.randn(3, 7, 4, 2, 5)
    scores = model(x, evidence)
    state = None
    for i in range(7):
        output, state = model.step(x[:, i], evidence[:, i], state)
        assert state.shape == (3, 4, 5)
        torch.testing.assert_close(scores[:, i], output, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(model(x, evidence.flip(-1)), scores.flip(-1))
    torch.testing.assert_close(model(x[:, :3], evidence[:, :3]), scores[:, :3])
    scores[:, -1].sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_overwrite():
    model = Binding(2)
    with torch.no_grad():
        model.route.weight.zero_()
        model.route.bias.copy_(torch.tensor([-50., -50., 50., 1.]))
    x = torch.zeros(1, 1, 2)
    ev = torch.eye(2)[None, None]
    _, first = model.step(x, ev)
    _, second = model.step(x, ev.flip(-1), first)
    torch.testing.assert_close(first, ev[..., 1, :])
    torch.testing.assert_close(second, ev[..., 0, :])


def test_half_precision():
    model = Binding(2).half()
    with torch.no_grad():
        model.route.weight.zero_()
        model.route.bias.copy_(torch.tensor([-9., 1., 1., 8.]))
    x = torch.zeros(1, 2, 1, 2).half()
    evidence = torch.ones(1, 2, 1, 2, 1).half()
    evidence[:, 1] = 0
    _, state = model.step(x[:, 0], evidence[:, 0])
    output, _ = model.step(x[:, 1], evidence[:, 1], state)
    torch.testing.assert_close(model(x, evidence)[:, 1], output)
