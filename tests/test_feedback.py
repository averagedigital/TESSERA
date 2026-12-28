import torch
from loops.feedback import Feedback


def test_feedback_changes_only_future_and_is_causal():
    torch.manual_seed(29)
    model = Feedback(8)
    x = torch.randn(3, 5, 4, 8)
    current = model(x, "current")
    torch.testing.assert_close(current, model.core(x))
    full = model(x, "full")
    torch.testing.assert_close(current[:, 0], full[:, 0])
    assert not torch.allclose(current[:, 1], full[:, 1])
    for bias, expected in [(-5., current), (5., full)]:
        with torch.no_grad():
            model.gate.weight.zero_()
            model.gate.bias.fill_(bias)
        torch.testing.assert_close(model(x, "selective"), expected)
        torch.testing.assert_close(model(x[:, :3], "selective"), expected[:, :3])


def test_selective_stream_matches_training_and_learns():
    torch.manual_seed(17)
    model = Feedback(8)
    x = torch.randn(4, 6, 3, 8)
    result = model(x, "selective")
    result[:, -1].square().sum().backward()
    assert model.gate.weight.grad.abs().sum() > 0
    state = None
    for i, event in enumerate(x.unbind(1)):
        out, state, written = model.step(event, state, "selective")
        assert written.shape == (4, 3) and written.dtype == torch.bool
        assert all(not part.requires_grad for part in state)
        torch.testing.assert_close(out, result[:, i])
