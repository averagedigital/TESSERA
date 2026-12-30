import torch
import pytest

from loops.beta import Beta
from loops.beta_train import errors, objective, align
from test_beta import inputs


def test_equal_channel_weight_and_no_current_target():
    y = torch.zeros(1, 4, 768)
    y[:, 0] = 100
    y[:, 1:, :128] = 3
    assert errors(torch.zeros_like(y[:, :-1]), y[:, 1:]).tolist() == [[[9., 0., 0.]]*3]
    m = Beta(32)
    raw = inputs()
    pair = y.expand(2, -1, -1).clone()
    loss = objective(m, raw, pair)
    pair[:, 0] = -1
    torch.testing.assert_close(objective(m, raw, pair), loss)
    loss.backward()
    for module in (m.change, m.write, m.stop, m.memory, m.lookup, *m.decode):
        assert any(p.grad is not None and p.grad.abs().sum() for p in module.parameters())


def test_join_rejects_misordered_clip_ids():
    v, a, t = (x[0] for x in inputs())
    order = [1, 2, 3, 4]
    with pytest.raises(ValueError):
        align([("a", v, a, t, order[::-1])], [("a", None, None, None, order)])


def test_causal_observation_memory_is_online_and_does_not_read_future():
    from loops.beta import ObservationMemory
    torch.manual_seed(17)
    m = ObservationMemory()
    x = torch.randn(2, 6, 768)
    pred = torch.randn_like(x)
    full = m(pred, x)
    state = None
    ys = []
    for t in range(6):
        y, state = m.step(pred[:, t], x[:, t], state)
        ys.append(y)
    torch.testing.assert_close(full, torch.stack(ys, 1))
    x[:, 3:] *= -5
    torch.testing.assert_close(full[:, :3], m(pred, x)[:, :3])
    assert not torch.allclose(full, m(pred, x))


def test_reset_depth_ignores_padded_transitions():
    from loops.beta_train import evaluate

    fold = (*inputs(), torch.zeros(2, 4, 768), torch.tensor([4, 2]))
    result = evaluate(Beta(32), fold, reset=True, cutoff=0.)
    assert result["rounds"] == 1.
