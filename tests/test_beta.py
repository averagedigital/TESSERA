import pytest
import torch

from loops.beta import Beta


def inputs():
    torch.manual_seed(29)
    return (torch.randint(256, (2, 4, 8, 24, 24), dtype=torch.uint8),
            torch.randint(-32000, 32000, (2, 4, 16000), dtype=torch.int16),
            torch.randint(0, 4097, (2, 4, 48)))


@pytest.mark.parametrize("transformer", [False, True])
def test_future_never_affects_prefix_and_sensors_learn(transformer):
    x = inputs()
    m = Beta(32, transformer=transformer).eval()
    y = m(*x)
    assert y.shape == (2, 4, 768)
    torch.testing.assert_close(y[:, :2], m(*(z[:, :2] for z in x)), atol=2e-6, rtol=2e-5)
    y[:, -1].square().mean().backward()
    for module in (m.video, m.audio, m.text, m.core):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_online_state_and_selective_exit():
    x = inputs()
    m = Beta(32).eval()
    state = None
    ys = []
    for t in range(4):
        y, state, depth = m.step(*(z[:, t] for z in x), state)
        assert state.shape == (2, 4, 32)
        assert depth.tolist() == [2, 2]
        ys.append(y)
    torch.testing.assert_close(torch.stack(ys, 1), m(*x), atol=2e-6, rtol=2e-5)
    first, _, depth = m.step(*(z[:, -1] for z in x), None, cutoff=0.)
    assert depth.tolist() == [1, 1]
    assert not torch.allclose(first, y)
    with pytest.raises(ValueError):
        m.step(*(z[:, -1] for z in x), state, cutoff=-1)
    with pytest.raises(ValueError):
        m(*x, channels=(False, False, False))


def test_history_and_exchange_receive_future_gradient():
    m = Beta(32)
    x = inputs()
    z = m.encode(*x)
    z.retain_grad()
    m.sequence(z)[0][:, -1].square().mean().backward()
    assert z.grad[:, 0].abs().sum() > 0
    assert m.core.edge.weight.grad.abs().sum() > 0


def test_mixed_depth_and_reasoning_write_back():
    x = inputs()
    m = Beta(32).eval()
    z = m.encode(*x)
    cutoff = m.sequence(z)[3][:, 0].sigmoid().mean().item()
    pred, _, _, _, depths = m.sequence(z, cutoff=cutoff)
    assert set(depths[:, 0].tolist()) == {1, 2}
    state = None
    for i in range(4):
        y, state, depth = m.step(*(v[:, i] for v in x), state, cutoff=cutoff)
        torch.testing.assert_close(y, pred[:, i])
        assert torch.equal(depth, depths[:, i])
    _, one, _ = m.step(*(v[:, 0] for v in x), cutoff=0.)
    _, two, _ = m.step(*(v[:, 0] for v in x))
    assert not torch.allclose(m.step(*(v[:, 1] for v in x), one)[0],
                              m.step(*(v[:, 1] for v in x), two)[0])


def test_transformer_provides_supervision_at_both_depths():
    m = Beta(32, transformer=True)
    full, _, early, _, _ = m.sequence(m.encode(*inputs()))
    assert early.shape == full.shape and not torch.equal(early, full)


def test_long_prefix_has_no_untrained_position_parameters():
    model = Beta(32, transformer=True)
    x = inputs()
    short = model(*x)
    more = tuple(torch.cat([v]*4, 1) for v in x)
    torch.testing.assert_close(short, model(*more)[:, :4], atol=2e-6, rtol=2e-5)
    short.square().mean().backward()
    for p in model.parameters():
        if p.grad is not None and p.ndim == 3:
            assert p.grad.flatten(1).abs().sum(1).min() > 0


def test_transformer_evaluation_keeps_past_context():
    x = inputs()
    m = Beta(32, transformer=True).eval()
    with torch.no_grad():
        full = m(*x)
        isolated = m(*(v[:, -1:] for v in x))
    assert not torch.allclose(full[:, -1], isolated[:, 0])
    torch.testing.assert_close(full, m(*x), atol=2e-6, rtol=2e-5)


def test_measured_checkpoint_requires_causal_observations_and_matches_steps():
    m = Beta(32, observations=True).eval()
    x = inputs()
    observed = torch.randn(2, 4, 768)
    with pytest.raises(ValueError):
        m(*x)
    y = m(*x, observed=observed)
    state = None
    for i in range(4):
        online, state, _ = m.step(*(v[:, i] for v in x), state, observed=observed[:, i])
        torch.testing.assert_close(y[:, i], online)
    with pytest.raises(ValueError):
        m(*x, observed=observed[:, :2])
