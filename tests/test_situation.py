import pytest
import torch

from loops.situation import Situation


def test_online_matches_causal_training_after_eviction():
    torch.manual_seed(17)
    model = Situation(8, concepts=5)
    x = torch.randn(3, 9, 4, 8)
    expected = model(x)
    state = None
    outputs = []
    for event in x.unbind(1):
        output, state = model.step(event, state)
        outputs.append(output)
        assert sum(t.numel() for t in state) == 2 * event.numel()
        torch.testing.assert_close(state[0], event)
    torch.testing.assert_close(torch.stack(outputs, 1), expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(model(x[:, :4]), expected[:, :4])
    assert not torch.allclose(model(x[:, -2:])[:, -1], expected[:, -1])
    expected[:, -1].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_independent_streams_and_reset():
    torch.manual_seed(29)
    model = Situation(8)
    x = torch.randn(2, 5, 3, 8)
    event = x[:, 0].clone()
    _, state = model.step(event)
    event.zero_()
    torch.testing.assert_close(state[0], x[:, 0])
    saved = tuple(s.clone() for s in state)
    out, _ = model.step(x[:, 1], state)
    torch.testing.assert_close(out[:1], model(x[:1, :2])[:, -1])
    torch.testing.assert_close(state, saved)
    torch.testing.assert_close(model.step(x[:, 1])[0], model(x[:, 1:2])[:, 0])
    with pytest.raises(ValueError):
        model.step(x[:1, 1], state)


def test_deferred_read_and_selective_refinement():
    torch.manual_seed(41)
    model = Situation(8)
    x = torch.randn(4, 7, 3, 8)
    state = None
    for event in x.unbind(1):
        state = model.update(event, state)
    full = model(x)[:, -1]
    result, depth = model.read(state, lambda initial, first: torch.tensor([True, False, True, False]))
    assert depth.tolist() == [1, 2, 1, 2]
    torch.testing.assert_close(result[depth == 2], full[depth == 2])
    first, _ = model.read(state, lambda initial, first: torch.ones(4, dtype=torch.bool))
    torch.testing.assert_close(result[depth == 1], first[depth == 1])
    torch.testing.assert_close(model.read(state)[0], full)
    with pytest.raises(ValueError):
        model.read(state, lambda initial, first: torch.ones(4, 1))
