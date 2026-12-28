import pytest
import torch

from baseline.pair_solver import PairSolver


def test_output_depends_on_both_observations_without_batch_interaction():
    torch.manual_seed(17)
    m = PairSolver()
    a, b = torch.randn(2, 5, 96, requires_grad=True).unbind()
    trace = m(a, b)
    assert trace.shape == (5, 4, 2)
    torch.testing.assert_close(m(a, b, rounds=1), trace[:, :1])
    assert not torch.allclose(trace, m(b, a))
    for grad in torch.autograd.grad(trace[0, -1].sum(), (a, b)):
        assert grad[0].abs().sum() > 0 and not grad[1:].count_nonzero()
    with pytest.raises(ValueError):
        m(a, b[:1])
    with pytest.raises(ValueError):
        m(a, b, rounds=0)


def test_training_uses_only_outcome_labels_at_each_round():
    z = torch.tensor([[[4., 7.], [3., 7.]], [[-3., 2.], [-2., 2.]]], requires_grad=True)
    order = torch.tensor([1, 0])
    total = torch.tensor([7, 2])
    loss = PairSolver.objective(z, order, total)
    assert loss < PairSolver.objective(z, order.flip(0), total)
    assert loss < PairSolver.objective(z, order, total.flip(0))
    loss.backward()
    assert (z.grad[:, :, 0].abs() > 0).all()
    with pytest.raises(ValueError):
        PairSolver.objective(z, order[:1], total)


def test_stopping_matches_first_stable_pair_or_budget():
    torch.manual_seed(21)
    m = PairSolver().double()
    a, b = torch.randn(2, 128, 96, dtype=torch.double)
    dense = m(a, b)
    pred, rounds = m.predict(a, b)
    for row, steps, result in zip(dense, rounds, pred, strict=True):
        expected = 4
        for i in (1, 2):
            x, y = row[i-1:i+1]
            if ((x[0] > 0) == (y[0] > 0) and x[1].round() == y[1].round()
                    and abs(x[0].sigmoid() - y[0].sigmoid()) <= .1 and abs(x[1] - y[1]) <= .25):
                expected = i + 1
                break
        assert steps == expected
        torch.testing.assert_close(result, row[expected - 1])
    assert rounds.min() < rounds.max()


def test_objective_preserves_solver_precision():
    trace = torch.randn(4, 3, 2, dtype=torch.float64, requires_grad=True)
    loss = PairSolver.objective(trace, torch.ones(4), torch.arange(4))
    loss.backward()
    assert loss.dtype == trace.dtype and trace.grad.isfinite().all()
