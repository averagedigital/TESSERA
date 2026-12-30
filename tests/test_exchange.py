import torch

from baseline.exchange import Exchange


def test_local_conservation_and_global_path():
    torch.manual_seed(17)
    core = Exchange(16)
    x = torch.randn(4,16,16,requires_grad=True)
    flux = core.exchange(x)
    assert flux.abs().sum() > 0
    torch.testing.assert_close(flux.sum(1),torch.zeros_like(x[:,0]),atol=1e-6,rtol=0)
    h = core.step(x,x,0)
    grad, = torch.autograd.grad(h[:,0].sum(),x,retain_graph=True)
    assert grad[:,-1].abs().sum() > 0
    for i in range(1,8):
        h = core.step(x,h,i)
    h.square().mean().backward()
    assert all(p.grad.isfinite().all() and p.grad.abs().sum()>0 for p in core.parameters())


def test_padded_rounds_match_unpadded_sequences():
    torch.manual_seed(29)
    core = Exchange(8)
    x = torch.randn(4, 6, 8, requires_grad=True)
    lengths = [6, 3, 1, 0]
    valid = torch.arange(6)[None] < torch.tensor(lengths)[:, None]
    h = x
    for i in range(2):
        h = core.step(x, h, i, valid=valid)
    assert torch.count_nonzero(h[~valid]) == 0
    for row, n in enumerate(lengths[:-1]):
        initial = x[row:row+1, :n]
        first = core.step(initial, initial, 0)
        torch.testing.assert_close(h[row:row+1, :n], core.step(initial, first, 1))
    h.sum().backward()
    assert x.grad.isfinite().all() and torch.count_nonzero(x.grad[~valid]) == 0


def test_masked_edges_preserve_flux_without_crossing_gaps():
    torch.manual_seed(41)
    core = Exchange(8)
    x = torch.randn(1, 5, 8)
    valid = torch.tensor([[False, True, True, False, True]])
    flux = core.exchange(x, valid=valid)
    torch.testing.assert_close(flux[:, 1:3], core.exchange(x[:, 1:3]))
    assert torch.count_nonzero(flux[:, [0, 3, 4]]) == 0


def test_invalid_slot_mask_cannot_broadcast_across_examples():
    import pytest
    x = torch.randn(2, 4, 8)
    core = Exchange(8)
    for mask in (torch.ones(1, 4, dtype=torch.bool), torch.ones(2, 4)):
        with pytest.raises(ValueError):
            core.step(x, x, 0, valid=mask)


def test_missing_values_do_not_poison_valid_gradients():
    core = Exchange(8)
    x = torch.randn(1, 3, 8)
    x[:, 2] = torch.nan
    x.requires_grad_()
    core.step(x, x, 1, valid=torch.tensor([[True, True, False]])).sum().backward()
    assert x.grad.isfinite().all()
    assert all(p.grad.isfinite().all() for p in core.parameters())
