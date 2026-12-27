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
