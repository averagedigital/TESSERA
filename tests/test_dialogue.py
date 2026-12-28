import torch
from baseline.dialogue import Dialogue


def test_parallel_and_streamed_slots():
    torch.manual_seed(17)
    m = Dialogue(32, [2, 4, 3], d=8)
    x = torch.randint(0, 32, (2, 5, 2, 9))
    logits = m(x)
    assert logits.shape == (2, 5, 3, 4)
    assert (logits[:, :, 0, 2:] < -1e6).all()
    state = None
    for i, event in enumerate(x.unbind(1)):
        out, state = m.step(event, state)
        torch.testing.assert_close(out, logits[:, i], atol=1e-5, rtol=1e-5)
        assert all(t.shape == (2, 3, 8) for t in state)
    torch.testing.assert_close(m(x[:, :3]), logits[:, :3])
    logits[:, -1, :, 0].sum().backward()
    assert m.word.weight.grad.abs().sum() > 0
