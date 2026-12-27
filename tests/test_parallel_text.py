import pytest
import torch

from baseline.parallel_text import ParallelText


def test_parallel_readout_cannot_feed_back():
    torch.manual_seed(24)
    model = ParallelText(40,16,18).eval()
    x = torch.randint(2,40,(6,16))
    x[:,12:] = 0
    previews = []

    def corrupt(words,length):
        previews.append(words.clone())
        words.fill_(float("nan"))
        length.zero_()

    clean = model.solve(x)
    poisoned = model.solve(x,preview=corrupt)
    assert len(previews)==4
    torch.testing.assert_close(poisoned,clean,atol=0,rtol=0)
    z,length = model.read(clean)
    torch.testing.assert_close(z,previews[-1])
    assert not torch.equal(z,previews[0])
    out = model.generate(x)
    assert out.shape==(6,18)
    assert torch.equal(out.ne(0).sum(1),length.argmax(1)+1)
    assert torch.equal(out[out!=0],(z[:,:,1:].argmax(2)+1)[out!=0])
    with pytest.raises(ValueError):
        model.solve(x,rounds=0)
    with pytest.raises(ValueError):
        model.solve(torch.zeros_like(x))
