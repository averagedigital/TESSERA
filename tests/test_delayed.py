import pytest
import torch

from transfer.delayed import episodes, prepare, stream


def fixture():
    g = torch.Generator().manual_seed(7)
    x = torch.randn(12, 6, 12, 256, generator=g)
    a = torch.randn(12, 6, 12, 96, generator=g)
    return x, a, torch.arange(3).repeat_interleave(4), list('aaaabbbbcccc')


def test_split_and_future_isolation():
    v, a, split, speakers = fixture()
    before = prepare(v, a, split, speakers)
    v[:, -1] *= 3
    a[:, -1] *= 2
    after = prepare(v, a, split, speakers)
    for x, y in zip(before[:2], after[:2], strict=True):
        torch.testing.assert_close(x, y)
    torch.testing.assert_close(after[2], before[2] * torch.tensor([3., 2.]))
    speakers[-1] = 'a'
    with pytest.raises(ValueError):
        prepare(v, a, split, speakers)


@pytest.mark.parametrize('task', ['order', 'forecast'])
def test_quartet_balance_and_delay(task):
    v, a, s, speakers = fixture()
    video, audio, future = prepare(v, a, s, speakers)
    video, audio = video.flatten(2)[:, :, :256], audio.flatten(2)[:, :, :256]
    ids = torch.tensor([[0, 1, 2, 3]])
    x, y = episodes(video, audio, future, ids, task)
    z = stream(x, 4)
    assert z.shape == (4, 10, 2, 256)
    assert not z[:, 2:4].any() and not z[:, 6:].any()
    assert not z[:, :2, 1].any() and not z[:, 4:6, 0].any()
    for channel in (0, 1):
        for label in (0, 1):
            values = z[y == label, :, channel]
            assert len(values) == 2
            assert all(any(torch.equal(row, other) for other in z[y != label, :, channel]) for row in values)
    if task == 'forecast':
        expected = (future[0, 0] > future[1, 0]) == (future[2, 1] > future[3, 1])
        assert y[0] == expected
        assert torch.equal(z[0, :2, 0], video[:2, 0])
        assert torch.equal(z[0, 4:6, 1], audio[2:4, 1])


def test_reset_isolates_exchange():
    from copy import deepcopy
    from transfer.delayed import reset, Situation
    core = Situation(8)
    initial = deepcopy(core)
    with torch.no_grad():
        for p in core.parameters():
            p.add_(1)
    restored = reset(core, initial, 'exchange')
    for k, v in restored.state_dict().items():
        torch.testing.assert_close(v, initial.state_dict()[k] + (not k.startswith('core.')))
    assert not torch.equal(core.core.edge.weight, restored.core.edge.weight)
    assert torch.equal(reset(core, initial, 'all').dictionary, initial.dictionary)


def test_tied_forecast_drops_whole_quartet():
    x = torch.randn(8, 5, 4)
    future = torch.arange(8).float()[:, None].repeat(1, 2)
    future[1, 0] = future[0, 0]
    ids = torch.arange(8).view(2, 4)
    z, y = episodes(x, x, future, ids, 'forecast')
    assert len(z) == 4 and y.sum() == 2
    assert torch.equal(z[0, :, 0], x[4:6, 0])


def test_no_exchange_separates_channels():
    from transfer.delayed import Situation, last, reset
    m = Situation(8)
    x = torch.randn(2, 2, 2, 8)
    x[1, :, 0] = x[0, :, 0]
    h = last(reset(m, m, 'bypass'), x)
    torch.testing.assert_close(h[0, :8], h[1, :8])


def test_reject_insufficient_quartets():
    from transfer.delayed import quartets
    with pytest.raises(ValueError, match='960'):
        quartets(torch.zeros(8), ['a'] * 8, 0, torch.Generator())
