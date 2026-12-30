import pytest
import torch

from loops.beta_raw import sample, tokens


@pytest.mark.parametrize("size", [8000, 16000, 32000])
def test_sample_real_time_chunks_without_speed_change(size):
    frames = torch.arange(16, dtype=torch.uint8)[:, None, None].expand(-1, 24, 24)
    wave = torch.arange(size, dtype=torch.int16)
    v, a = sample(frames, wave)
    assert v[:, 0, 0].tolist() == list(range(1, 16, 2))
    assert a.shape == (16000,) and a.dtype == torch.int16
    for i, block in enumerate(a.view(8, 2000)):
        start = i * (size // 8) + max(0, (size // 8 - 2000) // 2)
        n = min(size // 8, 2000)
        assert torch.equal(block[:n], wave[start:start + n])
        assert not block[n:].any()
    with pytest.raises(ValueError):
        sample(frames[:0], wave)
    with pytest.raises(ValueError):
        sample(frames, wave[:0])


def test_tokens_are_case_insensitive_and_bounded():
    row = tokens("This is it.")
    assert row.dtype == torch.long and row.shape == (48,)
    assert torch.equal(row, tokens("THIS is it"))
    assert not row[3:].any()
    assert (row[:3] > 0).all() and (row <= 4096).all()
    assert torch.equal(tokens("this " * 49), row[0].expand(48))


def test_grouped_keeps_source_order_and_rejects_split_leakage():
    from loops.beta_raw import grouped
    def row(mode, key, i):
        return mode, key, i, (torch.tensor([i]),) * 3

    rows = [row("train", "z", 2), row("valid", "v", 1), row("train", "a", 1),
            row("test", "t", 1), row("train", "z", 1)]
    train, valid, test = grouped(rows)
    assert [r[0] for r in train] == ["z", "a"]
    assert train[0][-1] == [1, 2]
    assert train[0][1].flatten().tolist() == [1, 2]
    assert valid[0][0] == "v" and test[0][0] == "t"
    for extra in [row("test", "z", 3), row("train", "z", 2), row("train", "z", 4)]:
        with pytest.raises(ValueError):
            grouped(rows + [extra])
