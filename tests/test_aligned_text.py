import pytest
import torch

from baseline.aligned_text import AlignedText, align_mentions, collapse


def test_parallel_mentions_compete_for_one_position():
    logits = torch.zeros(3, 5, 7)
    logits[:, :, 4] = 3
    logits[:, 2, 2:4] = 10
    logits[:, 3, 3] = 8
    widths = torch.tensor([[1, 1], [0, 2], [0, 0]])
    before = logits.clone()
    assert align_mentions(logits, widths, 0).tolist() == [
        [4, 4, 2, 3, 4], [4, 4, 3, 4, 4], [4, 4, 4, 4, 4]
    ]
    assert torch.equal(logits, before)


def test_blank_separates_repetitions_and_mentions_expand_in_order():
    path = torch.tensor([[2, 2, 6, 0, 6, 3], [0, 0, 0, 0, 0, 0]])
    words = torch.zeros(2, 2, 12, dtype=torch.long)
    words[0, 0, :2] = torch.tensor([7, 9])
    words[0, 1, 0] = 8
    assert collapse(path, words).tolist() == [[7, 9, 6, 6, 8, 0], [0]*6]


def test_latent_alignment_training_and_no_feedback():
    torch.manual_seed(17)
    m = AlignedText(20, 12, 6)
    x = torch.zeros(2, 96, dtype=torch.long)
    x[:, :2] = torch.tensor([7, 9])
    x[0, 84] = 8
    y = torch.zeros(2, 12, dtype=torch.long)
    y[:, :4] = torch.tensor([7, 9, 6, 6])
    y[0, 4] = 8
    fields = torch.zeros(2, 8, dtype=torch.long)
    cost = m.loss(x, y, fields)
    cost.backward()
    assert cost.isfinite() and all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    previews = []
    def poison(ids):
        previews.append(ids.clone())
        ids.zero_()
    h = m.solve(x, preview=poison)
    assert len(previews) == 4
    assert torch.equal(m.generate(x), previews[-1])
    assert torch.equal(m.decode(h), previews[-1])
    assert not torch.isin(previews[-1], torch.tensor([2, 3])).any()
    with pytest.raises(ValueError):
        m.generate(torch.zeros_like(x))
    with pytest.raises(ValueError):
        m.generate(x, rounds=5)
    with pytest.raises(ValueError):
        m.loss(x, torch.zeros_like(y), fields)
    with pytest.raises(ValueError):
        m.loss(x, torch.full_like(y, 4), fields)


def test_empty_mentions_and_invalid_padding():
    m = AlignedText(12, 8, 3)
    x = torch.zeros(1, 96, dtype=torch.long)
    x[0, 12] = 4
    y = torch.zeros(1, 8, dtype=torch.long)
    y[0, 0] = 7
    fields = torch.zeros(1, 8, dtype=torch.long)
    assert m.loss(x, y, fields).isfinite()
    y[0, 2] = 6
    with pytest.raises(ValueError):
        m.loss(x, y, fields)
    x[0, 14] = 5
    with pytest.raises(ValueError):
        m.generate(x)
