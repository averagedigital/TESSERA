import pytest
import torch

from baseline.phrase import PhraseText


def fields():
    x = torch.zeros(3, 8, 12, dtype=torch.long)
    x[:, 0, :2] = torch.tensor([[5, 6], [8, 9], [7, 7]])
    x[:, 7, :2] = torch.tensor([5, 6])
    return x.flatten(1)


def test_one_plan_per_phrase_and_read_only_previews():
    torch.manual_seed(29)
    model = PhraseText(32, 12)
    x = fields()
    h = model.solve(x)
    previews = []

    def poison(z, length):
        previews.append(z.clone())
        z.zero_()
        length.zero_()

    torch.testing.assert_close(model.solve(x, poison), h, rtol=0, atol=0)
    z, length = model(x)
    torch.testing.assert_close(previews[-1], z)
    torch.testing.assert_close(z.exp().sum(-1), torch.ones_like(length))
    result = model.generate(x)
    assert torch.equal((result != 0).sum(1), length.argmax(1) + 1)
    assert not torch.isin(result, torch.tensor([2, 3])).any()
    assert not torch.equal(z, model(x.roll(1, 0))[0])
    y = torch.zeros((3, 12), dtype=torch.long)
    y[:, :2] = x[:, :2]
    y[:, 2:6] = torch.tensor([10, 11, 5, 6])
    model.loss(x, y, rounds=2).backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    assert model.route.weight.grad.abs().sum() > 0
    for bad in (torch.zeros_like(y), y[:, :3], y.roll(1, 1), y.fill_(3)):
        with pytest.raises(ValueError):
            model.loss(x, bad)


def test_short_output_budget_still_supports_all_plans():
    model = PhraseText(12, 2)
    assert model.loss(fields(), fields()[:, :2]).isfinite()
