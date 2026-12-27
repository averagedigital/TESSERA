import pytest
import torch

from transfer.grid_transfer import budgets


def test_nested_transcript_budgets_are_train_only():
    split = torch.arange(4096)%3
    subsets = budgets(split,17)
    assert [len(i) for i in subsets]==[64,256,1024]
    for ids,repeat in zip(subsets,budgets(split,17),strict=True):
        assert torch.equal(ids,repeat)
        assert ids.unique().numel()==len(ids)
        assert not split[ids].any()
        assert torch.equal(ids,subsets[-1][:len(ids)])
    assert not torch.equal(subsets[-1],budgets(split,29)[-1])
    with pytest.raises(ValueError):
        budgets(split[:1024],17)


def test_full_alignment_rejects_unpaired_inputs():
    from baseline.scan import build
    from transfer.grid_transfer import align
    model = build("scan",17)
    with pytest.raises(ValueError,match="paired"):
        align(model,[],torch.arange(64),17)
