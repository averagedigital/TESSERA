import os
from pathlib import Path

import pytest
import torch

from baseline.scan import build
from transfer.frozen import encode, freeze_for_text, order_pairs, order_accuracy


GRID = Path(os.environ.get("GRID_TRANSCRIPTS","runs/domains"))


def test_freeze_limits_gradients_to_text_path():
    model = build("scan",17)
    model.pos.grad = torch.ones_like(model.pos)
    params = freeze_for_text(model)
    expected = set(model.words.parameters()) | set(model.adapters["words"].parameters())
    assert set(params)==expected
    assert {p for p in model.parameters() if p.requires_grad}==expected
    assert not model.training and model.pos.grad is None


def test_invalid_or_empty_order_partitions():
    with pytest.raises(ValueError):
        order_pairs(torch.arange(10),torch.zeros(10,dtype=torch.long),2)
    with pytest.raises(ValueError):
        order_pairs(torch.arange(10),torch.arange(10)%3,0)


@pytest.mark.skipif(not Path("runs/domains/grid.pt").exists(),reason="requires GRID")
def test_grid_pair_integrity_and_frozen_encoding():
    from transfer.real import load
    xs,y,s = load("grid")
    digits = torch.tensor([8,5,4,9,1,7,6,3,2,0])[y[:,4]]
    train,test = order_pairs(digits,s,2)
    keys = []
    for (a,b),fold in zip((train,test),(0,2)):
        assert (s[a]==fold).all() and (s[b]==fold).all()
        assert (digits[a]!=digits[b]).all()
        keys.append(set(map(tuple,torch.stack([digits[a],digits[b]],1).sort(1).values.tolist())))
    assert keys[0].isdisjoint(keys[1]) and list(map(len,keys))==[27,18]
    assert order_accuracy(digits,digits,test)==1.
    assert order_accuracy(-digits,digits,test)==0.
    assert order_accuracy(torch.zeros_like(digits),digits,test)==.5
    model = build("scan",17)
    freeze_for_text(model)
    obs = [xs[0][:12],None]
    state = encode(model,"grid",obs,4)
    torch.testing.assert_close(state.norm(dim=1),torch.ones(12))
    assert not state.requires_grad
    assert not torch.allclose(state,encode(model,"grid",obs,1))


def test_reject_misaligned_text_targets():
    from transfer.frozen import adapt_text
    model = build("scan",17)
    with pytest.raises(ValueError):
        adapt_text(model,torch.empty(0,6,dtype=torch.long),torch.empty(0,112),17)


@pytest.mark.skipif(not torch.cuda.is_available() or not (GRID/"train.txt").exists(),
                    reason="requires CUDA and recorded GRID transcripts")
def test_only_text_changes_on_real_alignment():
    from transfer.frozen import adapt_text, transcripts
    from transfer.real import load
    xs,y,s = load("grid")
    tokens,digits = transcripts(GRID,Path("runs/domains/grid.ids"),s,y)
    assert set(digits.tolist())==set(range(10))
    idx = torch.where(s==0)[0][:64]
    model = build("scan",17).cuda()
    before = {k:v.clone() for k,v in model.state_dict().items()}
    targets = encode(model,"grid",[xs[0][idx].cuda(),None],4).detach()
    adapt_text(model,tokens[idx].cuda(),targets,17)
    changed = {k for k,v in model.state_dict().items() if not torch.equal(before[k],v)}
    assert "words.weight" in changed
    assert any(k.startswith("adapters.words.") for k in changed)
    assert all(k.startswith(("words.","adapters.words.")) for k in changed)


def test_order_probe_refuses_equal_digit_pairs():
    from transfer.frozen import fit_order
    ids = torch.arange(10)
    with pytest.raises(ValueError):
        fit_order(torch.eye(10),ids,(ids,ids))


def test_reject_broadcast_order_scores():
    digits = torch.arange(10)
    ids = torch.arange(9)
    with pytest.raises(ValueError):
        order_accuracy(digits[:,None],digits,(ids,ids+1))
    with pytest.raises(ValueError):
        order_accuracy(digits,digits,(ids,ids[:1]+9))


def test_grid_word_ids_are_not_numeric_order():
    from transfer.frozen import transcripts
    root = GRID
    if not (root/"train.txt").exists() or not Path("runs/domains/grid.pt").exists():
        pytest.skip("requires GRID cache and original transcripts")
    _,labels,split = torch.load("runs/domains/grid.pt",weights_only=True,mmap=True)
    _,digits = transcripts(root,Path("runs/domains/grid.ids"),split,labels)
    # GRID indices are in alphabetical order, starting with EIGHT.
    assert torch.equal(digits,torch.tensor([8,5,4,9,1,7,6,3,2,0])[labels[:,4]])


def test_reject_incomplete_order_coverage():
    digits = torch.arange(8).repeat(100)
    split = torch.arange(len(digits))//400*2
    with pytest.raises(ValueError,match="coverage"):
        order_pairs(digits,split,2)
