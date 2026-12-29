import pytest
import torch


def test_repeated_windows_belong_to_same_document():
    from loops.evidence import layout
    r = dict(paragraphs=[dict(idx=i, title=str(i), paragraph_text="text", is_supporting=i!=1)
                         for i in range(3)], question_decomposition=[dict(paragraph_support_idx=i) for i in [2,0]])
    m = dict(texts=["0\ntext","0\ntext","1\ntext","2\ntext"], lengths=[2,3,4,5])
    assert layout(r,m) == ([0,0,1,2], [2,0])
    with pytest.raises(ValueError):
        layout(r,dict(m,texts=m["texts"][:-1]))


def test_mixed_bin_reconstruction_and_no_question_leakage():
    from loops.evidence import pool
    states = torch.tensor([[1.],[3.],[7.],[9.],[10.]])
    x = dict(states=states, bins=torch.tensor([0,0,1,1,2]),
             blocks=torch.tensor([[[2.],[8.]], [[10.],[0.]]]))
    a,b,pure = pool(x, [[1,3],[1]])
    torch.testing.assert_close(a[0,:2,0],torch.tensor([1.,19/3]))
    torch.testing.assert_close(b[0,:2,0],torch.tensor([2.,6.]))
    assert a[1,0,0] == b[1,0,0] == 10
    assert pure[0,:2].tolist()==[False,True] and pure[1,0]


def test_deletion_drops_whole_document_and_aligns_offsets():
    from loops.evidence import remove_document
    row = dict(name="i", gold=["x"], lengths=[1, 2, 1, 1], texts=["a", "b", "b", "c"],
               offsets=torch.arange(10).view(5, 2), spans=[(0,0),(2,2),(4,4)])
    remaining, meta, present = remove_document(torch.arange(5), row, [0,1,1,2], 1)
    assert remaining.tolist() == [0,4]
    assert meta["texts"] == ["a","c"] and meta["lengths"] == [1,1]
    assert meta["offsets"].tolist() == [[0,1],[8,9]] and present
    assert meta["spans"] == []
    assert row["lengths"] == [1,2,1,1]
