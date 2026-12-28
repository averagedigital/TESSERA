import torch
from loops.context import ContextPointer, group_tokens


def test_contexts_share_ids_without_a_candidate_list():
    lines = [["a", word, "b"] for word in ("x", "y") for _ in range(20)]
    lines += [["c", "z", "d"] for _ in range(20)]
    tied = group_tokens(lines)
    assert tied["x"] == tied["y"]
    assert tied["z"] != tied["x"]
    assert group_tokens([["rare"]]) == {}


def test_grouped_pointer_is_causal_and_does_not_read_word_identity():
    torch.manual_seed(29)
    model = ContextPointer(torch.tensor([0, 1, 2, 2, 4, 5]), fields=3, d=8)
    x = torch.tensor([[[[0, 0], [3, 5]], [[2, 4], [3, 0]]]])
    scores = model(x)
    assert scores.shape == (1, 2, 3, 6)
    assert (scores[:, 0, :, 2:4] < -1e6).all()
    torch.testing.assert_close(scores[:, :1], model(x[:, :1]))
    torch.testing.assert_close(scores, model(x.masked_fill(x == 3, 2)))
    scores[..., :2].sum().backward()
    assert model.tracker.word.weight.grad.abs().sum() > 0


def test_actions_copy_surface_forms_then_keep_or_clear():
    x = torch.tensor([[[[0], [3]], [[4], [0]], [[0], [5]]]])
    actions = torch.tensor([[[3, 0], [0, 2], [1, 3]]])
    values = ContextPointer.resolve(x, actions)
    assert values.tolist() == [[[3, 0], [3, 4], [0, 5]]]


def test_one_pass_corpus():
    lines = [["a", word, "b"] for word in ("x", "y") for _ in range(20)]
    assert group_tokens(iter(map(iter, lines))) == group_tokens(lines)


def test_invalid_action_or_padding():
    import pytest
    x = torch.tensor([[[[0], [3]], [[4], [0]]]])
    for actions in (torch.tensor([[[-1], [1]]]), torch.tensor([[[2], [1]]]),
                    torch.tensor([[[1]]]), torch.tensor([[[0], [4]]])):
        with pytest.raises(ValueError):
            ContextPointer.resolve(x, actions)
