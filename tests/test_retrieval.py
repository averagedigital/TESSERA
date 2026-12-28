import pytest
import torch

from baseline.retrieval import MeetingMemory, MeetingReader


def test_keep_high_information_turns_with_stable_ties():
    bank = MeetingMemory({"the": 0., "north": 2., "west": 2.}, 3., capacity=2)
    bank.append("A", "the the the")
    bank.append("A", "north")
    bank.append("B", "west")
    bank.append("C", "west west")
    assert bank.indices() == [1, 2]
    bank.append("A", "unseen")
    assert bank.indices() == [1, 4]
    x = bank.features("What did A say about north?")
    assert x.shape == (2, 8)
    torch.testing.assert_close(x[0], torch.tensor([.2, .2, .2, 1., torch.log(torch.tensor(2.))/5, 0., 0., 1.]))
    assert x[1, 5] == 1
    assert bank.indices() == [1, 4]


@torch.no_grad()
def test_late_query_preserves_neural_first_then_unique_lexical_hits():
    model = MeetingReader().eval()
    for p in model.parameters():
        p.zero_()
    bank = MeetingMemory({"one": 1., "two": 2.}, 3., capacity=3)
    with pytest.raises(ValueError):
        bank.rank(model, "one")
    for turn in ("other", "one", "two"):
        bank.append("", turn)
    assert bank.rank(model, "one two") == [0, 2, 1]
    assert bank.rank(model, "one") == [0, 1, 2]
    with pytest.raises(ValueError):
        MeetingMemory({}, 1., capacity=0)


@torch.no_grad()
def test_first_choice_tracks_the_reader_after_eviction():
    bank = MeetingMemory({"the": 0., "north": 2., "west": 1.}, 3., capacity=2)
    for turn in ("the", "north", "west"):
        bank.append("A", turn)
    torch.manual_seed(17)
    model = MeetingReader().eval()
    x = bank.features("north")
    scores = model(x[None])[0]
    assert scores[0] != scores[1]
    expected = bank.indices()[int(scores.argmax())]
    assert bank.rank(model, "north")[0] == expected
    model.head.weight.neg_()
    assert bank.rank(model, "north")[0] != expected
