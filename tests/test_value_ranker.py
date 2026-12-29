import pytest
import torch

from baseline.stream import Stream
from baseline.value_ranker import ValueRanker
from loops.unified import Unified


def tracker():
    torch.manual_seed(17)
    model = Stream({"north": 2, "south": 3}, ("area", "price", "other"),
                   [{"": 0, "north": 1, "south": 2}, {"": 0, "low": 1}, {"": 0}],
                   8, cutoff=.03, consolidate=True).eval()
    with torch.no_grad():
        model.dialogue.head.weight.zero_()
        model.dialogue.head.bias.copy_(torch.tensor([0., 1., .99]))
    return model


def test_ranker_preserves_occupancy_memory_and_mask(tmp_path):
    stream = tracker()
    ranker = ValueRanker(stream).eval()
    tokens = torch.cat([stream.tokens("", "north"), stream.tokens("", "south")])
    original = stream.step(tokens, adaptive=True)
    ranked = stream.step(tokens, adaptive=True, ranker=ranker)
    torch.testing.assert_close(original.state, ranked.state)
    torch.testing.assert_close(original.rounds, ranked.rounds)
    torch.testing.assert_close(original.actions, ranked.actions)
    assert torch.equal(original.logits[..., 0], ranked.logits[..., 0])
    assert torch.equal(original.logits[..., 1:].amax(-1), ranked.logits[..., 1:].amax(-1))
    assert torch.equal(original.logits[:, stream.dialogue.invalid], ranked.logits[:, stream.dialogue.invalid])
    assert (ranked.logits.argmax(-1) == 0).equal(original.logits.argmax(-1) == 0)
    assert not torch.equal(ranked.logits[0], ranked.logits[1])
    path = tmp_path / "ranker.pt"
    torch.save(ranker.state_dict(), path)
    restored = ValueRanker(stream).eval()
    restored.load_state_dict(torch.load(path, weights_only=True))
    for j in range(len(tokens)):
        out = stream.step(tokens[j:j+1], adaptive=True, ranker=restored)
        torch.testing.assert_close(out.logits[0], ranked.logits[j])


def test_session_uses_ranked_values_and_rejects_incompatible_stream():
    stream = tracker()
    ranker = ValueRanker(stream).eval()
    net = Unified(stream, {}, 1.).eval()
    session = net.session(ranker=ranker)
    for i, text in enumerate(("north", "south")):
        expected = stream.step(stream.tokens("", text), session.state, adaptive=True, ranker=ranker)
        actual = session.append("user", text)
        torch.testing.assert_close(actual.logits, expected.logits)
        assert session.snapshots[i] == expected.logits.argmax(-1)[0].tolist()
    with pytest.raises(ValueError, match="adaptive"):
        stream.step(stream.tokens("", "north"), ranker=ranker)
    other = tracker()
    other.vocab = {"west": 2, "east": 3}
    with pytest.raises(ValueError, match="schema"):
        other.step(other.tokens("", "west"), adaptive=True, ranker=ranker)


def test_changed_token_dictionary_cannot_reuse_old_matches():
    stream = tracker()
    ranker = ValueRanker(stream)
    stream.vocab["south"], stream.vocab["north"] = 2, 3
    with pytest.raises(ValueError, match="schema"):
        stream.step(stream.tokens("", "north"), adaptive=True, ranker=ranker)
