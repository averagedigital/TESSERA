import pytest
import torch

from baseline.stream import Stream
from loops.unified import Unified


def model():
    torch.manual_seed(17)
    stream = Stream({"north": 2, "south": 3}, ("area", "price"),
                    [{"": 0, "north": 1, "south": 2}, {"": 0, "high": 1}],
                    8, cutoff=.03, consolidate=True)
    return Unified(stream, {"the": 0., "north": 1., "south": 2.}, 3.).eval()


def test_shared_session_keeps_aligned_facts_and_discards_evicted_turns(tmp_path):
    net = model()
    a, b = net.session(2), net.session(2)
    ref = None
    facts = {}
    for i, text in enumerate(["north", "the", "south"]):
        expected = net.stream.step(net.stream.tokens("", text), ref, adaptive=True)
        ref = expected.state
        out = a.append("user", text)
        torch.testing.assert_close(out.logits, expected.logits)
        facts[i] = expected.logits.argmax(-1)[0].tolist()
    hits = a.search("north")
    assert dict(hits) == {0: facts[0], 2: facts[2]}
    with pytest.raises(ValueError):
        b.search("south")
    assert a.search("north") == hits
    path = tmp_path / "model.pt"
    net.save(path)
    restored = Unified.load(path).session(2)
    with pytest.raises(ValueError):
        restored.search("north")
    for text in ["north", "the", "south"]:
        restored.append("user", text)
    assert restored.search("north") == hits
    torch.testing.assert_close(a.append("agent", "south", previous="north").logits,
                               restored.append("agent", "south", previous="north").logits)


def test_reader_uses_the_same_frozen_situation():
    net = model()
    x = torch.randn(2, 5, 8)
    expected = net.stream.dialogue.core(net.project(x).reshape(2, 5, 2, 8))
    torch.testing.assert_close(net(x), net.head(expected.flatten(2)).squeeze(-1))
    net(x).square().mean().backward()
    assert net.project.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in net.stream.parameters())
    assert sum(isinstance(m, type(net.stream.dialogue.core)) for m in net.modules()) == 1


def test_loaded_eval_stream_supports_training_query_projections():
    source = model().stream.eval()
    net = Unified(source, {}, 1.)
    assert net.training and net.stream.dialogue.core.memory.training
    assert not any(p.requires_grad for p in net.stream.parameters())
    net.eval()
    assert not net.stream.dialogue.core.memory.training


def test_forecast_learns_only_after_observation_and_isolates_sessions(tmp_path):
    net = model()
    net.rules = {(1, "where"): ("north", .1, 3, 3)}
    path = tmp_path / "rules.pt"
    net.save(path)
    net = Unified.load(path)
    a, b = net.session(), net.session()
    with pytest.raises(ValueError):
        a.forecast("where")
    a.append("user", "south")
    assert a.forecast("where") is None
    with pytest.raises(ValueError):
        a.forecast("where")
    a.append("user", "north", previous="where")
    assert a.forecast("where") == "north"
    for _ in range(28):
        a.append("user", "south", previous="where")
        word = a.forecast("where")
    assert word is None
    b.append("user", "south")
    assert b.forecast("where") is None
