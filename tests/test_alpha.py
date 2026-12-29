import pytest
import torch

from baseline.stream import Stream
from loops.alpha import Alpha
from loops.multimodal import Multimodal
from loops.situation import Situation


def tiny():
    torch.manual_seed(17)
    stream = Stream({"north": 2}, (("hotel", "area"), ("restaurant", "area")),
                    [{"": 0, "north": 1}] * 2, 8, cutoff=.03, consolidate=True)
    stats = [(torch.zeros(n), torch.ones(n)) for n in (256, 96, 768)]
    return Alpha(stream, {}, 1., stats, tuple(map(str, range(512)))).eval()


def clip():
    return (torch.randint(256, (1, 12, 6, 32, 32), dtype=torch.uint8),
            torch.randint(-32000, 32000, (1, 12, 3528), dtype=torch.int16))


def test_one_core_and_checkpoint(tmp_path):
    m = tiny()
    assert sum(isinstance(layer, Situation) for layer in m.modules()) == 1
    v, a = clip()
    x = m.encode_clip(v, a)
    proposal, address = m.encode_word(m.characters(["red"]))
    assert x.shape == (1, 6, 256)
    assert proposal.shape == (1, 256) and address.shape == (1, 6)
    for y in (x, proposal, address, m.answer(torch.rand(1, 768), torch.ones(1, 2, dtype=torch.long))):
        m.zero_grad()
        y.square().sum().backward(retain_graph=True)
        assert m.stream.dialogue.core.memory.weight_ih_l0.grad.abs().sum() > 0
    path = tmp_path / "alpha.pt"
    m.save(path)
    restored = Alpha.load(path)
    torch.testing.assert_close(restored.encode_clip(v, a), x)
    torch.testing.assert_close(restored.encode_word(restored.characters(["RED"])), (proposal, address))
    with pytest.raises(ValueError):
        Multimodal.load(path)


def test_selective_write_after_eviction():
    m = tiny()
    s = m.start()
    with pytest.raises(ValueError):
        s.ask()
    with pytest.raises(ValueError):
        s.correct("red")
    v, a = clip()
    s.clip(v, a)
    before = s.ask().split()
    assert len(before) == 6 and s.ask("colour") == before[1]
    v.zero_()
    a.zero_()
    s.turn("north")
    s.clear_buffer()
    assert s.ask().split() == before
    assert s.dialogue.state is not None and not s.dialogue.snapshots and s.dialogue.last is None
    proposal, address = m.encode_word(m.characters(["green"]))
    target = address.argmax().item()
    old = s.facts.clone()
    s.correct("green")
    torch.testing.assert_close(s.facts[0, target], proposal[0])
    assert torch.equal(s.facts[:, torch.arange(6) != target], old[:, torch.arange(6) != target])
    with pytest.raises(ValueError):
        s.correct("not a word")
    with pytest.raises(ValueError):
        s.ask("address")
    with pytest.raises(ValueError):
        m.start().ask()


def test_correct_after_inference_context_does_not_mutate_prior_state():
    s = tiny().start()
    with torch.inference_mode():
        s.clip(*clip())
    prior = s.facts
    snapshot = prior.clone()
    s.correct("red")
    assert torch.equal(prior, snapshot)
    assert (s.facts != prior).any(-1).sum() == 1


def test_word_input_rejects_malformed_spellings():
    m = tiny()
    x = m.characters(["red", "again"])
    for bad in (x[:, :, None], x.float(), x[:0], x[:, :-1], x - 1, x + 26):
        with pytest.raises(ValueError):
            m.encode_word(bad)
