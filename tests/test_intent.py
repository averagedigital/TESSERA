import pytest
import torch

from test_alpha import tiny, clip
from loops.intent import IntentAlpha


def reader():
    base = tiny()
    stats = [(getattr(base, f"mean{i}"), getattr(base, f"scale{i}")) for i in range(3)]
    return IntentAlpha(base.stream, {}, 1., stats, base.vocabulary).eval()


def test_refusal_is_atomic_and_survives_reload(tmp_path):
    m = reader()
    s = m.start()
    v, a = clip()
    with pytest.raises(ValueError):
        s.listen(a.flatten())
    s.clip(v, a)
    old = s.facts.clone()
    for text in ("", "not blue", "green or red", "change from blue to yellow",
                 "do not make it two", "is it red?", "play some music"):
        assert not s.update(text)
    with torch.no_grad():
        m.route.weight.zero_()
        m.route.bias.zero_()
        m.route.bias[0] = 50
    assert not s.listen(a.flatten())
    s.clear_buffer()
    assert torch.equal(old, s.facts)
    path = tmp_path / "intent.pt"
    m.save(path)
    restored = IntentAlpha.load(path)
    other = restored.start()
    other.clip(v, a)
    assert not other.listen(a.flatten())
    assert torch.equal(old, other.facts)


def test_parallel_copy_and_frozen_acoustic_features():
    m = reader()
    assert m.sentence(m.subjects(["lamp", "lights"])).shape == (2, 4, 5)
    assert m.text_features(["make it blue", "turn the lights green"]).shape[0] == 2
    _, a = clip()
    route, digits = m.classify(m.request_features(a.flatten())[None])
    assert route.shape == (1, 3) and digits.shape == (1, 10)
    (route.sum() + digits.sum()).backward()
    assert m.grid.acoustic[0].weight.grad.abs().sum() > 0


def test_route_uses_pretrained_colour_detector():
    m = reader()
    _, a = clip()
    m.classify(m.request_features(a.flatten())[None])[0].sum().backward()
    assert m.detector[0].weight.grad is not None


def test_cli_refusal_does_not_report_a_write(capsys):
    from loops.alpha_cli import run
    m = reader()
    s = m.start()
    s.clip(*clip())
    m.start = lambda: s
    run(m, ["update do not change to blue", "reply digit"], "cpu")
    assert capsys.readouterr().out.splitlines() == ["unchanged", s.reply("digit")]


def test_conflicting_address_never_overwrites_another_field():
    m = reader()
    s = m.start()
    s.clip(*clip())
    old = s.facts.clone()
    with torch.no_grad():
        m.address[-1].weight.zero_()
        m.address[-1].bias.zero_()
        m.address[-1].bias[4] = 50
    assert not s.update("blue")
    assert torch.equal(s.facts, old)
    assert s.update("five") == "digit"
    assert (old != s.facts).any(-1).tolist() == [[False, False, False, False, True, False]]


def test_mixed_or_numeric_input_cannot_force_a_single_word_write():
    m = reader()
    with torch.no_grad():
        m.address[-1].weight.zero_()
        m.address[-1].bias.zero_()
        m.address[-1].bias[1] = 50
    s = m.start()
    s.clip(*clip())
    old = s.facts.clone()
    assert not s.update("не red")
    assert not s.update("red 2")
    assert torch.equal(s.facts, old)
