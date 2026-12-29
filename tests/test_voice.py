import shutil

import pytest
import torch

from test_alpha import tiny, clip


def test_native_audio_updates_only_colour():
    model = tiny()
    v, a = clip()
    session = model.start()
    with pytest.raises(ValueError):
        session.voice(a)
    session.clip(v, a)
    old = session.facts.clone()
    proposed = model.encode_voice(a)
    assert proposed.shape == (1, 256)
    proposed.square().mean().backward()
    assert model.stream.dialogue.core.memory.weight_ih_l0.grad.abs().sum() > 0
    assert model.grid.acoustic[0].weight.grad.abs().sum() > 0
    assert model.spelling[0].weight.grad is None
    session.voice(a)
    session.clear_buffer()
    assert torch.equal(session.facts[:, 1], proposed)
    assert (session.facts != old).any(-1).tolist() == [[False, True, False, False, False, False]]
    assert session.reply() == f"The colour is {session.ask('colour')}."


def test_invalid_updates_are_atomic():
    s = tiny().start()
    v, a = clip()
    s.clip(v, a)
    s.update("Please change the colour to green.")
    expected = s.facts.clone()
    s.correct("green")
    assert torch.equal(s.facts, expected)
    for bad in (a.float(), a[:, :, :-1], a[:0], a.expand(2, -1, -1), a * 0):
        with pytest.raises(ValueError):
            s.voice(bad)
    for bad in ("not red", "red or blue", "is it red?", "yellow", "reddish", "don't use green"):
        with pytest.raises(ValueError):
            s.update(bad)
    assert torch.equal(s.facts, expected)


def test_variable_speech_uses_same_latent_and_checkpoint(tmp_path):
    from loops.alpha import SpokenAlpha
    base = tiny()
    m = SpokenAlpha(base.stream, {}, 1., [(getattr(base, f"mean{i}"), getattr(base, f"scale{i}"))
                                          for i in range(3)], base.vocabulary).eval()
    v, a = clip()
    waveform = a.flatten()[:23000]
    s = m.start()
    s.clip(v, a)
    old = s.facts.clone()
    s.listen(waveform)
    assert (s.facts != old).any(-1).tolist() == [[False, True, False, False, False, False]]
    path = tmp_path / "voice.pt"
    m.save(path)
    restored = SpokenAlpha.load(path)
    torch.testing.assert_close(restored.encode_request(waveform), s.facts[:, 1])
    for bad in (waveform[:5], waveform.float(), waveform[None], waveform * 0, waveform.repeat(9)):
        with pytest.raises(ValueError):
            s.listen(bad)


def test_unsupported_instruction_does_not_replace_colour():
    s = tiny().start()
    s.clip(*clip())
    old = s.facts.clone()
    for bad in ("change from red to yellow", "remove blue", "blueberries are red", "green and yellow"):
        with pytest.raises(ValueError):
            s.update(bad)
    assert torch.equal(s.facts, old)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
def test_audio_file_and_cli(tmp_path, capsys):
    import wave
    from loops.alpha_cli import decode_voice, run
    v, a = clip()
    path = tmp_path / "request.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 14700, 0, "NONE", ""))
        w.writeframes(a.numpy().tobytes())
    assert torch.equal(decode_voice(path), a.flatten())
    model = tiny()
    s = model.start()
    s.clip(v, a)
    model.start = lambda: s
    run(model, ["update make it blue", f"voice {path}", "clear", "reply"], "cpu")
    lines = capsys.readouterr().out.splitlines()
    assert lines[1:] == [s.reply(), "ok", s.reply()]
