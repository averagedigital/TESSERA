import pytest
import torch

from baseline.aligned_text import AlignedText
from tessera import Reference, Workspace
from loops.grid_speech import GridSpeech
from test_alpha import tiny, clip


def test_attach_preserves_outputs_and_rounds():
    torch.manual_seed(17)
    grid = GridSpeech().eval()
    v, a = clip()
    m = Reference(grid, cutoff=.73)
    with pytest.raises(ValueError):
        m.turn(torch.ones(1, 2, dtype=torch.long))
    with pytest.raises(ValueError):
        m.generate(torch.ones(1, 96, dtype=torch.long))
    before = m.recognize(v, a)
    torch.testing.assert_close(before, grid.adaptive(v, a, cutoff=.73))
    memory = tiny().stream
    m.attach_memory(memory)
    x = memory.tokens("", "north")
    expected = memory.step(x, adaptive=True)
    torch.testing.assert_close(m.turn(x).logits, expected.logits)
    language = AlignedText(32, 12, 4)
    m.attach_language(language)
    ids = torch.ones(1, 96, dtype=torch.long)
    assert torch.equal(m.generate(ids), language.generate(ids, rounds=4, blank_penalty=1.))
    torch.testing.assert_close(m.recognize(v, a), before)
    torch.testing.assert_close(m.turn(x).logits, expected.logits)
    with pytest.raises(ValueError):
        m.attach_memory(memory)


def test_refuse_language_before_memory():
    with pytest.raises(ValueError):
        Reference(GridSpeech(), cutoff=.8).attach_language(AlignedText(32, 12, 4))


def test_load_complete_reference(tmp_path):
    with pytest.raises(ValueError):
        Reference.load(tmp_path, 99)
    for folder in ("grid_speech", "stream", "aligned"):
        (tmp_path / folder).mkdir()
    grid = GridSpeech().eval()
    torch.save(grid.state_dict(), tmp_path / "grid_speech/av-17.pt")
    memory = tiny().stream
    memory.save(tmp_path / "stream/consolidated-17.pt")
    with pytest.raises(FileNotFoundError):
        Reference.load(tmp_path, 17)
    language = AlignedText(32, 12, 4).eval()
    vocab = [str(i) for i in range(32)]
    torch.save(dict(model=language.state_dict(), vocab=vocab, classes=torch.zeros(4, 12)),
               tmp_path / "aligned/aligned-17.pt")
    model = Reference.load(tmp_path, 17)
    assert not any(module.training for module in model.modules())
    assert model.vocabulary == tuple(vocab)
    Workspace(model).save(tmp_path / "shared-17.pt", seed=17)
    joined = Reference.load(tmp_path, 17, workspace=True)
    Workspace(model, ordered=True).save(tmp_path / "ordered-17.pt", seed=17)
    ordered = Reference.load(tmp_path, 17, workspace="ordered")
    assert ordered.workspace.ordered
    with pytest.raises(ValueError):
        Reference.load(tmp_path, 17, workspace="unknown")
    words = model.memory.tokens("", "north")
    assert joined.workspace.text(joined, words).shape == (1, 64)
    v, a = clip()
    torch.testing.assert_close(model.recognize(v, a), grid.adaptive(v, a, cutoff=.73))
    state = None
    original = None
    for word in ("north", ""):
        x = memory.tokens("", word)
        step = model.turn(x, state)
        control = memory.step(x, original, adaptive=True)
        torch.testing.assert_close(step, control)
        state, original = step.state, control.state
    ids = torch.ones(1, 96, dtype=torch.long)
    assert torch.equal(model.generate(ids), language.generate(ids, rounds=4, blank_penalty=1.))


def test_open_text_requires_matching_weights(tmp_path):
    from tessera.workspace import Spelling

    for folder in ("grid_speech", "stream", "aligned"):
        (tmp_path / folder).mkdir()
    grid = GridSpeech().eval()
    torch.save(grid.state_dict(), tmp_path / "grid_speech/av-17.pt")
    tiny().stream.save(tmp_path / "stream/consolidated-17.pt")
    language = AlignedText(32, 12, 4)
    torch.save(dict(model=language.state_dict(), vocab=list(map(str, range(32))),
                    classes=torch.zeros(4, 12)), tmp_path / "aligned/aligned-17.pt")
    model = Reference.load(tmp_path, 17)
    Workspace(model, ordered=True).save(tmp_path / "ordered-17.pt", seed=17)
    path = tmp_path / "spelling-17.pt"
    with pytest.raises(FileNotFoundError):
        Reference.load(tmp_path, 17, workspace="open")
    for seed in (29, 17):
        torch.save(dict(seed=seed, state=Spelling().state_dict()), path)
        if seed == 29:
            with pytest.raises(ValueError):
                Reference.load(tmp_path, 17, workspace="open")
    from tessera.names import NameMemory
    names = NameMemory({"to": 2}, (("taxi", "destination"),))
    torch.save(dict(state=names.state_dict(), fields=names.fields, vocab=names.vocab, seed=17),
               tmp_path / "names-17.pt")
    loaded = Reference.load(tmp_path, 17, workspace="open", names=True)
    actual, expected = loaded.names.update("", "to Paris"), names.update("", "to Paris")
    assert actual.values == expected.values
    torch.testing.assert_close(actual.hidden, expected.hidden)
    assert loaded.embed_text(["Zephyr"]).shape == (1, 64)
