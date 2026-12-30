import pytest
import torch

from tessera.workspace import Workspace
from tessera import Reference
from baseline.aligned_text import AlignedText
from loops.grid_speech import GridSpeech
from test_alpha import tiny, clip


def test_common_coordinates_and_frozen_profiles(tmp_path):
    torch.manual_seed(41)
    ref = Reference(GridSpeech(), cutoff=.80)
    ref.attach_memory(tiny().stream)
    ref.attach_language(AlignedText(32, 12, 4))
    ref.eval()
    v, a = clip()
    x = ref.memory.tokens("", "north")
    ids = torch.ones(1, 96, dtype=torch.long)
    before = ref.recognize(v, a), ref.turn(x), ref.generate(ids)
    space = Workspace(ref)
    codes = [space.speech(ref, v, a), space.text(ref, x), space.record(ref, ids)]
    for code in codes:
        assert code.shape == (1, 64)
        torch.testing.assert_close(code.norm(dim=-1), torch.ones(1))
        grad, = torch.autograd.grad(code[0, 0], space.core.edge.weight)
        assert grad.norm() > 0
    assert not set(space.parameters()).intersection(ref.parameters())
    torch.testing.assert_close((ref.recognize(v, a), ref.turn(x), ref.generate(ids)), before)
    path = tmp_path / "space.pt"
    space.save(path, seed=41)
    restored = Workspace.load(path, ref, seed=41)
    torch.testing.assert_close(restored.text(ref, x), codes[1])
    with pytest.raises(ValueError):
        Workspace.load(path, ref, seed=29)


def test_workspace_rejects_another_reference(tmp_path):
    a = Reference(GridSpeech(), cutoff=.73)
    b = Reference(GridSpeech(), cutoff=.82)
    a.seed, b.seed = 17, 29
    for model in (a, b):
        model.attach_memory(tiny().stream)
        model.eval()
    space = Workspace(a)
    path = tmp_path / "space.pt"
    space.save(path, seed=17)
    with pytest.raises(ValueError):
        Workspace.load(path, b, seed=17)
    with pytest.raises(ValueError):
        space.text(b, b.memory.tokens("", "north"))
    with pytest.raises(ValueError):
        space.save(path, seed=29)


def test_paired_alignment_prefers_corresponding_observations():
    codes = torch.eye(4)
    assert Workspace.alignment(codes, codes) < Workspace.alignment(codes, codes.roll(1, 0))
    with pytest.raises(ValueError):
        Workspace.alignment(codes, codes[:2])


def test_text_requires_observed_user_words():
    ref = Reference(GridSpeech(), cutoff=.73)
    ref.attach_memory(tiny().stream)
    ref.eval()
    space = Workspace(ref)
    for tokens in (ref.memory.tokens("north", ""), torch.ones(1, 2, 1)):
        with pytest.raises(ValueError):
            space.text(ref, tokens)


def test_ordered_text_preserves_order_and_ignores_padding(tmp_path):
    torch.manual_seed(29)
    ref = Reference(GridSpeech(), cutoff=.82)
    ref.seed = 29
    ref.attach_memory(tiny().stream)
    ref.eval()
    pair = torch.tensor([[[0, 0], [1, 2]], [[0, 0], [2, 1]]])
    old = Workspace(ref)
    left, right = old.text(ref, pair)
    torch.testing.assert_close(left, right)
    model = Workspace(ref, ordered=True)
    codes = model.text(ref, pair)
    assert not torch.allclose(*codes.unbind())
    torch.testing.assert_close(model.text(ref, torch.nn.functional.pad(pair, (0, 3))), codes)
    model.alignment(codes, codes).backward()
    assert model.context.weight.grad.norm() > 0
    assert all(p.grad is None for p in ref.parameters())
    path = tmp_path / "ordered-29.pt"
    model.save(path, seed=29)
    loaded = Workspace.load(path, ref, seed=29, ordered=True)
    torch.testing.assert_close(loaded.text(ref, pair), codes)
    with pytest.raises(RuntimeError):
        Workspace.load(path, ref, seed=29)


def test_ordered_batch_rejects_missing_or_broadcast_words():
    ref = Reference(GridSpeech(), cutoff=.82)
    ref.attach_memory(tiny().stream)
    ref.eval()
    space = Workspace(ref, ordered=True)
    words = torch.randn(2, 3, 8)
    features = torch.randn(2, 16)
    valid = torch.tensor([[True, True, False], [False, False, False]])
    for seq in ((words[:1], valid[:1]), (words, valid), (words, valid.float())):
        with pytest.raises(ValueError):
            space("text", features, sequence=seq)


def test_unknown_spellings_survive_text_encoding():
    from tessera.workspace import Spelling

    torch.manual_seed(41)
    ref = Reference(GridSpeech(), cutoff=.8)
    ref.attach_memory(tiny().stream)
    ref.workspace = Workspace(ref, ordered=True)
    ref.spelling = Spelling()
    ref.eval()
    words = ["north", "Рига", "Тула", "рига", "north café"]
    codes = ref.embed_text(words)
    assert codes.shape == (5, 64)
    assert not torch.allclose(codes[1], codes[2])
    torch.testing.assert_close(codes[1], codes[3])
    torch.testing.assert_close(codes[1:2], ref.embed_text(["Рига"]))
    torch.testing.assert_close(codes[:1], ref.workspace.text(ref, ref.memory.tokens("", "north")))
    codes[1].sum().backward()
    assert ref.spelling.byte.weight.grad.norm() > 0
    assert ref.memory.dialogue.word.weight.grad is None
    for invalid in ("text", [], ["   "], ["north", ""]):
        with pytest.raises(ValueError):
            ref.embed_text(invalid)


def test_spelling_at_padding_cannot_change_neighbors():
    torch.manual_seed(17)
    ref = Reference(GridSpeech(), cutoff=.73)
    ref.attach_memory(tiny().stream)
    ref.eval()
    space = Workspace(ref, ordered=True)
    tokens = torch.tensor([[[0, 0], [1, 0]]])
    spelling = torch.zeros(1, 2, 128)
    spelling[:, 1] = 100
    torch.testing.assert_close(space.text(ref, tokens, spelling=spelling), space.text(ref, tokens))
