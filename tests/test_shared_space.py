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
