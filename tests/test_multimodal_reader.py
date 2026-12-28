import pytest
import torch

from baseline.stream import Stream
from loops.multimodal import Multimodal


def small():
    torch.manual_seed(17)
    stream = Stream({"north": 2}, ("a", "b"), [{"": 0, "x": 1}] * 2,
                    8, cutoff=.03, consolidate=True)
    stats = [(torch.zeros(d), torch.ones(d)) for d in (256, 96, 768)]
    return Multimodal(stream, {}, 1., stats, tuple(map(str, range(512))))


def test_every_sensor_reaches_same_core_without_future_leakage(tmp_path):
    model = small().eval()
    v = torch.randn(2, 6, 12, 256, requires_grad=True)
    a = torch.randn(2, 6, 12, 96, requires_grad=True)
    image = torch.randn(2, 768, requires_grad=True)
    q = torch.tensor([[2, 3], [4, 0]])
    av = model.speech(v, a)
    assert av.shape == (2, 6, 3, 4)
    torch.testing.assert_close(av[:, :2], model.speech(v[:, :2], a[:, :2]))
    qa = model.answer(image, q)
    assert qa.shape == (2, 2)
    assert model.next_words(torch.ones(2, 3, 2, 4, dtype=torch.long)).shape == (2, 3, 512)
    for loss in (av.square().mean(), qa.square().mean()):
        model.zero_grad()
        loss.backward()
        assert model.stream.dialogue.core.memory.weight_ih_l0.grad.abs().sum() > 0
    assert all(t.grad.abs().sum() > 0 for t in (a, v, image))
    assert model.question.weight.grad.abs().sum() > 0
    path = tmp_path / "mm.pt"
    model.save(path)
    restored = Multimodal.load(path)
    torch.testing.assert_close(restored.speech(v, a), av)
    torch.testing.assert_close(restored.answer(image, q), qa)
    assert restored.session().append("user", "north").logits.shape == (1, 2, 2)


def test_missing_or_misaligned_channels():
    model = small()
    v = torch.randn(2, 6, 12, 256)
    assert torch.isfinite(model.speech(v, None)).all()
    with pytest.raises(ValueError):
        model.speech(None, None)
    with pytest.raises(ValueError):
        model.speech(v, torch.randn(1, 6, 12, 96))


def test_reject_broadcast_images_and_fractional_token_ids():
    model = small()
    with pytest.raises(ValueError):
        model.answer(torch.zeros(2, 1), torch.ones(2, 3, dtype=torch.long))
    with pytest.raises(ValueError):
        model.answer(torch.zeros(2, 768), torch.full((2, 3), 1.5))
    with pytest.raises(ValueError):
        model.answer(torch.zeros(2, 768), torch.ones(1, 3, dtype=torch.long))


def test_forecast_uses_only_completed_turns():
    model = small().eval()
    x = torch.randint(0, 3, (2, 6, 2, 4))
    changed = x.clone()
    changed[:, 3:] = 0
    torch.testing.assert_close(model.next_words(x)[:, :3], model.next_words(changed)[:, :3])
    audio = torch.randn(2, 6, 12, 96)
    assert torch.isfinite(model.speech(None, audio)).all()
