import math

import pytest
import torch

from baseline.digit_audio import DigitAudio


def test_active_span_is_independent_of_position_and_batch():
    x = torch.zeros(3, 32, 64)
    x[0, 4:13, :28] = x[1, 15:24, :28] = 1
    x[1, :, 28:] = 2
    x[2] = 3
    features = DigitAudio.features(x)
    assert features.shape == (3, 2, 32, 28)
    torch.testing.assert_close(features[:1], DigitAudio.features(x[1:2]))
    torch.testing.assert_close(features[2, 0], torch.full((32, 28), math.log(11)))
    assert not features[0, 0, [0, -1]].count_nonzero()
    assert features[0, 1].abs().sum() > 0
    torch.testing.assert_close(features[:, 1], features[:, 0] - features[:, 0].mean(1, keepdim=True))


def test_sensor_roundtrip_and_pair_codebook(tmp_path):
    torch.manual_seed(17)
    m = DigitAudio(torch.tensor([.1, -.2]), torch.tensor([.5, 1.5])).eval()
    x = torch.rand(3, 32, 64)
    logits = m(x)
    assert logits.shape == (3, 10) and logits.isfinite().all()
    assert not torch.allclose(logits[0], logits[1])
    path = tmp_path / "digits.pt"
    m.save(path)
    restored = DigitAudio.load(path)
    torch.testing.assert_close(restored(x), logits)
    table = torch.randn(10, 96)
    torch.testing.assert_close(restored.encode(x, table), table[logits.argmax(-1)])
    with pytest.raises(ValueError):
        restored.encode(x, table[:9])
    with pytest.raises(ValueError):
        restored.encode(x, table[:, :95])
    with pytest.raises(ValueError):
        restored.encode(x, table.fill_(float("nan")))


@pytest.mark.parametrize("x", [
    torch.ones(0, 32, 64), torch.ones(2, 64, 32), torch.ones(1, 32, 64, dtype=torch.long),
    torch.zeros(1, 32, 64), torch.full((1, 32, 64), -1.),
    torch.full((1, 32, 64), float("nan")), torch.full((1, 32, 64), 100.),
])
def test_invalid_recordings(x):
    with pytest.raises(ValueError):
        DigitAudio.features(x)


def test_invalid_statistics_and_checkpoint(tmp_path):
    with pytest.raises(ValueError):
        DigitAudio(torch.zeros(2), torch.tensor([0., 1.]))
    with pytest.raises(ValueError):
        DigitAudio(torch.tensor([float("inf"), 0.]), torch.ones(2))
    path = tmp_path / "other.pt"
    torch.save({"format": "other"}, path)
    with pytest.raises(ValueError):
        DigitAudio.load(path)
