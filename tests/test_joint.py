import pytest
import torch

from loops.joint import Joint


def small():
    torch.manual_seed(17)
    return Joint(vocab={"north": 2}, fields=("a", "b"), values=[{"": 0, "x": 1}] * 2,
                 vocabulary=tuple(map(str, range(512))), idf={}, unknown=1., d=16)


def test_one_core_causal_and_reload(tmp_path):
    model = small().eval()
    v = torch.randn(2, 6, 12, 256)
    a = torch.randn(2, 6, 12, 96)
    tokens = torch.randint(0, 3, (2, 3, 2, 7))
    image = torch.randn(2, 768)
    question = torch.tensor([[2, 1], [1, 0]])
    digits = torch.eye(10)
    meeting = torch.randn(2, 7, 8)

    def outputs(m):
        return [m.speech(v, a), m.answer(image, question), m.dialogue(tokens),
                m.next_words(tokens), m(meeting), m.calculate(digits, digits.flip(0))]

    scores = outputs(model)
    assert [s.shape for s in scores] == [(2, 6, 3, 4), (2, 2), (2, 3, 2, 2),
                                         (2, 3, 512), (2, 7), (10, 4)]
    for y in scores:
        model.zero_grad()
        y.square().mean().backward()
        assert model.core.core.edge.weight.grad.abs().max() > 0
    torch.testing.assert_close(scores[0][:, :2], model.speech(v[:, :2], a[:, :2]))
    torch.testing.assert_close(scores[2][:, :2], model.dialogue(tokens[:, :2]))
    path = tmp_path / "joint.pt"
    model.save(path)
    restored = Joint.load(path)
    assert not restored.training
    for before, after in zip(scores, outputs(restored), strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert restored.tokens("", "North").tolist() == [[[0], [2]]]
    assert restored.fields == ("a", "b")
    assert len(restored.vocabulary) == 512
    assert len({id(p) for p in restored.parameters()}) == len(list(restored.named_parameters(remove_duplicate=False)))


def test_invalid_observations_and_checkpoint(tmp_path):
    model = small()
    x = torch.eye(10)
    for bad in (x[:2], x * 0, -x, x * torch.nan, x.long(), x[:, :9]):
        with pytest.raises(ValueError):
            model.calculate(x, bad)
    with pytest.raises(ValueError):
        model.speech(None, None)
    path = tmp_path / "other.pt"
    torch.save({"format": "tessera-mm-1"}, path)
    with pytest.raises(ValueError, match="format"):
        Joint.load(path)


def test_meeting_and_raw_text_round_trip(tmp_path):
    path = tmp_path / "joint.pt"
    small().save(path)
    model = Joint.load(path)
    memory = model.meeting()
    memory.append("Ada", "north")
    assert memory.rank(model, "north") == [0]
    pair = model.tokens("", "North.")
    torch.testing.assert_close(model.dialogue(pair), model.dialogue(pair[:, None]))
    forecast = model.forecast_tokens("", "North.")
    assert forecast.shape == (1, 1, 2, 48)
    assert forecast.sum().item() == 2
    assert model.next_words(forecast).shape == (1, 1, 512)


def test_numerical_inputs_affect_saved_readout(tmp_path):
    model = small()
    path = tmp_path / "trained.pt"
    model.save(path)
    restored = Joint.load(path)
    x = torch.eye(10)
    outputs = restored.calculate(x, x.flip(0))
    torch.testing.assert_close(outputs, model.calculate(x, x.flip(0)))
    assert not torch.allclose(outputs, restored.calculate(x.roll(1, 0), x.flip(0)))
    assert not torch.allclose(outputs, restored.calculate(x, x))


def test_reject_invalid_normalization(tmp_path):
    path = tmp_path / "invalid.pt"
    small().save(path)
    data = torch.load(path, weights_only=True)
    data["state"]["scale1"][0] = 0
    torch.save(data, path)
    with pytest.raises(ValueError, match="statistics"):
        Joint.load(path)


def test_adaptive_turns_match_batch_and_budget(tmp_path):
    torch.manual_seed(29)
    model = Joint(vocab={"north": 2}, fields=("a", "b"), values=[{"": 0, "x": 1}] * 2,
                  vocabulary=tuple(map(str, range(512))), idf={}, unknown=1., d=16,
                  adaptive=True)
    x = torch.randint(0, 3, (8, 6, 2, 4))
    scores = model.dialogue(x)
    scores.square().mean().backward()
    assert model.core.halt.weight.grad.abs().max() > 0
    path = tmp_path / "adaptive.pt"
    model.save(path)
    restored = Joint.load(path)
    torch.testing.assert_close(restored.dialogue(x), scores)
    for bias, expected in ((10., 1), (-10., 2)):
        with torch.no_grad():
            restored.core.halt.weight.zero_()
            restored.core.halt.bias.fill_(bias)
        state = None
        outputs = []
        for pair in x.unbind(1):
            logits, depth, state = restored.turn(pair, state)
            assert depth.eq(expected).all()
            outputs.append(logits)
        torch.testing.assert_close(torch.stack(outputs, 1), restored.dialogue(x))


@pytest.mark.parametrize(("bias", "expected"), [(-1e-8, 2), (0., 1), (1e-8, 1)])
def test_stop_boundary_matches_sparse_execution(bias, expected):
    from loops.joint import AdaptiveSituation

    torch.manual_seed(29)
    core = AdaptiveSituation(16)
    x = torch.randn(4, 3, 2, 16)
    with torch.no_grad():
        core.halt.weight.zero_()
        core.halt.bias.fill_(bias)
        dense, depth = core.sequence(x)
        sparse, actual = core.eval().sequence(x)
    assert depth.eq(expected).all() and actual.eq(expected).all()
    torch.testing.assert_close(dense, sparse)


def continuous():
    torch.manual_seed(41)
    return Joint(vocab={"north": 2}, fields=("a", "b"), values=[{"": 0, "x": 1}] * 2,
                 vocabulary=tuple(map(str, range(512))), idf={}, unknown=1., d=16,
                 adaptive=True, continuous=True)


def test_continuous_sensor_pairs_share_core_and_reload(tmp_path):
    model = continuous().eval()
    a, b = torch.rand(2, 1, 24, 24), torch.rand(2, 1, 24, 24)
    pairs = [("image", "image"), ("image", "touch"), ("touch", "image"), ("touch", "touch")]
    scores = [model.calculate_images(a, b, sensors=p) for p in pairs]
    for result in scores:
        assert result.shape == (2, 4)
        assert torch.autograd.grad(result.sum(), model.core.core.edge.weight)[0].abs().max() > 0
    assert not torch.allclose(scores[0], scores[1])
    assert not torch.allclose(scores[0], scores[2])
    path = tmp_path / "continuous.pt"
    model.save(path)
    restored = Joint.load(path)
    for pair, result in zip(pairs, scores, strict=True):
        torch.testing.assert_close(restored.calculate_images(a, b, sensors=pair), result, rtol=0, atol=0)
    torch.testing.assert_close(restored.calculate_images(a, b), scores[0])
    x = model.tokens("", "north")
    torch.testing.assert_close(restored.dialogue(x), model.dialogue(x))


def test_sensor_contracts_are_distinct():
    model = continuous()
    x = torch.rand(2, 1, 24, 24)
    with pytest.raises(ValueError, match="probabilities"):
        model.calculate(torch.eye(10), torch.eye(10))
    with pytest.raises(ValueError, match="continuous"):
        small().calculate_images(x, x)
    with pytest.raises(ValueError, match="sensor"):
        model.calculate_images(x, x, sensors=("image", "audio"))
    for bad in (x[:0], x[:1], x.squeeze(1), x.long(), x * torch.nan, x + 2):
        with pytest.raises(ValueError):
            model.calculate_images(x, bad)


def test_normalize_digit_maps():
    from loops.joint import normalize_digits

    x = torch.zeros(2, 1, 16, 16)
    x[0, 0, 3:12, 4:6] = 1
    x[1] = x[0] * 255
    y = normalize_digits(x)
    assert y.shape == (2, 1, 24, 24) and y.min() >= 0 and y.max() > .5
    torch.testing.assert_close(y[0], y[1])
    for bad in (x[:, :, :10], x * torch.inf, x[:0], x.long()):
        with pytest.raises(ValueError):
            normalize_digits(bad)


def test_normalized_solid_regions_are_valid_arithmetic_inputs():
    from loops.joint import normalize_digits

    image = torch.zeros(1, 1, 16, 16)
    image[:, :, :8, :8] = 1
    operand = normalize_digits(image)
    assert 0 <= operand.min() < operand.max() <= 1
    assert continuous().eval().calculate_images(operand, operand).isfinite().all()
