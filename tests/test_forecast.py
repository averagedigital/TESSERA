import pytest
import torch

from baseline.forecast import WordForecast


def test_forecast_history_is_causal_and_uses_word_presence():
    torch.manual_seed(17)
    m = WordForecast([f"word{i}" for i in range(12286)]).eval()
    x = m.tokens(["Word50, WORD50!", "???", "word51", "unknown"])[None]
    assert x[0, 0, :3].tolist() == [52, 52, 0]
    assert x[0, 3, 0] == 1
    roles = torch.tensor([[0, 1, 0, 1]])
    with torch.no_grad():
        m.strength.weight.zero_()
        m.strength.bias.zero_()
        direct = m(x, roles)
        m.strength.bias.copy_(torch.tensor([2., 1.]))
        out = m(x, roles)
    assert out.shape == (1, 4, 2048)
    assert m.words[0] == "word50"
    torch.testing.assert_close((out - direct)[0, :, 0], torch.tensor([2., .75, .75**2, .75**3]))
    torch.testing.assert_close(out[:, :2], m(x[:, :2], roles[:, :2]))
    assert (out[:, :, 2:] == direct[:, :, 2:]).all()


def test_forecast_checkpoint_and_invalid_inputs(tmp_path):
    vocab = [f"w{i}" for i in range(12286)]
    m = WordForecast(vocab)
    path = tmp_path / "model.pt"
    m.save(path)
    restored = WordForecast.load(path)
    x = m.tokens(["w2"])[None]
    r = torch.zeros(1, 1, dtype=torch.long)
    torch.testing.assert_close(m(x, r), restored(x, r))
    for tokens, roles in ((x.float(), r), (x, r+2), (x-1, r), (x[:, :0], r[:, :0]),
                          (x.expand(1, 33, 48), r.expand(1, 33)), (x, r[:0])):
        with pytest.raises(ValueError):
            m(tokens, roles)
    with pytest.raises(ValueError):
        WordForecast(vocab[:-1] + [vocab[0]])


def test_forecast_last_output_word_and_unsupported_turn(tmp_path):
    m = WordForecast([f"word{i}" for i in range(12286)])
    with torch.no_grad():
        m.strength.bias.copy_(torch.tensor([1., 2.]))
    path = tmp_path / "weights.pt"
    m.save(path)
    restored = WordForecast.load(path)
    assert restored.words[-1] == "word2097"
    x = restored.tokens(["word2097 word2097", "word2098"])[None]
    r = torch.tensor([[1, 0]])
    prediction = restored(x, r)
    torch.testing.assert_close(prediction, m(x, r))
    with torch.no_grad():
        restored.strength.bias.zero_()
    diff = prediction - restored(x, r)
    torch.testing.assert_close(diff[0, :, -1], torch.tensor([1., 1.5]))
    assert not diff[:, :, :-1].any()
    with pytest.raises(ValueError):
        restored.tokens([None])
