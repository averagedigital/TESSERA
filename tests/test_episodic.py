import pytest
import torch

from baseline.episodic import EpisodeBuffer


@pytest.mark.parametrize("bits,capacity", [(4, 42), (8, 21)])
def test_compressed_recall(bits, capacity):
    memory = EpisodeBuffer(32, 64, capacity, bits)
    assert memory.storage.numel() * memory.storage.element_size() == 2016
    with pytest.raises(ValueError):
        memory.lookup(torch.ones(32))
    torch.manual_seed(17)
    records = torch.nn.functional.normalize(torch.randn(capacity + 3, 96), dim=1)
    for record in records:
        memory.append(record[:32], record[32:])
    queries = records[-capacity:, :32]
    scale = 2 ** (bits - 1) - 1
    decoded = (records[-capacity:] * scale).round() / scale
    ids = (queries @ torch.nn.functional.normalize(decoded[:, :32], dim=1).T).argmax(1)
    torch.testing.assert_close(memory.lookup(queries), decoded[ids, 32:])
    memory.clear()
    with pytest.raises(ValueError):
        memory.lookup(queries)


def test_ties_and_invalid_inputs():
    memory = EpisodeBuffer(2, 2, 2, 4)
    for i in [1., 0., -1.]:
        memory.append(torch.tensor([1., 0.]), torch.tensor([i, 0.]))
    torch.testing.assert_close(memory.lookup(torch.tensor([1., 0.])), torch.zeros(2))
    for key in [torch.zeros(2), torch.ones(3), torch.tensor([2., 0.]), torch.tensor([float("nan"), 1.])]:
        with pytest.raises(ValueError):
            memory.append(key, torch.ones(2))


def test_query_scale():
    memory = EpisodeBuffer(4, 2, 2, 8)
    memory.append(torch.tensor([1., 1., 1., 0.]), torch.zeros(2))
    memory.append(torch.ones(4), torch.ones(2))
    torch.testing.assert_close(memory.lookup(torch.ones(4) * 2.2e38), torch.ones(2))
