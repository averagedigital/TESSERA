import pytest
import torch

from tessera.names import NameMemory


def test_new_names_are_kept_corrected_and_cleared():
    fields = (("taxi", "departure"), ("taxi", "destination"))
    memory = NameMemory({"to": 2}, fields)
    # Actions 0 and 1 retain and clear. Two field links precede the token positions.
    original = memory.resolve("New Road", "to Новая Площадь", [4, 7], [2, 2])
    assert original == {fields[0]: "new road", fields[1]: "новая площадь"}
    changed = memory.resolve("", "West Lake", [0, 4], [1, 2], original)
    assert changed == {fields[0]: "new road", fields[1]: "west lake"}
    assert original[fields[1]] == "новая площадь"
    swapped = memory.resolve("", "swap", [3, 2], [1, 1], changed)
    assert swapped == {fields[0]: "west lake", fields[1]: "new road"}
    cleared = memory.resolve("", "cancel", [1, 0], [1, 1], changed)
    assert cleared == {fields[1]: "west lake"}
    assert memory.resolve("A", "B", [4, 0], [2, 1]) == {fields[0]: "a"}
    with pytest.raises(ValueError):
        memory.resolve("", "B", [5, 0], [1, 1])


def test_name_checkpoint_and_padding(tmp_path):
    torch.manual_seed(29)
    memory = NameMemory({"to": 2}, (("taxi", "destination"),)).eval()
    x = torch.tensor([[[1, 1], [2, 2], [1, 2]]])
    a, b, hidden = memory(x)
    padded_a, padded_b, padded_hidden = memory(torch.nn.functional.pad(x, (0, 0, 0, 2)))
    torch.testing.assert_close(a, padded_a[:, :, :6])
    torch.testing.assert_close(b, padded_b[:, :3])
    torch.testing.assert_close(hidden, padded_hidden)
    assert not torch.equal(memory(x, hidden)[2], hidden)
    path = tmp_path / "names.pt"
    torch.save(dict(state=memory.state_dict(), fields=memory.fields,
                    vocab=memory.vocab, seed=29), path)
    loaded = NameMemory.load(path, seed=29)
    first = loaded.update("A", "to B")
    expected = memory.update("A", "to B")
    assert first.values == expected.values
    torch.testing.assert_close(first.hidden, expected.hidden)
    second = loaded.update("A", "to B", first)
    torch.testing.assert_close(second.hidden, memory(x, hidden)[2])
    with pytest.raises(ValueError):
        NameMemory.load(path, seed=17)
    with pytest.raises(ValueError):
        loaded.update("", "")


def test_padding_word_cannot_change_valid_tokens():
    torch.manual_seed(17)
    m = NameMemory({"to": 2}, (("taxi", "departure"),))
    x = torch.tensor([[[1, 1], [2, 2], [0, 0]]])
    expected = m(x)
    x[0, -1, 0] = 2
    torch.testing.assert_close(m(x), expected)
