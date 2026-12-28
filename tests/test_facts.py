import pytest
import torch

from baseline.dialogue import Dialogue
from baseline.facts import FactMemory


def test_replacement_survives_reactivation_until_corrected_or_cleared():
    state = None
    # Actions are irrelevant, assign, replace, confirm and clear.
    for value, action, expected in [(1, 1, 1), (2, 2, 2), (0, 0, 2), (3, 1, 2),
                                    (4, 2, 4), (0, 0, 4), (0, 4, 0), (3, 1, 3)]:
        live = torch.tensor([[[float(value)], [9.]]])
        empty = torch.tensor([[value == 0, False]])
        prob = torch.eye(5)[[action, 0]][None]
        out, state = FactMemory.update(live, empty, prob, state)
        assert out.flatten().tolist() == [expected, 9.]
        assert state[0][0, 1].item() == 0


def test_weak_evidence_and_unrelated_events_do_not_overwrite():
    live = torch.ones(1, 1, 2)
    empty = torch.zeros(1, 1, dtype=torch.bool)
    _, state = FactMemory.update(live, empty, torch.tensor([[[0., 0., 0., 1., 0.]]]))
    _, after = FactMemory.update(live * 3, empty, torch.tensor([[[.3, .1, .6, 0., 0.]]]), state)
    out, _ = FactMemory.update(live * 7, ~empty, torch.tensor([[[1., 0., 0., 0., 0.]]]), after)
    torch.testing.assert_close(out, live)
    with pytest.raises(ValueError):
        FactMemory.update(live.expand(2, 1, 2), empty, torch.ones(2, 1, 5), state)


def test_empty_reserve_matches_live_model_and_reset():
    torch.manual_seed(7)
    model = Dialogue(16, [2, 3], 8)
    memory = FactMemory(8)
    tokens = torch.randint(0, 16, (2, 2, 4))
    scores, state = memory.step(model, tokens)
    torch.testing.assert_close(scores, model.step(tokens)[0])
    memory.step(model, tokens.flip(0), state)
    torch.testing.assert_close(memory.step(model, tokens)[0], scores)
    with pytest.raises(ValueError):
        memory.step(model, tokens[:1], state)


@torch.no_grad()
def test_step_recalls_an_accepted_slot_after_a_blank():
    torch.manual_seed(29)
    model = Dialogue(16, [2], 8)
    memory = FactMemory(8)
    first, second = torch.randint(0, 16, (2, 1, 2, 4))
    # Separate two real model readouts so the second one is classified as empty.
    x = model.encode(torch.stack((first, second), 1))
    a, b = model.norm(model.core(x))[0, :, 0]
    model.head.weight[0].zero_()
    model.head.weight[1].copy_(a - b)
    model.head.bias[0].zero_()
    model.head.bias[1].copy_(-((a + b) / 2) @ (a - b))
    memory.net[-1].weight.zero_()
    memory.net[-1].bias.copy_(torch.tensor([0., 8., 0., 0., 0.]))
    initial, state = memory.step(model, first)
    assert initial.argmax(-1).item() == 1
    assert model.step(second, state[0])[0].argmax(-1).item() == 0
    recalled, _ = memory.step(model, second, state)
    torch.testing.assert_close(recalled, initial)
