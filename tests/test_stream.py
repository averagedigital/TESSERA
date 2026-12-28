import pytest
import torch

from baseline.stream import Stream


def tracker(cutoff=.03):
    torch.manual_seed(41)
    return Stream({"west": 2, "north": 3}, ("area", "price"),
                  [{"": 0, "west": 1, "north": 2}, {"": 0, "cheap": 1}], 8,
                  cutoff=cutoff).eval()


def test_stream_keeps_existing_predictions_across_checkpoint(tmp_path):
    model = tracker()
    path = tmp_path / "model.pt"
    model.save(path)
    restored = Stream.load(path)
    assert restored.fields == model.fields and restored.values == model.values
    assert not restored.training
    state = ref = None
    for tokens in torch.randint(0, 4, (7, 3, 2, 5)):
        scores, ref = model.memory.step(model.dialogue, tokens, ref)
        out = restored.step(tokens, state)
        state = out.state
        torch.testing.assert_close(out.logits, scores)
        assert out.rounds.tolist() == [2] * 3
        assert out.actions.shape == (3, 2, 5)
    assert torch.equal(restored.step(tokens).logits, model.step(tokens).logits)


def test_same_event_path_and_invalid_inputs():
    model = tracker(None)
    tokens = model.tokens("NORTH!", "west")
    assert tokens.tolist() == [[[3, 1], [2, 0]]]
    event = model.dialogue.encode(tokens[:, None])[:, 0]
    torch.testing.assert_close(model.step(tokens).logits, model.observe(event).logits)
    with pytest.raises(ValueError):
        model.observe(event[:, :1])
    with pytest.raises(ValueError):
        model.step(tokens, adaptive=True)
    with pytest.raises(ValueError):
        model.listen(torch.zeros(1, 96, 72))


def test_untrusted_or_conflicting_read_needs_second_round():
    model = tracker()
    tokens = model.tokens("", "west")
    with torch.no_grad():
        model.control[-1].weight.zero_()
        model.control[-1].bias.copy_(torch.tensor([0., -12.]))
    initial = model.step(tokens, adaptive=True)
    assert initial.rounds.item() == 1
    assert not initial.valid.any()
    with torch.no_grad():
        model.control[-1].bias[1] = 12.
    assert model.step(tokens, adaptive=True).rounds.item() == 2
    assert model.step(tokens).rounds.item() == 2


def test_reject_incomplete_or_incompatible_bundle(tmp_path):
    path = tmp_path / "broken.pt"
    tracker().save(path)
    data = torch.load(path, weights_only=True)
    data["values"][0]["west"] = 2
    torch.save(data, path)
    with pytest.raises(ValueError):
        Stream.load(path)
    tracker().save(path)
    data = torch.load(path, weights_only=True)
    del data["state"]["memory.net.0.weight"]
    torch.save(data, path)
    with pytest.raises(RuntimeError):
        Stream.load(path)


def test_audio_uses_same_state_and_checkpoint(tmp_path):
    model = Stream({"north": 2}, ("a", "b", "c"), [{"": 0, "x": 1}] * 3,
                   32, cutoff=None, audio=True).eval()
    samples = torch.randn(2, 96, 72)
    path = tmp_path / "audio.pt"
    model.save(path)
    restored = Stream.load(path)
    out = restored.listen(samples)
    event = model.audio(samples)
    reference = model.observe(event)
    tokens = torch.randint(0, 3, (2, 2, 3))
    torch.testing.assert_close(restored.step(tokens, out.state).logits,
                               model.step(tokens, reference.state).logits)
    with pytest.raises(ValueError):
        restored.listen(samples[:, :, :-1])


def test_missing_modality_flag_is_not_a_text_profile(tmp_path):
    path = tmp_path / "incomplete.pt"
    tracker().save(path)
    bundle = torch.load(path, weights_only=True)
    del bundle["audio"]
    torch.save(bundle, path)
    with pytest.raises(ValueError, match="audio"):
        Stream.load(path)


@torch.no_grad()
def test_conflicting_prior_forces_second_round_even_when_risk_is_low():
    model = tracker()
    model.control[-1].weight.zero_()
    model.control[-1].bias.copy_(torch.tensor([0., -12.]))
    tokens = model.tokens("", "north")
    initial = model.step(tokens)
    history, reserve = initial.state
    event = model.dialogue.encode(tokens[:, None])[:, 0]
    core = model.dialogue.core
    first, _ = core.read(core.update(event, history),
                         lambda h, x: torch.ones(1, dtype=torch.bool))
    saved = -first
    head = model.dialogue.head
    head.weight.zero_()
    head.bias.zero_()
    head.weight[1].copy_(first[0, 0])
    head.weight[2].copy_(-first[0, 0])
    head.bias[0] = -100.
    valid = torch.tensor([[True, False]])
    state = history, (saved, valid, *reserve[2:])
    out = model.step(tokens, state, adaptive=True)
    assert out.conflict.tolist() == [[True, False]]
    assert out.rounds.item() == 2
    assert out.trust.tolist() == [[.5, 0.]]


@torch.no_grad()
def test_adaptive_read_can_challenge_a_lock_without_erasing_it():
    model = tracker()
    tokens = model.tokens("", "west")
    history, reserve = model.step(tokens).state
    event = model.dialogue.encode(tokens[:, None])[:, 0]
    live, _ = model.dialogue.core.step(event, history)
    model.dialogue.head.weight.zero_()
    model.dialogue.head.bias.zero_()
    model.dialogue.head.weight[1].copy_(live[0, 0])
    model.dialogue.head.weight[2].copy_(-live[0, 0])
    model.memory.net[-1].weight.zero_()
    model.memory.net[-1].bias.copy_(torch.tensor([0., 10., 0., 0., 0.]))
    valid = torch.tensor([[True, False]])
    state = history, (-live, valid, valid, valid)
    assert model.step(tokens, state).logits[0, 0].argmax().item() == 2
    revised = model.step(tokens, state, adaptive=True)
    assert revised.logits[0, 0].argmax().item() == 1
    assert torch.equal(revised.state[1][0][:, 0], -live[:, 0])


def test_evidence_masks_missing_facts_and_uses_other_fields():
    from baseline.stream import evidence

    p = torch.tensor([[[.1, .9], [.8, .2]]])
    a = torch.tensor([[[.9, .1, 0., 0., 0.], [.1, 0., .9, 0., 0.]]])
    saved = torch.tensor([[[.8, .2], [.1, .9]]])
    valid = torch.tensor([[False, True]])
    x = evidence(p, a, saved, valid)
    assert torch.equal(x, evidence(p, a, saved.masked_fill(~valid[..., None], 0), valid))
    assert not torch.equal(x, evidence(p, a, saved.flip(-1), valid))
    other = a.clone()
    other[:, 1] = a[:, 0]
    assert not torch.equal(x[:, 0], evidence(p, other, saved, valid)[:, 0])
    torch.testing.assert_close(x.flip(1), evidence(p.flip(1), a.flip(1), saved.flip(1), valid.flip(1)))


@torch.no_grad()
def test_consolidation_requires_both_evidence_and_detected_revision(tmp_path):
    torch.manual_seed(41)
    model = Stream({"west": 2}, ("area", "price"), [{"": 0, "x": 1, "y": 2}] * 2,
                   8, cutoff=.03, consolidate=True).eval()
    tokens = model.tokens("", "west")
    history, _ = model.step(tokens).state
    event = model.dialogue.encode(tokens[:, None])[:, 0]
    live, _ = model.dialogue.core.step(event, history)
    model.dialogue.head.weight.zero_()
    model.dialogue.head.bias.zero_()
    model.dialogue.head.weight[1].copy_(live[0, 0])
    model.dialogue.head.weight[2].copy_(-live[0, 0])
    model.memory.net[-1].weight.zero_()
    model.memory.net[-1].bias.copy_(torch.tensor([0., 10., 0., 0., 0.]))
    valid = torch.tensor([[True, False]])
    state = history, (-live, valid, valid, valid)
    detector = model.revision[-1]
    detector.weight.zero_()
    detector.bias.fill_(-10.)
    temporary = model.step(tokens, state, adaptive=True)
    assert torch.equal(temporary.state[1][0][:, 0], -live[:, 0])
    detector.bias.fill_(10.)
    path = tmp_path / "consolidated.pt"
    model.save(path)
    restored = Stream.load(path)
    durable = restored.step(tokens, state, adaptive=True)
    torch.testing.assert_close(temporary.logits, durable.logits)
    torch.testing.assert_close(durable.state[1][0][:, 0], live[:, 0])
    restored.memory.net[-1].bias.copy_(torch.tensor([10., 0., 0., 0., 0.]))
    assert restored.step(tokens, durable.state, adaptive=True).logits[0, 0].argmax() == 1
    assert restored.step(tokens, temporary.state, adaptive=True).logits[0, 0].argmax() == 2
    with pytest.raises(ValueError, match="tokens"):
        restored.observe(event, state, adaptive=True)

    # A previously unlocked reserve must acquire protection on consolidation.
    unlocked = history, (-live, valid, torch.zeros_like(valid), valid)
    restored.memory.net[-1].bias.copy_(torch.tensor([5., 5., 0., 0., 0.]))
    promoted = restored.step(tokens, unlocked, adaptive=True)
    assert promoted.state[1][2][0, 0]
    assert not unlocked[1][2].any()
