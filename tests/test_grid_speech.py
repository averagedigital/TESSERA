import pytest
import torch

from loops.grid_speech import GridSpeech


def test_online_matches_batch_without_growing_history():
    torch.manual_seed(29)
    model = GridSpeech().eval()
    video = torch.randint(256, (2, 12, 6, 32, 32), dtype=torch.uint8)
    audio = torch.randint(-32768, 32768, (2, 12, 3528), dtype=torch.int16)
    state = None
    for i in range(12):
        logits, state = model.step(video[:, i], audio[:, i], state)
        if i == 0:
            initial_shapes = [t.shape for t in state[1:]]
        assert [t.shape for t in state[1:]] == initial_shapes
        assert all(not t.requires_grad for t in state[1:])
    full = model(video, audio)
    torch.testing.assert_close(logits, full, atol=2e-6, rtol=1e-5)
    assert full.shape == (2, 6, 25)
    for word, size in enumerate((4, 4, 4, 25, 10, 4)):
        assert full[:, word, :size].isfinite().all()
        assert (full[:, word, size:] < -1000).all()
    full.sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    with pytest.raises(ValueError):
        model.step(video[:, 0], audio[:, 0], state)


def test_alignment_and_pcm_format():
    m = GridSpeech()
    v = torch.zeros(2, 6, 32, 32, dtype=torch.uint8)
    a = torch.zeros(2, 3528, dtype=torch.int16)
    for x, y in ((v, a[:1]), (v, a.float()), (v.float(), a), (v[:, :5], a), (v, a[:, :-1])):
        with pytest.raises(ValueError):
            m.step(x, y)
    with pytest.raises(ValueError):
        m(v[:, None], a[:, None])
    _, state = m.step(v, a)
    with pytest.raises(ValueError):
        m.step(v[:1], a[:1], state)


def test_invalid_state_cannot_broadcast_across_clips():
    m = GridSpeech()
    v = torch.zeros(2, 6, 32, 32, dtype=torch.uint8)
    a = torch.zeros(2, 3528, dtype=torch.int16)
    _, state = m.step(v, a)
    with pytest.raises(ValueError):
        m.step(v, a, (0, *state[1:]))
    with pytest.raises(ValueError):
        m.step(v, a, (*state[:-1], state[-1][:1]))
    with pytest.raises(ValueError):
        m.step(v, torch.tensor(1, dtype=torch.int16))


def test_equal_large_pool_scores_preserve_uniform_average():
    torch.manual_seed(41)
    model = GridSpeech().eval()
    with torch.no_grad():
        model.pool.weight.zero_()
        model.pool.bias.fill_(1e8)
    v = torch.randint(256, (1, 12, 6, 32, 32), dtype=torch.uint8)
    a = torch.randint(-32768, 32768, (1, 12, 3528), dtype=torch.int16)
    state = None
    for i in range(12):
        logits, state = model.step(v[:, i], a[:, i], state)
    torch.testing.assert_close(logits, model(v, a), atol=2e-6, rtol=1e-5)


def test_aligned_video_reader_roundtrip_and_weight_isolation():
    torch.manual_seed(17)
    model = GridSpeech(aligned=True).eval()
    video = torch.randint(256, (2, 12, 6, 32, 32), dtype=torch.uint8)
    audio = torch.zeros(2, 12, 3528, dtype=torch.int16)
    logits = model.video_only(video)
    assert logits.shape == (2, 6, 25) and logits.isfinite().all()
    assert not torch.equal(logits[0], logits[1])
    for i, size in enumerate(model.sizes):
        assert (logits[:, i, size:] < -1000).all()
    restored = GridSpeech(aligned=True).eval()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored.video_only(video), logits)

    av = GridSpeech()
    with pytest.raises(RuntimeError):
        av.load_state_dict(model.state_dict())
    with pytest.raises(RuntimeError):
        model.load_state_dict(av.state_dict())
    with pytest.raises(ValueError):
        av.video_only(video)
    with pytest.raises(ValueError):
        model(video, audio)
    with pytest.raises(ValueError):
        model.step(video[:, 0], audio[:, 0])


def test_aligned_video_rejects_malformed_clips():
    model = GridSpeech(aligned=True)
    clip = torch.zeros(1, 12, 6, 32, 32, dtype=torch.uint8)
    for invalid in (clip.float(), clip[:0], clip[:, :-1], clip[:, :, :5], clip[..., :-1], clip[0]):
        with pytest.raises(ValueError):
            model.video_only(invalid)


def test_adaptive_whole_clip_stops_independently():
    torch.manual_seed(41)
    model = GridSpeech().eval()
    v = torch.randint(256, (4, 12, 6, 32, 32), dtype=torch.uint8)
    a = torch.randint(-32768, 32768, (4, 12, 3528), dtype=torch.int16)
    first, shallow = model.adaptive(v, a, cutoff=0.)
    full, deep = model.adaptive(v, a, cutoff=1.)
    assert shallow.eq(1).all() and deep.eq(2).all()
    torch.testing.assert_close(full, model(v, a))
    assert not torch.equal(first, full)
    confidence = first.softmax(-1).amax(-1).amin(-1)
    threshold = confidence.sort().values[2].item()
    logits, rounds = model.adaptive(v, a, cutoff=threshold)
    assert rounds.tolist().count(1) == 2
    assert torch.equal(rounds.eq(1), confidence >= threshold)
    torch.testing.assert_close(logits, torch.where(rounds[:, None, None] == 1, first, full))
    for cutoff in (-.01, 1.01, float("nan"), True):
        with pytest.raises(ValueError):
            model.adaptive(v, a, cutoff=cutoff)
