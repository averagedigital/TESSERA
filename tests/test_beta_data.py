import pytest
import torch

from loops.beta_data import streams


def folds():
    result = []
    for count, total in ((52, 1284), (10, 229), (31, 686)):
        videos = []
        for i in range(count):
            n = total // count + int(i < total % count)
            order = list(range(1, n + 1))
            text = torch.arange(1, n + 1).float()[:, None].expand(n, 512)
            videos.append((f"{count}-{i}", text, torch.full((n, 128), .25),
                           torch.full((n, 128), .75), order))
        result.append(videos)
    return result


def test_preserve_video_order_and_reorder_modalities(tmp_path):
    data = folds()
    path = tmp_path / "features.pt"
    torch.save(data, path)
    result = streams(path)
    for source, split in zip(data, result, strict=True):
        for (_, text, video, audio, _), (v, a, t) in zip(source, split, strict=True):
            for actual, expected in ((v, video), (a, audio), (t, text)):
                assert torch.equal(actual, expected)


@pytest.mark.parametrize("error", ["overlap", "gap", "duplicate", "nonfinite", "shape", "missing"])
def test_invalid_streams_are_not_silently_truncated(tmp_path, error):
    data = folds()
    key, t, v, a, ids = data[1][0]
    if error == "overlap":
        key = data[0][0][0]
    elif error == "gap":
        ids[-1] += 1
    elif error == "duplicate":
        ids[-1] = ids[-2]
    elif error == "nonfinite":
        v[0, 0] = float("nan")
    elif error == "shape":
        a = a[:-1]
    elif error == "missing":
        data.pop()
    data[1][0] = key, t, v, a, ids
    path = tmp_path / "features.pt"
    torch.save(data, path)
    with pytest.raises(ValueError):
        streams(path)


def test_targets_preserve_counts_and_temporal_statistics():
    from loops.beta_data import targets

    frames = torch.tensor([.25, .75])[:, None].expand(2, 64)
    text, video, audio = targets(frames, torch.ones(1024), "Test cat TEST.")
    assert text.sum() == 3 and text[129] == 2 and text[395] == 1
    torch.testing.assert_close(video[:64], torch.full((64,), .5))
    torch.testing.assert_close(video[64:], torch.full((64,), .25))
    assert audio.shape == (128,) and audio.isfinite().all() and audio[0] > 0
    assert audio[64:].abs().max() < 1e-6


def test_prepare_rejects_unknown_archive_before_creating_output(tmp_path):
    from loops.beta_data import prepare

    archive = tmp_path / "data.zip"
    archive.write_bytes(b"unexpected archive")
    output = tmp_path / "targets.pt"
    with pytest.raises(ValueError, match="hash"):
        prepare(archive, tmp_path / "metadata.csv", output)
    assert not output.exists()


def test_training_streams_require_a_complete_nine_clip_window(tmp_path):
    data = folds()
    first, second = data[0][:2]
    data[0][0] = (first[0], *(x[:8] for x in first[1:4]), first[-1][:8])
    longer = [torch.cat((x, y[8:])) for x, y in zip(second[1:4], first[1:4], strict=True)]
    data[0][1] = (second[0], *longer, list(range(1, len(longer[0]) + 1)))
    path = tmp_path / "short.pt"
    torch.save(data, path)
    with pytest.raises(ValueError):
        streams(path)
