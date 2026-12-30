"""Decode MOSI observations in the same clip order as the forecast targets."""
import csv
import hashlib
import io
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import torch


def sample(frames, wave):
    """Sample eight bin centres. Pad each short audio bin without time stretching."""
    if not len(frames) or not len(wave):
        raise ValueError("empty media channel")
    indices = torch.arange(1, 16, 2) * len(frames) // 16
    chunks = wave.new_zeros(8, 2000)
    for i, block in enumerate(wave.tensor_split(8)):
        start = max(0, (len(block) - 2000) // 2)
        chunks[i, :len(block)] = block[start:start + 2000]
    return frames[indices], chunks.flatten()


def tokens(text):
    words = re.findall(r"\w+", text.lower())[:48]
    ids = [int(hashlib.sha256(w.encode()).hexdigest()[:8], 16) % 4096 + 1 for w in words]
    return torch.tensor(ids + [0] * (48 - len(ids)), dtype=torch.long)


def _decode(raw, text, targets):
    import av
    import numpy as np

    video, audio = [], []
    with av.open(io.BytesIO(raw)) as media:
        if len(media.streams.video) != 1 or len(media.streams.audio) != 1:
            raise ValueError("expected one video and one audio stream")
        media.streams.video[0].codec_context.thread_count = 1
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        i = 0
        for frame in media.decode(video=0, audio=0):
            if isinstance(frame, av.VideoFrame):
                if targets is None or i % 5 == 0:
                    n = 24 if targets is None else 8
                    video.append(frame.reformat(width=n, height=n, format="gray").to_ndarray())
                i += 1
            elif targets is None:
                audio.extend(f.to_ndarray().flatten() for f in resampler.resample(frame))
            else:
                audio.append(frame.to_ndarray().mean(0))
        if targets is None:
            audio.extend(f.to_ndarray().flatten() for f in resampler.resample(None))
    if not video or not audio:
        raise ValueError("missing media channel")
    frames = torch.from_numpy(np.stack(video))
    wave = torch.from_numpy(np.concatenate(audio))
    if targets is not None:
        return targets(frames.flatten(1).float() / 255, wave.float(), text)
    return *sample(frames, wave), tokens(text)


def decoded(archive, csv_path, *, targets=None):
    """Iterate the pinned corpus with PyAV and NumPy installed."""
    for path, digest in (
        (archive, "f6e1e5865d7589eb961a3f9ea0372a54f9a19bf3f6ab270319c972ba32fade93"),
        (csv_path, "dec8b0affc5c7c923688040f091dddb61966afc729f54630ef91d3f51624b821"),
    ):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("unexpected MOSI input hash")
    with Path(csv_path).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    seen = {}
    with ZipFile(archive) as source, ThreadPoolExecutor(max_workers=6) as pool:
        def read(row, raw):
            return hashlib.sha256(raw).digest(), _decode(raw, row["text"], targets)

        raw_clips = (source.read(f"Raw/{r['video_id']}/{r['clip_id']}.mp4") for r in rows)
        for row, (digest, data) in zip(rows, pool.map(read, rows, raw_clips), strict=True):
            if seen.setdefault(digest, row["mode"]) != row["mode"]:
                raise ValueError("same clip in multiple folds")
            yield row["mode"], row["video_id"], int(row["clip_id"]), data


def grouped(rows):
    by_split = {name: {} for name in ("train", "valid", "test")}
    owners = {}
    for mode, key, cid, features in rows:
        if mode not in by_split or owners.setdefault(key, mode) != mode:
            raise ValueError("invalid or overlapping splits")
        by_split[mode].setdefault(key, []).append((cid, features))
    result = []
    for videos in by_split.values():
        parts = []
        for key, events in videos.items():
            ids, features = zip(*sorted(events, key=lambda event: event[0]))
            if list(ids) != list(range(ids[0], ids[0] + len(ids))):
                raise ValueError("duplicate or missing clip")
            parts.append((key, *(torch.stack(x) for x in zip(*features, strict=True)), list(ids)))
        result.append(parts)
    return result


def prepare_raw(archive, csv_path, reference, output):
    folds = torch.load(reference, weights_only=True, map_location="cpu")
    result = grouped(decoded(archive, csv_path))
    for parts, targets in zip(result, folds, strict=True):
        if [(r[0], r[-1]) for r in parts] != [(r[0], r[-1]) for r in targets]:
            raise ValueError("clip order does not match reference")
    with Path(output).open("xb") as f:
        torch.save(result, f)
