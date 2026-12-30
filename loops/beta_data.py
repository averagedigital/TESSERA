"""Chronological MOSI observations for parallel next-clip prediction."""
import hashlib
import re

import torch


def streams(path):
    """Load train, validation and test videos as (visual, acoustic, text) tensors."""
    return _validate(torch.load(path, weights_only=True, map_location="cpu"))


def _validate(folds):
    result = []
    seen = set()
    for parts, count, total in zip(folds, (52, 10, 31), (1284, 229, 686), strict=True):
        if len(parts) != count or sum(len(row[-1]) for row in parts) != total:
            raise ValueError("unexpected MOSI split size")
        videos = []
        for key, text, video, audio, order in parts:
            if not key or key in seen:
                raise ValueError("missing or repeated video ID")
            seen.add(key)
            n = len(order)
            if n < 9:
                raise ValueError("expected at least one nine-clip forecast window")
            if order != list(range(1, n + 1)):
                raise ValueError("expected consecutive clip IDs starting at one")
            for x, width in ((video, 128), (audio, 128), (text, 512)):
                if (x.dtype != torch.float32 or x.shape != (n, width)
                        or not x.isfinite().all() or not x.abs().sum(1).all()):
                    raise ValueError("invalid MOSI feature matrix")
            videos.append((video, audio, text))
        result.append(videos)
    return result


def targets(video, audio, text):
    """Fixed targets from 8×8 grayscale samples, native-rate audio and a transcript."""
    counts = torch.zeros(512)
    for word in re.findall(r"\w+", text.lower()):
        index = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % 512
        counts[index] += 1
    spectrum = torch.stft(audio, 512, hop_length=256, window=torch.hann_window(512),
                          return_complex=True).abs()
    bands = torch.nn.functional.adaptive_avg_pool1d(spectrum.T, 64).log1p()

    def moments(x):
        return torch.cat((x.mean(0), x.std(0, correction=0)))

    return counts, moments(video), moments(bands)


def prepare(archive, csv_path, output):
    """Build the fixed MOSI targets. Run with OMP_NUM_THREADS=1 for parallel decoding."""
    from loops.beta_raw import decoded, grouped

    folds = grouped(decoded(archive, csv_path, targets=targets))
    _validate(folds)
    with open(output, "xb") as f:
        torch.save(folds, f)
