import json
import shutil
import subprocess

import pytest
import torch

from loops.alpha_cli import decode, run


def media(tmp_path, *, fps=25, rate=44100, duration=3):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("requires ffmpeg and ffprobe")
    path = tmp_path / "clip with spaces.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        f"nullsrc=s=64x48:r={fps}:d={duration},format=gray,geq=lum=X+Y+N",
        "-f", "lavfi", "-i", f"aevalsrc=0.25|-0.125:s={rate}:d={duration}",
        "-c:v", "ffv1", "-c:a", "pcm_s16le", str(path),
    ], check=True)
    return path


def test_decode_crops_and_combines_channels(tmp_path):
    video, audio = decode(media(tmp_path))
    assert video.shape == (1, 12, 6, 32, 32) and video.dtype == torch.uint8
    assert (video[0, 0, 0, 0, 0], video[0, -1, -1, -1, -1]) == (28, 161)
    assert audio.shape == (1, 12, 3528) and audio.dtype == torch.int16
    assert audio.eq(2048).all()


@pytest.mark.parametrize("options", [{"duration": 2}, {"fps": 30}, {"rate": 48000}])
def test_decode_rejects_misaligned_streams(tmp_path, options):
    with pytest.raises(ValueError):
        decode(media(tmp_path, **options))


class Session:
    def __init__(self):
        self.word = "empty"

    def clip(self, video, audio):
        assert video.device.type == audio.device.type == "cpu"
        self.word = "red"

    def correct(self, word):
        self.word = word

    def clear_buffer(self):
        pass

    def ask(self, field=None):
        return f"{field or 'all'} {self.word}"

    def turn(self, user, previous=""):
        return {"user": user, "system": previous}


class Model:
    start = Session


def test_session_and_commands(tmp_path, capsys):
    run(Model(), [f"clip {media(tmp_path)}", "correct green", "clear", "ask colour",
                  "turn Which area? | North please", "reset", "ask", "quit", "invalid"], "cpu")
    lines = capsys.readouterr().out.splitlines()
    assert lines[:4] == ["all red", "all green", "ok", "colour green"]
    assert json.loads(lines[4]) == {"system": "Which area?", "user": "North please"}
    assert lines[5:] == ["ok", "all empty"]


@pytest.mark.parametrize("line", ["clip", "turn", "turn prev |", "correct blue red",
                                   "clear extra", "ask extra field", "unknown", "quit now"])
def test_invalid_command_fails_in_batch(line):
    with pytest.raises(ValueError):
        run(Model(), [line], "cpu")


def test_cli_releases_clip_before_next_command(tmp_path):
    import weakref

    references = []

    class Reader(Session):
        def clip(self, video, audio):
            references.extend((weakref.ref(video), weakref.ref(audio)))

    class Capture:
        start = Reader

    def commands():
        yield f"clip {media(tmp_path)}"
        assert len(references) == 2 and all(ref() is None for ref in references)
        yield "quit"

    run(Capture(), commands(), "cpu")
