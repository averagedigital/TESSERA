"""Read local GRID clips and dialogue turns in a single Alpha session."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch


def decode(path):
    """Return twelve GRID chunks with the training crop and PCM normalization."""
    source = Path(path).resolve(strict=True)
    if not source.is_file():
        raise ValueError("expected a local video file")
    args = ["-v", "error", "-protocol_whitelist", "file"]
    try:
        probe = subprocess.check_output([
            "ffprobe", *args, "-read_intervals", "%+3.1", "-of", "json", "-show_entries",
            "stream=codec_type,sample_rate,channels:frame=media_type,best_effort_timestamp_time",
            str(source),
        ], stderr=subprocess.PIPE)
        info = json.loads(probe)
        audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
        if len(audio) != 1 or audio[0].get("sample_rate") != "44100" or audio[0].get("channels") != 2:
            raise ValueError("expected one stereo audio stream at 44100 Hz")
        pts = [f.get("best_effort_timestamp_time") for f in info["frames"] if f["media_type"] == "video"]
        if len(pts) < 72 or any(t is None or abs(float(t) - i / 25) >= .001
                                for i, t in enumerate(pts[:72])):
            raise ValueError("expected 72 consecutive video frames at 25 fps starting at zero")
        cmd = ["ffmpeg", "-nostdin", *args, "-xerror", "-t", "3.1", "-i", str(source)]
        frames = subprocess.check_output([
            *cmd, "-map", "0:v:0", "-frames:v", "72", "-fps_mode", "passthrough",
            "-vf", "scale=64:48:flags=bilinear,format=gray,crop=32:32:16:12", "-f", "rawvideo", "-",
        ], stderr=subprocess.PIPE)
        samples = subprocess.check_output([
            *cmd, "-map", "0:a:0", "-af", "atrim=end_sample=127008", "-f", "s16le", "-",
        ], stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        raise ValueError("could not decode the local clip") from exc
    if len(frames) != 72 * 32 * 32 or len(samples) != 127008 * 4:
        raise ValueError("incomplete GRID clip")
    video = torch.frombuffer(bytearray(frames), dtype=torch.uint8).view(1, 12, 6, 32, 32)
    pcm = torch.frombuffer(bytearray(samples), dtype=torch.int16).float().view(1, 12, 3528, 3, 2)
    return video, pcm.mean(-1).mean(-1).round().short()


def decode_voice(path):
    source = Path(path).resolve(strict=True)
    if not source.is_file():
        raise ValueError("expected a local recording")
    try:
        pcm = subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
            "-xerror", "-i", str(source), "-map", "0:a:0", "-t", "10.1",
            "-ac", "1", "-ar", "14700", "-f", "s16le", "-",
        ], stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        raise ValueError("could not decode the recording") from exc
    if not 7056 <= len(pcm) <= 294000:
        raise ValueError("expected 0.24 to 10 seconds of speech")
    return torch.frombuffer(bytearray(pcm), dtype=torch.int16)


def describe_update(session, field):
    if field is False:
        return "unchanged"
    return session.reply() if field is None else session.reply(field)


@torch.inference_mode()
def run(model, lines, device):
    from loops.intent import IntentConversation

    session = model.start()
    interactive = lines is sys.stdin and sys.stdin.isatty()
    for line in lines:
        if not line.strip():
            continue
        command, *args = line.split(maxsplit=1)
        arg = args[0].strip() if args else ""
        try:
            if command == "clip" and arg:
                session.clip(*(tensor.to(device) for tensor in decode(arg)))
                result = session.ask()
            elif command == "correct" and arg.isascii() and arg.isalpha():
                session.correct(arg)
                result = session.ask()
            elif command == "update" and arg:
                result = describe_update(session, session.update(arg))
            elif command == "voice" and arg:
                pcm = decode_voice(arg)
                if pcm.numel() not in (42336, 44100):
                    raise ValueError("voice expects a 2.88 or 3 second GRID recording")
                session.voice(pcm[:42336].reshape(1, 12, 3528).to(device))
                del pcm
                result = session.reply()
            elif command == "listen" and arg and hasattr(session, "listen"):
                result = describe_update(session, session.listen(decode_voice(arg).to(device)))
            elif command == "reply" and arg and isinstance(session, IntentConversation):
                result = session.reply(arg)
            elif command == "reply" and not arg:
                result = session.reply()
            elif command == "ask" and len(arg.split()) <= 1:
                result = session.ask(arg or None)
            elif command == "turn" and arg:
                previous, _, user = arg.rpartition("|")
                if not user.strip():
                    raise ValueError("missing user text")
                result = json.dumps(session.turn(user.strip(), previous=previous.strip()))
            elif command == "clear" and not arg:
                session.clear_buffer()
                result = "ok"
            elif command == "reset" and not arg:
                session = model.start()
                result = "ok"
            elif command == "quit" and not arg:
                break
            else:
                raise ValueError("invalid command or arguments, see --help")
            print(result, flush=True)
        except (ValueError, OSError) as exc:
            if not interactive:
                raise
            print(exc, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Send one command per line. Use clip PATH, correct WORD, ask [FIELD], "
        "update TEXT, voice GRID_AUDIO, listen REQUEST_AUDIO (--spoken or --intent), reply [FIELD], "
        "turn [SYSTEM |] USER, clear, reset or quit. Fields are command, colour, "
        "preposition, letter, digit and adverb. Clips require ffmpeg and ffprobe."))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--intent", action="store_true", help="load an IntentAlpha checkpoint")
    variants.add_argument("--spoken", action="store_true", help="load a SpokenAlpha checkpoint")
    args = parser.parse_args()
    from loops.alpha import Alpha, SpokenAlpha

    from loops.intent import IntentAlpha

    reader = IntentAlpha if args.intent else SpokenAlpha if args.spoken else Alpha
    try:
        model = reader.load(args.checkpoint).to(args.device).eval()
        run(model, sys.stdin, args.device)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
