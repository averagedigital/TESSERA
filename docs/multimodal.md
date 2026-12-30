# Experimental multimodal reader

[Multimodal](../loops/multimodal.py) extends [Unified](unified.md) with
task-specific input projections and parallel readouts. All paths use
the same Situation and Exchange weights. Each task starts with its own
sequence state. The model accepts synchronized video and audio together,
or an image feature and a text question together. There is no four-way
synchronized input or open-ended text decoder.

Load a trusted checkpoint with `Multimodal.load(path)`. Keep input tensors
on the same device as the model. The checkpoint stores training means,
scales, field dictionaries and the forecast vocabulary. Image extraction
and media decoding are external. Only use dialogue sessions with weights
trained for the memory and stopping policies.

## GRID

`model.speech(video, audio)` returns logits of shape
`[batch, chunks, 3, 4]`. Pass at least one channel. Use the last chunk
for predictions. The three fields in class order are

- command — BIN, LAY, PLACE, SET
- colour — BLUE, GREEN, RED, WHITE
- adverb — AGAIN, NOW, PLEASE, SOON

At 25 fps resize grayscale frames to 32 by 24, crop rows 6–21 and
columns 8–23, divide by 255, flatten, and subtract the first frame of each 12-frame
chunk in floating point. Supply `[batch, chunks, 12, 256]`. For each frame
use 1,764 aligned mono samples at 44.1 kHz (average signed 16-bit channels and divide by 32,768). Split into three windows of
588, multiply by a periodic Hann window and take the first 96 real FFT
magnitudes. Apply `log1p(100 * mean_magnitude)` after averaging the three
windows. Supply `[batch, chunks, 12, 96]`.

## GQA

`model.answer(image, question)` returns two logits in no/yes order. Use
unnormalized pooled DINOv3 ConvNeXt Tiny features of shape `[batch, 768]`
and integer token IDs of shape `[batch, 24]`. Follow
[image extraction](../loops/real_operators.py) and take the first 24 IDs
from [tokens](../loops/domains.py). Do not apply dataset standardization
before inference.

## Next utterance

`model.next_words(tokens)` yields occurrence logits over
`model.vocabulary` at each turn. The training input is
`[batch, turns, 2, 48]`. Pair the preceding and current utterance, using an
empty preceding utterance initially. Case-fold, take the first 48 matches
of Python `r"\w+"`, map through `model.stream.vocab`, use 1 for unknown
words and pad with 0. Dialogue tracking has a separate punctuation policy.
This head predicts a set of words, without ordering them.

## Six-word GRID clips

[GridSpeech](../loops/grid_speech.py) is a separate experimental Situation
reader with its own weights. Load a matching state dictionary with
`model = GridSpeech().eval()` and
`model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))`.
Use float32 model weights.

Supply twelve synchronized chunks. Each contains six grayscale frames
at 25 fps (resize to 64 by 48, crop rows 12–43 and columns 16–47)
and 3,528 mono samples at 14.7 kHz. Starting with stereo signed 16-bit
PCM at 44.1 kHz, average the channels in float32, average consecutive
triples, then round to signed 16-bit.

- For one clip batch call `model(video, audio)` with uint8
  `[batch, 12, 6, 32, 32]` and int16 `[batch, 12, 3528]`.
- For incremental inference start with `state = None` and call
  `logits, state = model.step(video[:, i], audio[:, i], state)` in order.
  Keep batch order fixed and reset after chunk twelve. Intermediate
  predictions are provisional. Both inputs are required.

The result has shape `[batch, 6, 25]`. Take argmax on the last axis.
Fields in order are command, colour, preposition (AT, BY, IN, WITH),
letter (A–Z excluding W), digit (EIGHT, FIVE, FOUR, NINE, ONE, SEVEN,
SIX, THREE, TWO, ZERO) and adverb. Command, colour and adverb use the
class order listed above. Scores beyond each vocabulary are masked.

### Aligned video-only clips

Use `model = GridSpeech(aligned=True).eval()` with a matching video-only
state dictionary and call `model.video_only(video)` on complete clips.
The crop format and six output fields are unchanged. This encoder was
trained to match hidden states from paired speech and uses the audio
slot in the frozen core. It requires no waveform at inference.
The aligned reader and the synchronized reader have different weights.
Keep strict checkpoint loading enabled. Incremental inference is available
only for the synchronized reader.

### Adaptive depth on complete synchronized clips

Call `logits, rounds = model.adaptive(video, audio, cutoff=threshold)`
with a threshold in [0, 1] calibrated on separate validation clips for
the loaded weights. Each clip stops after one Exchange round when every
word's highest softmax probability meets the threshold. Only remaining
clips enter round two. This decision needs the entire clip. Streaming
`step` keeps two rounds. Fewer rounds do not guarantee lower latency.

## TESSERA-1 Alpha

[Alpha](../loops/alpha.py) extends the multimodal reader with a six-word
GRID command and single-word corrections. It uses one Situation core and
one checkpoint. Dialogue and command state are separate. A dialogue turn
does not edit a command. This is a fixed English vocabulary and field
query interface. It cannot describe arbitrary videos or generate free text.

With a trusted Alpha checkpoint, FFmpeg and ffprobe on PATH, run
`python -m loops.alpha_cli` with the checkpoint path as the first argument.
Use `--device cuda` for GPU inference. Supply a local synchronized GRID
clip in the format described above. For example, with a clip named
`sample.mpg` in the current directory, enter these lines in order.

```text
clip sample.mpg
ask colour
correct green
clear
ask colour
ask
turn I need a hotel in the north
reset
quit
```

A clip replaces all six command fields. A correction supplies one word
from the GRID vocabulary. The model predicts which field to overwrite.
Use `ask` for all six words or specify command, colour, preposition,
letter, digit or adverb. Use `turn SYSTEM | USER` to include the preceding
system utterance. This returns predicted nonempty dialogue fields.
`clear` discards dialogue episodes, raw text and pending lexical predictions.
The dialogue state and command vectors survive. `reset` starts a new session.
No session data is written to the checkpoint.

In Python use `model = Alpha.load(path)` and `session = model.start()`.
Call `session.clip(video, audio)` with a batch of one, then
`session.correct("green")`, `session.clear_buffer()` and `session.ask("colour")`.
Clip inputs are discarded after encoding. Each command retains six vectors
of 256 floats. The underlying reader also supports `answer`, `next_words`
and `speech` with the input contracts above. The three-word speech interface
uses different input features from the six-word clip interface.

### Direct speech updates

Run `python -m loops.alpha_cli --spoken CHECKPOINT` with SpokenAlpha weights.
After `clip PATH`, use `update make it green`, `listen request.flac`, then
`clear`, `reply` or `ask`. Both updates replace only the observed colour.
The text interface accepts a single colour or a short instruction such as
`change the colour to blue`. The English reply uses a fixed sentence frame.

Use `listen` only for a spoken request for blue, green, red or white.
Every accepted recording overwrites the colour, even if the request is
unrelated or misunderstood. There is no transcription or intent check.
FFmpeg converts the first audio track to mono signed 16-bit PCM at 14700 Hz.
In Python pass that one-dimensional tensor (0.24–10 seconds) to
`SpokenAlpha.load(path).start()`'s `listen` method after observing a clip.

For a standard GRID command use `voice PATH` (2.88 or 3 seconds, first
2.88 seconds used). This path also works with original Alpha weights
without `--spoken`. Both paths write a latent vector before decoding words.

### Selective speech and text updates

Use `python -m loops.alpha_cli --intent CHECKPOINT` with IntentAlpha weights.
After observing a clip, try `update please make it green`, `listen five.wav`,
`reply digit` and `ask`. A declined update prints `unchanged`. The legacy
`voice` and `correct` commands still force updates.

The audio classifier distinguishes isolated English digits, requests for
a GRID colour and unrelated audio. It consumes PCM directly. A rejected
route or conflicting field prediction leaves all six vectors untouched.
The classifier can reject valid requests and can accept unrelated audio.
Training domains differ for digits and colours. Short digit recordings
from other sources may be misclassified.

Text updates accept English phrases containing one supported colour or
spelled-out digit. A word-based classifier scores the request, with guards
for ambiguous and negative input. This does not resolve general negation.
`reply FIELD` predicts four positions in parallel using a learned agreement
and copy plan. The field name and the value read from memory are the only
copy sources. It cannot generate unrestricted sentences.

## Beta next-clip forecasting

Beta predicts the next clip's visual and acoustic statistics and hashed word
counts. Video, waveform and transcript encoders train jointly. Four latent
slots persist across a video. A gated write carries Exchange results into
the next observation. The paired Transformer uses causal attention across
all slots up to the current clip.

Use Python 3.12, PyTorch, NumPy and PyAV. The MOSI media archive and
annotation CSV must match the hashes in [beta_raw.py](../loops/beta_raw.py).
Keep the original video split. For new output paths run

```sh
OMP_NUM_THREADS=1 python -c 'from loops.beta_data import prepare; prepare("mosi.zip","mosi.csv","targets.pt")'
OMP_NUM_THREADS=1 python -c 'from loops.beta_raw import prepare_raw; prepare_raw("mosi.zip","mosi.csv","targets.pt","raw.pt")'
python -m loops.beta_train raw.pt targets.pt forecasts
python -m loops.beta_train raw.pt targets.pt measured --observations
```

Training requires CUDA. Each directory receives separate checkpoints and
scores for both architectures. Lower mean squared error is better. The
three channels have equal weight after training-set normalization. The
optional measured condition also needs descriptors of every completed
clip during inference. It mixes the neural prediction, current observation,
running mean and training mean. Compare these conditions separately.

```python
import torch
from loops.beta import Beta

ck = torch.load("measured/beta-17.pt", map_location="cpu", weights_only=True)
model = Beta(transformer=ck["transformer"], observations=ck["observations"])
model.load_state_dict(ck["state"])
model.eval()
state = None
# Each item is a batch of completed clips with matching stream order.
for video, audio, text, current in clips:
    observed = (current - ck["mean"]) / ck["scale"]
    forecast, state, rounds = model.step(video, audio, text, state, observed=observed)
    forecast = forecast * ck["scale"] + ck["mean"]
```

Reset state between videos. Supply eight 24×24 grayscale frames (uint8),
16,000 sampled mono PCM values (int16) and 48 token IDs (int64) per clip.
The measurement concatenates 128 visual, 128 acoustic and 512 text features
in that order. Omit `observed` for raw-only weights. The default uses two
rounds. Set `cutoff` in [0, 1] to enable learned stopping. Streaming is
available on the recurrent model. These forecasts do not reconstruct media
or generate sentences.
