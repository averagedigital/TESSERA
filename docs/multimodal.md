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
