# TESSERA Joint

The pre-production baseline uses the adaptive checkpoint with 7,367,019
parameters and seed 17. Its SHA-256 digest is
`448cf594926f502b41c23cceb6ae0163a771ae4af614d71f3111b8523c657065`.
The [benchmark tables](../baseline/benchmarks.md#tessera-joint) distinguish
this checkpoint from the three-seed averages.

One PyTorch checkpoint shares a Situation and Exchange core across
five task families and four numerical operations. The task is selected by
the caller. Each input sequence starts with empty state. The adaptive
checkpoint uses a learned stopping rule after the first round and can run a
second round. The fixed checkpoint always runs two rounds. Neither selects tasks automatically
or generates free-form text.

Install PyTorch from `requirements.txt` and supply a local
`tessera-joint-adaptive-1` or `tessera-joint-1` checkpoint. Weights are excluded from Git.

```python
import torch
from loops.joint import Joint

model = Joint.load("joint.pt")
with torch.inference_mode():
    pair = model.tokens("", "I need a cheap hotel in the west.")
    indices = model.dialogue(pair)[0, 0].argmax(-1)
    for field, mapping, index in zip(model.fields, model.values, indices):
        print(field, {i: word for word, i in mapping.items()}[int(index)])
```

All inputs must use the model device. Floating inputs use float32 by default.

- `dialogue` accepts a single pair or padded token IDs shaped
  `[batch, turns, 2, length]`. Pad with zero. Each pair contains the previous
  system message followed by the user message. For streaming use
  `logits, depth, state = model.turn(pair, state)`, starting with `state=None`.
  Keep each conversation state separate. The eight fields have fixed
  vocabularies. Use `tokens` for one pair, with at most 108 tokens per message.
- `next_words` expects word IDs for consecutive messages. Use
  `forecast_tokens(previous, current)` for a single pair. Concatenate pairs
  on dimension 1 for history. Index `model.vocabulary` with the highest
  scoring output to obtain a predicted word in the next message.
- `meeting()` creates a 128-turn buffer. Use `memory.append(speaker, text)`
  followed by `memory.rank(model, question)`. The first index is learned.
  Additional indices use lexical overlap. For scores only, call
  `model(memory.features(question)[None])` on CPU.
- `answer(image, question)` returns no/yes logits. Supply pooled 768-dimensional
  DINOv3 ConvNeXt-Tiny features and 24 integer IDs per question. Lowercase,
  split with `\w+`, encode each UTF-8 word as `1 + crc32(word) % 32767`,
  truncate to 24 and pad with zero.
- `speech(video, audio)` expects synchronized GRID features shaped
  `[batch, windows, 12, 256]` and `[batch, windows, 12, 96]`. Either input
  may be absent. Use the last of six windows to classify command, color and
  adverb. Each window uses twelve 25 fps grayscale crops of 16 by 16 pixels
  in [0, 1], relative to the first crop. For each frame, split 44.1 kHz mono
  audio into three 588-sample blocks, apply a periodic Hann window and average
  the magnitudes of the first 96 real FFT bins across blocks. Apply
  `log1p(100 * magnitude)`. The three ordered output vocabularies are
  `BIN LAY PLACE SET`, `BLUE GREEN RED WHITE` and `AGAIN NOW PLEASE SOON`.
- `calculate(a, b)` takes two batches of ten probabilities in digit order,
  supplied by an external digit recognizer. Columns predict sum, directed
  difference, maximum and absolute difference. Use `.round()` for evaluation.
  The outputs are learned estimates and may be incorrect or out of range.
