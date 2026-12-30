# TESSERA Joint

## Baseline 0.0.1

[Weights and model card](https://huggingface.co/average23/TESSERA/tree/v0.0.1) · [Benchmark](../README.md#joint-001-vs-transformer)

The release pins one seed-17 checkpoint with 9,145,532 unique parameters.
The SHA-256 digest of `tessera-0.0.1.pt` is
`e6b1690de322c477c15f36454d086384e875ad8221297cbb6d50a33c67b77a77`.
Use Python 3.12 and PyTorch 2.9.1. From the repository root run

```sh
python -m pip install -r requirements.txt
curl -fL https://huggingface.co/average23/TESSERA/resolve/v0.0.1/tessera-0.0.1.pt -o tessera-0.0.1.pt
```

`Joint.load_baseline` checks the digest before loading on CPU. All modules
start in evaluation mode with gradients disabled. The six returned objects
are Joint, World, audiovisual sensors, the order head, statistics and Forecast.
The training teacher is absent. The released vocabulary reserves 1,701 IDs
previously keyed by strings with ten or more consecutive digits. Those
strings map to unknown tokens in raw text. Indexed inputs and all learned
tensors are unchanged.

### Recurrent computation

Each slot has width 128. Situation combines the current and previous inputs,
a learned concept representation and a GRU state. At time t, let h denote
local memory, x the current event and z the previous fusion state. The first
event omits the feedback term.

```text
source = h + (route(x) + feedback(layer_norm(z)))
first  = Exchange.step(source, source, 0)
early  = h + scale * (first - source)
halt   = linear(mean_slots(early)) >= 0
late   = h + scale * (Exchange.step(source, first, 1) - source)
```

Only continuing examples compute the second round. The fusion GRU receives
normalized memory, its slot mean and the normalized Exchange correction.
Its projected difference from the same GRU with empty history updates the
output. Its persistent state supplies feedback on the next event. The
feedback matrix was fitted on training states with a rank-six correction.
Inference uses the same matrix across tasks. `core.update` advances the
stream and `core.read` can preview a round without changing the state.

One PyTorch checkpoint shares a Situation and Exchange core across
five task families, four numerical operations and controlled recall. The task is selected by
the caller. Each input sequence starts with empty state. The adaptive
checkpoint uses a learned stopping rule after the first round and can run a
second round. The same projection of the current event enters Exchange
for every task. Only the Exchange correction is added to local memory.
A second GRU integrates the history of these interactions. The model
does not select tasks automatically or generate free-form text.

### Usage

```python
import torch
from loops.joint import Joint

model, world, sensors, order, stats, forecast = Joint.load_baseline("tessera-0.0.1.pt")
assert model.core is world.core is sensors.core is forecast.core
pair = model.tokens("", "I need a cheap hotel in the west.")
indices = model.dialogue(pair)[0, 0].argmax(-1)
for field, mapping, index in zip(model.fields, model.values, indices):
    print(field, {i: word for word, i in mapping.items()}[int(index)])
```

- `forecast(x)` accepts float32 maps shaped [batch, 4 + horizon, 2, 256].
  The first slot contains five flattened 16×16 observations followed by
  zeros. The second holds known command maps. The first prediction follows
  observation five. The output [batch, horizon, 4] gives x, y and changes
  in both coordinates. The motion encoder has separate weights from World.
- `forecast.relation(pairs)` takes finite sensor features [batch, 2, 128].
  Compare scores for the same first item. Higher means a closer match.
  Scores are uncalibrated. The readout uses the first slot after Exchange.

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

## Continuous arithmetic

`calculate_images(a, b)` accepts matching batches of normalized digit maps
shaped `[batch, 1, 24, 24]` in [0, 1]. Each operand is encoded separately.
The output columns estimate sum, directed difference, maximum and absolute
difference. Use `.round()` for digit evaluation. Estimates can be incorrect
or outside the expected range.

```python
from loops.joint import normalize_digits

def calculate_pair(model, left, right):
    with torch.inference_mode():
        return model.calculate_images(normalize_digits(left), normalize_digits(right))
```

Pass square float32 images shaped `[batch, 1, size, size]` with bright
strokes on a dark background to `normalize_digits`. The function uses
per-image intensity quantiles and spatial moments. Skip it for already
normalized inputs.

The default sensor pair is `("image", "image")`. For a visual operand
and a tactile operand, use `model.calculate_images(a, b, sensors=("image", "touch"))`.
Either order and two touch operands are supported. The touch encoder
expects a spatial contact map, not a raw GelSight frame. For the benchmark
maps, rotate the 24 × 24 grid of contact magnitudes by 90 degrees with
`grid.rot90(1, (-2, -1))` before applying `normalize_digits`.

## Pen and observation inputs

Version 2 includes a pen encoder. Pass float32 coordinates shaped
`[batch, 32, 2]` in [−1, 1] to `model.observations.pen_image(points)`.
Use a common scale for both axes, with y increasing downwards. Sample
32 equally spaced indices along the trace and avoid interpolation
across stroke boundaries. The encoder pools over points and returns
normalized maps ready for `calculate_images`.

For recall, `model.observations.encode(maps, sensor)` accepts normalized
24 × 24 maps in the same batch format as arithmetic. Use `"touch"` for
a contact map or `"image"` for a projected silhouette. These encoders
produce eight-dimensional vectors for demonstrations.

`model.recall(events)` accepts finite float32 inputs of shape
`[batch, time, 2, 8]` and predicts one eight-dimensional successor per
sequence. Both slots of the final shared state feed the decoder.
The example shows two demonstrated links and a query after four blank
steps. Use unit-length cues and successors. Zero denotes an empty slot.

```python
@torch.inference_mode()
def recall_pair(model, cue_a, value_a, cue_b, value_b, query):
    events = cue_a.new_zeros(len(cue_a), 9, 2, 8)
    events[:, 0, 0], events[:, 1, 1] = cue_a, value_a
    events[:, 2, 0], events[:, 3, 1] = cue_b, value_b
    events[:, -1, 0] = query
    return model.recall(events)
```

This interface was tested on controlled repeats. Querying a tactile
demonstration with a silhouette remains unreliable. Performance on
these episodes does not establish natural sequence forecasting.

## Extended readers

```python
joint, world, sensors, order, stats, forecast = Joint.load_baseline("tessera-0.0.1.pt")
assert joint.core is world.core is sensors.core is forecast.core
```

Keep the original file. `Joint.save` rejects extended models to avoid losing auxiliary weights.

- `sensors.encode(video, audio)` expects normalized GRID features with the
  same shapes as speech inputs. Use the Joint reader's video and audio
  means and scales before encoding. The output is shaped
  `[batch, time, 2, 128]`. Pass it to `joint.core` for adaptive depth or
  `sensors.rounds` for both fixed depths.
- `world(x, kind, hidden=None)` accepts normalized features shaped
  `[batch, time, 2, 256]` and an integer domain index per example
  (0 GRID, 1 text, 2 PushT, 3 Candy). The optional boolean mask has shape
  `[batch, time, 2]`. Domain embeddings belong to the input adapter.
- `order` maps two flattened 128-dimensional slot states to one logit.

## Earlier checkpoints

Joint Recurrent v2 (8,961,716 parameters) remains available through
`Joint.load_extended("recurrent-v2-17.pt")` for the five-element bundle or
`Joint.load` for the Joint interface. Its seed 17 SHA-256 digest is
`1a04eba03c3a632a46645db474dcfaf4ef826e0bde3eba0a9218b997a12c540f`.
See [earlier benchmarks](../baseline/benchmarks.md#joint-recurrent).

Joint Recurrent v1 (`tessera-joint-recurrent-1`, 8,716,012 parameters)
loads through either loader. It lacks the observation reader.
Its seed 17 digest is
`428baedfae172083d4e1f7c683a86201809d9346dc30518e85eb4894fcd77102`.

Joint Continuous (`tessera-joint-continuous-1`, 7,691,499 parameters)
uses the same image arithmetic interface. Its seed 17 SHA-256 digest is
`f3479748f786241cf6c3d7aef8d67bcf1f9c67354e19a67c47cc9a36b229023b`.

`Joint.load` also accepts `tessera-joint-adaptive-1` and `tessera-joint-1`.
Their `calculate(a, b)` inputs are batches of ten digit probabilities from
an external recognizer. Keep the earlier checkpoint for that interface.
Its adaptive seed 17 SHA-256 digest is
`448cf594926f502b41c23cceb6ae0163a771ae4af614d71f3111b8523c657065`.
The two arithmetic interfaces reject incompatible checkpoints.
