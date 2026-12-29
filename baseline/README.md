# TESSERA baselines

[Benchmark tables](benchmarks.md) cover model size, streaming memory,
field replacement, multimodal recall and Transformer controls.

## Streaming model

[Stream](stream.py) is the inference entry point for state tracking.
One file contains the vocabulary, ordered fields, value IDs, encoders,
Situation, Exchange, FactMemory and the profile's control weights.
Checkpoints and input features are not included in the repository.

```python
from baseline.stream import Stream

model = Stream.load("dialogue.pt")
first = model.step(model.tokens("", "I need a hotel in the west"), adaptive=True)
next_turn = model.step(model.tokens("What price?", "Cheap, in the north"),
                       first.state, adaptive=True)
ids = next_turn.logits.argmax(-1)[0].tolist()
answer = {field: next(word for word, i in book.items() if i == index)
          for field, book, index in zip(model.fields, model.values, ids)}
```

Pass no state when starting a new dialogue. Keep the same batch order
throughout a stream. `model.save(path)` saves the model without active
conversations. The loader checks dimensions, IDs and masks. Preserve the
original field order and verify the file checksum before loading. Equal-size
field permutations cannot be inferred from the tensors.

- **Dialogue** uses eight fixed fields. Both sizes support two rounds by
  default. With `adaptive=True`, a learned controller estimates whether
  another round will change a prediction. A nonempty disagreement with the
  previous reserve forces the second round. The controller stops only when
  every field passes its risk threshold. During recall, a nonempty proposal
  with assignment plus replacement probability of at least 0.25 can change
  the answer for this turn without changing the saved fact.
- **Consolidation** is available in version 2 dialogue checkpoints.
  With `step(..., adaptive=True)`, a separate classifier reads the pooled
  system and user utterances. When a temporary answer conflicts with a
  recalled value and the field's revision score reaches 0.7, the model
  stores the proposed latent vector and protects it against ordinary
  assignments. The current answer is unchanged by that write. This mode
  requires tokens, so adaptive `observe` is unavailable for these weights.
  Fixed-depth inference and version 1 checkpoints keep the original policy.
- **GRID** uses three fields and two rounds. Call
  `spoken = model.listen(features)` on unstandardized GRID spectral features
  of shape `[batch, 96, 72]`. For a single example, follow with
  `model.step(model.tokens("", "blue"), spoken.state)`. Both inputs use
  the same recurrent state and reserve. The audio adapter is specific to
  GRID. The dialogue weights do not accept GRID features.
- **Encoded observations** enter through `model.observe(event, state)`,
  where `event` has shape `[batch, fields, width]` and must match the
  model's learned representation.

Each result includes parallel logits, updated state, actual rounds per
stream, action probabilities, previous reserve occupancy (`valid`) and
disagreement (`conflict`). Adaptive reads also return first-round
`trust`, the estimated probability that the previous fact remains correct.
Interpret it only where `valid` is true. The trust estimate is diagnostic.
The separate risk output controls depth. See [measurements and limitations](benchmarks.md#integrated-streaming-model).

## Streaming references

[Dialogue](dialogue.py) wraps [Situation](../loops/situation.py) for fixed
field vocabularies. Give `Dialogue(vocabulary, sizes)` the vocabulary size
including padding and a class count per field. Each call to
`scores, state = model.step(tokens, state)` takes integer tokens shaped
`[batch, 2, words]` for the previous system reply and current user message.
Pad with zero and start each conversation with `state=None`. The output is
`[batch, fields, max(sizes)]`. The default width is 384. Weights and token
dictionaries must match the training schema and are not bundled.

[FactMemory](facts.py) adds optional per-field storage to a matching frozen
Dialogue. Load a separately trained gate of the same width, then call
`scores, state = memory.step(model, tokens, state)` with a fresh `None`
per dialogue. Do not mix this state with `Dialogue.step` state. The gate
predicts unrelated, assignment, replacement, confirmation and clear from
the event and post-Exchange slots. It saves nonempty slots when combined
write probability reaches 0.85. A replacement at 0.70 locks that field
against ordinary writes until another replacement or a clear. Clearing
requires an empty read and clear probability above 0.50.

The live prediction takes precedence until it becomes empty. A stored slot
then supplies the readout until a new write or clear. The GRU history stays
separate. Reserve memory per stream is one vector and three Boolean flags
per field. This policy can retain stale facts when the gate misses a change.
See the [long-history tests](benchmarks.md#selective-fact-memory).

For correction fine-tuning, pass student logits, integer targets and frozen
starting-model logits to `baseline.dialogue.correction_loss`. Class zero
is empty, and -1 marks padding. The loss favors a newly assigned value over
its predecessor and distills the starting predictions at unchanged fields.
Only the student is needed at inference.

The [context pointer](../loops/context.py) is an experimental alternative
for single-token values. Fit `group_tokens` on tokenized training utterances.
Map each token ID to its representative, keeping zero for padding and
preserving IDs outside the groups. Pass that integer vector and the field
count to `ContextPointer`. Resolve the predicted actions against the original
token IDs with `model.resolve(tokens, model(tokens).argmax(-1))`. The output
fields remain predefined. Within one speaker turn, tokens in the same group
have equal scores and argmax takes the first occurrence. Fitting the grouping
matrix uses memory quadratic in the frequent vocabulary size.

[EpisodeBuffer](episodic.py) stores a bounded history for cosine retrieval.
Use `EpisodeBuffer(32, 64, 42, bits=4)` for 42 key/value pairs in 2,016 bytes
of packed payload. Call `append(key, value)` with vectors in [-1, 1] and
`lookup(query)` to retrieve a decoded value. Very small keys can quantize
to zero and are rejected.

## TESSERA-1

[One](one.py) shares a recurrent workspace across six classification tasks.
A task name chooses the input adapters and readout. A learned gate combines
synchronized GRID audio and video. GQA receives a pooled image feature and
a tokenized question. The recurrent operator block reads the input again,
selects links and active slots, and mixes eight learned sets of coefficients
over a shared wave basis. The separate numeric program bank below retains
its own demonstration interface.

### Data

Use Python 3.12 and the root PyTorch dependency. Prepare the five
[classification datasets](../loops/README.md#classification-across-domains) with
`loops.domains` under `runs/domains`. Keep the GRID archive and transcripts.
Prepare the [binary GQA shards](../loops/README.md#operators-on-continuous-evidence)
under **runs/domains/gqa** for this model. Use the first four training
shards and the first validation shard. Feature preparation requires the
DINOv3 ConvNeXt Tiny weights and access to the source datasets.

```sh
python -m pip install numpy pyarrow pillow av transformers
python -m loops.domains runs/domains numbers text image audio grid
python -c 'from pathlib import Path; from transfer.real import index_grid; index_grid(Path("runs/domains"))'
python -c 'from pathlib import Path; from loops.real_operators import prepare; prepare(Path("runs/domains/gqa"), "facebook/dinov3-convnext-tiny-pretrain-lvd1689m")'
```

[Data loading](../transfer/real.py) normalizes continuous inputs on the
training split. ESC-50 groups original recordings with folds 4 and 5
reserved for validation and test. GRID holds out speakers with ID modulo
five equal to 1 and 0 respectively. GQA splits by image hash and evaluates
on the source validation shard. Other tasks reserve every tenth training
row for validation and keep only one copy of identical inputs, giving the
held-out splits priority.

### Training and evaluation

Use CUDA and a fresh output directory for each command. Run sequentially
to limit host memory usage.

```sh
python -m transfer.one_train runs/one-joint joint
python -m transfer.one_train runs/one-scale scale
python -m transfer.one_train runs/one-capacity capacity
python -m transfer.one_train runs/one-continual continual
python -m transfer.one_train runs/one-full full
```

- `joint` compares fixed operator slots, dynamic split/merge slots, a gated
  GELU control, a shared Transformer and eight untied Transformer blocks.
  All use the same width and train on eight rounds. Evaluate up to 512
  records per task per split. Shared blocks also run for 128 rounds.
- `scale` checks resource use at approximately 1, 10, 50 and 100 million
  parameters for 120 updates of 16 examples. Untied widths differ to match
  parameter counts. Compute and learning rates vary with width.
- `capacity` trains the larger shared models and all parameter-matched
  untied models for 1,152 updates of 128 examples, using seed 17.
  Compare with the width-112 shared models from `joint`. The unanchored
  control starts from learned slots without the initial observation.
- `continual` freezes used input projections between tasks and compares
  training on the next task alone against replacing one update in four
  with rehearsal. It also fits individual task controls.
- `full` interleaves complete training passes for the operator and shared
  Transformer, using seed 17. It evaluates all held-out examples and
  separately scores GRID sentences absent from training. Compare channel
  swaps and operator interventions against the `matched` subset.
  Removing Transition links leaves the dense operator mixer available.

### Inference

Checkpoints contain network weights and architecture settings. The
`full` and `recorded` checkpoints also store training means and scales. For unnormalized
feature tensors use `model.normalize(task, xs)` before prediction. The
loader below already returns normalized features. The example runs on CPU.

```python
from baseline.one import restore
from transfer.real import load

model = restore("runs/one-full/operator-17.pt")
xs, labels, split = load("grid")
ids = (split == 2).nonzero().flatten()[:16]
answers, rounds = model.predict("grid", [x[ids] for x in xs], rounds=8)
```

Use `image`, `numbers`, `text`, `audio`, `grid` or `gqa`. GRID takes
video then audio and accepts `None` for one missing stream. Predictions
and one-based exit times have shape `[batch, heads]`. GRID has six word
heads. Other tasks have one. The final round forces an exit. The diagnostic
forward pass always runs the entire budget. Only `predict` removes finished
examples. Input extraction and DINOv3 are external.

### Recorded data and class programs

The `recorded` study trains new operator and looped checkpoints on CIFAR-10,
Covertype, AG News, ESC-50 and GRID. It skips GQA, whose questions are
generated from scene graphs. Prepare only the five classification datasets
and the GRID index above. Run on CUDA.

```sh
python -m transfer.one_train runs/recorded recorded
python -m transfer.one_program runs/programs runs/recorded/operator-17.pt runs/recorded/looped-17.pt --limit 1000000
```

[Program training](../transfer/one_program.py) freezes the workspace. Each
program uses a class probability and ten contributions to its logit from
the first pooled state. The training targets are later class scores and
class membership. Only the final execution state incurs prediction loss.
Discovery trains at widths 4–6 with 8, 16 or 24 examples. Shared uses a
12-wave basis, width 4 and 24 examples. Both evaluate at width 12 for up
to 11 program steps. A program step does not rerun the workspace.

Each task uses up to 8,192 training records. Each saved class program fits
12 positives and 12 negatives. Validation selects per-head stop thresholds
for both architectures and a program step and correction weight per task.
The limit caps each evaluation split per task. The dense intervention
disables reweighting and pruning at evaluation only.

```python
from baseline.program_one import restore

model, bank = restore("runs/programs/shared-17.pt")
# Supply a batch of extracted, unnormalized GRID feature tensors.
inputs = model.base.normalize("grid", [video, audio])
words = model.answer("grid", inputs, bank)
```

`answer` combines the saved correction with the adaptive readout.
`predict` on ProgramOne evaluates the program alone. No demonstrations
or labels are required at inference. The result contains class indices.

### Recurrent program writes

Fine-tune a recorded Discovery checkpoint on CUDA. Use a fresh output directory.

```sh
python -m transfer.latent_one runs/writes runs/programs/discovery-17.pt
```

[Training](../transfer/latent_one.py) reserves 12 training positives per
class and draws 12 negatives from the reserved pool. Queries exclude the
pool. Both arms update the adapters, workspace, Discovery solver and
readouts through eight rounds. Classification loss uses the final round.
Stop risk uses detached per-round errors. GRID retains its alignment loss.

Each class program reads the current probability and two groups of logit
contributions. Both arms retain program memory and adjust the current
readout. Only `latent` adds the same vector to every slot before the next
round. Each checkpoint stores the fitted programs and validation-calibrated
exit thresholds. Inference uses the same feature inputs as `recorded`.

```python
from baseline.latent_one import restore

model, bank = restore("runs/writes/latent-17.pt")
inputs = model.base.normalize("grid", [video, audio])
words, rounds = model.predict("grid", inputs, bank)
```

### Addressed memory

Use the same recorded checkpoint and separate output directories.

```sh
python -m transfer.latent_one runs/addresses runs/programs/discovery-17.pt --addressed
python -m transfer.latent_one runs/fixed runs/programs/discovery-17.pt --fixed
```

The `learned` model reads a weighted combination of prior slots starting
in round two. A straight-through choice selects one destination for a
gated replacement after each workspace step. The ordinary transition
can still update multiple slots. The `uniform` control averages the read
and spreads the replacement gate across all slots. The `fixed` control
keeps learned reads and always writes to the first slot.

Load `learned-17.pt`, `uniform-17.pt` or `fixed-17.pt` with the same
`restore` and `predict` calls as above. For a diagnostic on a learned
model, set `model.slots.mode` to `"shift_read"` or `"shift_write"` to
rotate the corresponding weights by one slot. Restore `"learned"`
before saving.

### Bidirectional scan

The [scan model](scan.py) uses eight ordered slots. Learned distances
control how much information reaches each slot from either direction.
Each head mixes this local context with a shared summary. The model
rereads the input on subsequent rounds and uses the same block throughout.
The distance matrix is dense and quadratic in the number of slots.

Prepare the same five datasets as for `recorded`. The scan and Transformer
controls use identical adapters. Covertype preserves column identities.
Each group of four audio frames contributes its mean, standard deviation
and last-minus-first difference. Run on CUDA with a new output directory.

```sh
python -m transfer.one_train runs/scan scan
```

This trains scan and shared Transformer models for seeds 17, 29 and 41,
plus an eight-block Transformer at seed 17. The last control has more
parameters. For each task the earliest maximum on the validation curve
determines the fixed prediction round. Checkpoints store zero-based
round indices. Use the scan-specific loader for all three models.

```python
from baseline.scan import checkpoint, predict_fixed, restore

model, at = restore("runs/scan/scan-17.pt")
inputs = model.normalize("grid", [video, audio])
words = predict_fixed(model, at, "grid", inputs)
adaptive_words, rounds = model.predict("grid", inputs)
```

Use `baseline.scan.checkpoint(model, seed, at)` to retain the selected
rounds and adapter configuration when saving again. The standard
`One.checkpoint()` format lacks these fields.

### Transfer to a frozen workspace

Prepare GRID with the data commands above. Keep `grid.pt` and `grid.ids`
in `runs/domains`. Pass the directory containing the original `train.txt`
and `test.txt`, model name (`scan`, `looped` or `untied`), seed and split
(1 for validation, 2 for test). Run on CUDA.

```sh
python -m transfer.grid_transfer runs/domains scan 17 2
```

The command aligns video and audio from scratch, fits a linear digit-order
probe on video and freezes the workspace. Each text adapter starts from
the same initial weights. The 64, 256 and 1024 recording budgets use 160
updates against the normalized mean of both channels. The full training
split uses 12 epochs with separate audio and video targets. The full run
changes both the amount of data and the optimization protocol.

JSON scores are fractions averaged over 18 held-out digit pair types.
`before` measures text before adaptation, `ablate` removes the numeral
and `coverage` counts distinct training digits in the adapter subset.
The transcripts use a fixed grammar and all digits can occur during
alignment. This probe measures transfer of a fitted comparison rule.

## Operator workspace

Train the numeric [workspace](../loops/workspace.py) and four planner controls
on CUDA. Each command creates a new directory. The second isolates the effects
of allowing two sources per update and exposing the model to such tasks.

```sh
python -m loops.workspace_bench runs/workspace
python -m loops.workspace_bench runs/workspace_ablation --ablate
```

Use a trained checkpoint on CPU. Demonstrations are matching finite float32
tensors of shape `[examples, 4]` with at least two rows. Inputs in training
are uniform on [-1, 1]. The synthetic generator supplies targets only for
evaluation and demonstrations.

```python
from baseline.operators import from_checkpoint, load
from loops.workspace import episode

x, y, q, target = episode(1, 16, 902, "chain", True)
bank = from_checkpoint("runs/workspace/17-dynamic.pt")
info = bank.remember("A", x[0, :8], y[0, :8])
bank.save("runs/bank.pt")
bank = load("runs/bank.pt")
key = bank.identify(q[0, :2], target[0, :2])
prediction = bank.recall(key, q[0, 2:])
```

Use unique names. An optional `request=lambda: (x[0, 8:], y[0, 8:])` in
`remember` provides one additional batch if no round reaches the confidence
threshold (default 0.9). The bank stores the processor once and 64 coefficients
plus an execution depth per name. Identification always picks a known program
by mean squared error. It cannot reject a novel task. Load only trusted files.
For the Transformer planner use `from_checkpoint("runs/workspace/17-transformer.pt", kind="transformer")`.

The model fits one or two sources per candidate using differentiable ridge
regression on learned features. Each of four outputs mixes candidates over
initial and updated values. Dynamic slots organize planning. Repeated application
propagates dependencies for up to three rounds. Verification uses all three
rounds on demonstrations before selecting a depth for new inputs. The learned
basis, planner, routing and verifier train together. The candidate family,
threshold policy and bank lookup are fixed.

JSON results report accuracy within 0.1 in every coordinate, success on all
32 queries per task, RMSE and depth. Comparisons change the planner only.
Training examples and update counts are matched. Parameter counts and compute
vary. This synthetic protocol uses separate weights from spoken motion.

## Spoken motion

The spoken motion reference is [Tracked](../transfer/tracking.py) with the contrastive
[Motion](../transfer/motion.py) core, two workspace rounds and independent
text, image and voice readouts. See the [evidence table](evidence.md). The [segmentation reference](../docs/modules.md#reference-architecture)
has its own dataset, readouts and evaluation criteria.

Use Python 3.12 and the root requirements on CPU. Prepare the [digit data](../transfer/README.md#held-out-digit-readouts)
and [spoken questions](../transfer/README.md#spoken-motion-questions). Run from
the repository root with a new output directory.

```sh
python -m baseline.train DATA OUTPUT
```

The first stage trains the contrastive model and symmetric control for
seeds 17, 29 and 41. The second trains a position predictor and evaluates
[paired video adapters](../transfer/README.md#tracking-across-crossings).
Keep each `SEED-contrastive.pt` together with `tracking/tracker-SEED.pt`.
Training data, checkpoints and generated examples stay local. To query one saved test clip with a recorded question:

```python
from pathlib import Path
import torch
from baseline import answer, load, question

folder = Path("OUTPUT")
model = load(folder, 17)
clip = torch.load(folder/"tracking"/"17-crossing-tracked"/"example.pt", weights_only=True)["video"]
prompt = question(Path("question.wav"))
word, image, waveform = answer(model, clip, prompt, voice=0)
```

Inputs are nine grayscale frames of shape 56 × 60 in [0, 1] and a mono
8 kHz PCM16 question about leftward or rightward motion. The tracker expects
two 28 × 28 digit crops moving in opposite horizontal directions. It can
use future frames to estimate a digit position during an occlusion. Returns one English
digit word, a 28 × 28 image and 4096 samples at 8 kHz. Voice IDs 0–3 follow
alphabetically sorted training speakers within the chosen split.

Change the active model, its training entry point, tests and instructions
together. Preserve old protocols under their original import paths.

## Shared classification workspace

[MultiTask](multitask.py) accepts `exchange` or `multiscale`. Each task
specifies one or two ordered channels and a class count. Use a feature width
for floating-point sequences shaped `[batch, time, width]`, or `"tokens"`
for int64 sequences shaped `[batch, time]` with IDs 0–16383 and padding 0.
In a two-channel task, pass `None` for one missing channel to preserve the
other channel's position.

```python
from baseline.multitask import MultiTask

model = MultiTask("multiscale", {"caption": ((64, "tokens"), 3)})
logits, verifier = model("caption", (features, tokens), rounds=4)
```

The example requires standardized features and initializes untrained weights.
The two outputs hold class logits and verifier logits at every round.
Use `model.objective(logits, verifier, labels)` with a class ID per example
to supervise every round and fit the separate correctness estimate.
`predict(name, inputs, threshold)` returns class IDs and one-based exit depths
at the first verifier logit crossing or the final round. The budget is 1–8.
A shorter average depth does not guarantee lower batched latency.

For `predict_raw`, call `calibrate(stats, thresholds)` with a per-task sequence
of training (mean, positive scale) vector pairs, `None` for token channels,
and one validation logit threshold per task. The raw input is a feature
sequence before standardization. Save `model.checkpoint()` with
`torch.save` and load it with `baseline.multitask.restore(path)`.

For acoustic classification use `"spectrum"` as a channel type with
32 time frames and 64 frequency bands. The adapter combines adjacent frame
pairs with local time-frequency features. To adapt a frozen classifier,
retain its task key and class order, load the shared parameters and train
only the replacement adapter. The verifier needs its own calibration before
early exit on a new channel.

## Parallel text from structured fields

[PhraseText](phrase.py) accepts a vocabulary size and a maximum output length.
Arrange each record as eight ordered fields of twelve tokens each, right-pad
each field, then flatten to a 96-element int64 row. Reserve 0 for padding,
1 for unknown words and 2–3 for boundary markers. Omit boundary markers from
the targets. Use nonempty targets padded to the maximum output length.

`model.loss(inputs, targets, rounds=4)` trains four alternative sentence plans.
`model.generate(inputs, rounds=4)` chooses a single plan, predicts length
and decodes all positions in parallel. The readout can copy input spans
directly. Preview words never enter the workspace. The model requires trained
weights and matching vocabulary and field order. It may omit or repeat facts.

## Latent text alignment

[AlignedText](aligned_text.py) uses the same eight right-padded fields.
The first and last fields supply the two mention targets during training.
Reserve token 0 for padding and CTC blanks, 1 for unknown words and 2–3
for internal mention markers. Inputs and targets omit boundary markers.

Construct `AlignedText(vocab, max_length, field_classes)` with at least two
alignment positions. For `model.loss(inputs, targets, field_ids, rounds=4)`,
supply int64 sentences right-padded to the alignment length and eight class
IDs per row from a shared training vocabulary of complete field values.
Adjacent repeated labels need an intervening CTC blank.

`model.generate(inputs, rounds=4, blank_penalty=1.0)` predicts mention words,
widths and positions from the workspace. All positions are decoded in parallel.
The blank penalty controls output length and should be calibrated on validation
data. Expansion is truncated to the alignment length and may cut off a mention.
An empty alignment gives an all-zero row. A correct mention does not guarantee
a correct description of its relationship to the other fields.

For training on matched records, `model.paired_loss(inputs, targets, field_ids)`
adds a contrastive objective. Stack all originals followed by their counterparts
in the same order. Each pair must differ in one nonempty field. Use the field
order name, establishment type, cuisine, price range, rating, area, family
friendliness and nearby landmark. The objective aligns changes in the workspace
with the differing field and contrasts literal tokens for type, cuisine and area.
Inference still accepts individual records and requires no change labels.

## Frozen pair operations

[PairSolver](pair_solver.py) accepts two batches of aligned 96-dimensional
floating-point embeddings. The two inputs must use a common feature space.
For each of one to four rounds it returns a logit for left greater than right
and a continuous sum estimate. Train with
`PairSolver.objective(trace, greater, total)` using one binary label and one
sum per pair. Freeze the solver before evaluating a new input encoder.

`model.predict(left, right)` returns both predictions and the number of rounds
per example. Starting at round two it stops when the predicted comparison and
rounded sum are unchanged and the absolute changes in probability and sum
are at most 0.1 and 0.25 respectively. Evaluation stops after four rounds.
Near a threshold, changing precision or batch shape can change the exit depth.
Stability does not imply correctness or guarantee faster inference.

### Isolated spoken digits

[DigitAudio](digit_audio.py) accepts one isolated digit per recording.
For a mono 16 kHz waveform in a one-dimensional float32 CPU tensor, use
`loops.domains.spectrum(samples, 32)`. Stack the results into a nonnegative
float32 tensor of shape `[batch, 32, 64]` without further normalization.

Load a matching checkpoint with `DigitAudio.load(path)`. Calling the model
returns ten logits in digit order. The encoder uses the lower 28 frequency
bands and requires nonzero energy there. For a solver trained with a fixed
digit table, `model.encode(spectra, codebook)` selects the predicted digit's
row from a separate `[10, 96]` floating-point table on the same device.
Only use the table associated with that solver. Matching widths alone do
not guarantee compatible embeddings.

### Next-utterance word forecast

[WordForecast](forecast.py) is a separate English dialogue model.
Load a trusted checkpoint with `m = WordForecast.load(path)`.
Pass one to 32 chronological utterances to `m.tokens(turns)`.
The tokenizer keeps the first 48 lowercase ASCII alphanumeric tokens
per utterance. Call `m(tokens, roles)` with integer inputs of shape
`[batch, turns, 48]` and `[batch, turns]` on the model device.
Use 0 for user and 1 for system. At position t the model predicts a
word in the next utterance using only turns through t. The last axis
indexes `m.words`, a fixed set of 2,048 words excluding the 50 most
frequent training words. This head predicts one content word, without
generating the reply. For longer conversations keep the last 16 turns
when starting a new block and score only new positions.
