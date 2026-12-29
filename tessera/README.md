# TESSERA Reference

Load three independently trained PyTorch profiles together. Each uses its own
Exchange weights. Only the dialogue tracker persists facts across calls.
Speech predictions do not automatically update dialogue or fill language fields.

Run from the repository root with PyTorch installed. Supply one complete set
of local checkpoints for seed 17, 29 or 41. Weights are excluded from Git.

```text
tessera/weights/
  grid_speech/av-17.pt
  stream/consolidated-17.pt
  aligned/aligned-17.pt
```

```python
from tessera import Reference

model = Reference.load("tessera/weights", seed=17)
first = model.turn(model.memory.tokens("", "I need a hotel in the north."))
second = model.turn(model.memory.tokens("Which area?", "Actually, the west."), first.state)
print(model.memory.fields, second.logits.argmax(-1), second.rounds)
```

- [Speech](../loops/grid_speech.py) — `model.recognize(video, audio)` returns
  six parallel GRID logits and a round count per clip. Supply synchronized
  uint8 grayscale crops shaped `[B,12,6,32,32]` and int16 PCM `[B,12,3528]`.
  For a fixed two rounds use `model.grid(video, audio)`.
- [Dialogue](../baseline/stream.py) — pass the previous system utterance and
  current user utterance to `model.memory.tokens`. Keep one state per dialogue.
  Omit state for a new conversation. The schema and values are fixed by the checkpoint.
- [Language](../baseline/aligned_text.py) — `model.generate(ids)` uses four
  rounds and parallel CTC decoding. Supply long IDs shaped `[B,96]` in field
  order `name, eatType, food, priceRange, customer rating, area, familyFriendly, near`.
  Normalize each value with NFKC and casefold, tokenize with `\w+|[^\w\s]`,
  index into `model.vocabulary` (unknown ID 1) and right-pad each field to
  12 IDs with zero. Read nonzero output IDs through the same vocabulary.

Use the same device for inputs and model. Keep the original three files together.
A bare state dictionary omits the vocabularies, field schema and speech threshold.

## Joint retrieval

Place the matching `shared-17.pt` alongside the three profile directories.
Enable it explicitly when loading. A missing file raises an error.

```python
from tessera import Reference

model = Reference.load("tessera/weights", seed=17, workspace=True)
space = model.workspace
query = space.text(model, model.memory.tokens("", "A restaurant near the river"))
# Given a batch of restaurant records in the language format above
def retrieve(records):
    codes = space.record(model, records)
    return (query @ codes.T).argmax(dim=1)
```

`space.speech(model, video, audio)`, `space.record(model, ids)` and
`space.text(model, tokens)` return unit vectors of shape `[B,64]`.
Candidate banks can mix clips and records. Scores are cosine similarities.
Ranking always selects a candidate, even when no match exists.

The speech adapter reads six pooled states after two rounds. The record
adapter reads sixteen language slots after four rounds. The text adapter
uses the current utterance embedding and the mean of the updated dialogue
slots for one turn with empty history. Each adapter produces four slots.
One Exchange update and one projection are shared across inputs.
The retrieval branch leaves the native decoding and stopping paths intact.
It does not write back to the dialogue state or generate an answer from a clip.

For training, keep the reference in evaluation mode and optimize only
`space.parameters()`. Pair a clip with its transcript and a restaurant
record with its human description. Use the same text adapter for both.
`space.alignment(left, right)` expects corresponding rows and uses the other
rows as negatives. Sum the losses of both paired batches per update.
Use 256 distinct examples per batch, AdamW at 0.001 and cosine decay to
zero over 1,200 updates. Save with `space.save(path, seed=17)` for seed 17.
