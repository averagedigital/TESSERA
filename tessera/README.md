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
