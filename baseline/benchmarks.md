# TESSERA benchmark comparisons

Compare models within each table. Scores are test percentages averaged over
seeds 17, 29 and 41 unless specified. The datasets have been used in prior
model development. The tables describe separate models and protocols.
Training data, checkpoints and benchmark runners are not bundled here.

## Dialogue state at 10 million parameters

[Situation](../loops/situation.py) with the [dialogue adapter](dialogue.py)
and a two-layer causal Transformer use the same width (384), input features
and eight parallel field classifiers. The Transformer uses six heads and
a separate causal history for each field with shared weights. Situation
mixes fields through two Exchange rounds. Each model trains for 900 batches
of 48 dialogues with AdamW and a one-cycle peak learning rate of 0.003.

[MultiWOZ 2.1](https://huggingface.co/datasets/ConvLab/multiwoz21) has
8,438 training and 1,000 test dialogues. Inputs are the previous system
reply and current user utterance. The targets are hotel stay length, type,
price, area and stars, restaurant area and price, and attraction type.
Evaluation excludes repeated tokenized prefixes. State resets per dialogue.

| Metric | Situation | Transformer |
| --- | ---: | ---: |
| Total parameters | 10,423,330 | 10,568,097 |
| Core parameters | 3,412,609 | 3,548,928 |
| Token embedding parameters | 5,514,624 | 5,514,624 |
| All eight fields correct (7,161 turns) | 65.90 | 59.28 |
| Active fields (11,689) | 86.93 | 85.88 |
| First assignments | 83.43 | 84.08 |
| Changed active values (210) | 66.98 | 72.54 |
| Retained without literal repetition (4,375) | 89.55 | 87.64 |
| Late retention after a change (443) | 83.15 | 68.47 |
| False positives on empty fields, lower is better | 4.05 | 5.74 |
| FP32 state at turn 16 per stream | 24 KiB | 768 KiB |
| Update only at turn 16, µs | 84 | 131 |
| Update plus answer at turn 16, µs | 342 | 212 |

Retention requires three unchanged turns. The literal filter covers single
tokens absent from the last two observations. Late retention after a change
includes fields with any earlier replacement and permits repetitions.
The 443 positions span 112 dialogues. A paired bootstrap over dialogues
with fixed seeds gives 95% intervals of +5.40 to +7.82 percentage points
for joint accuracy and −10.18 to −1.28 points for replacement accuracy.
Timings are illustrative shared-GPU measurements for seed 17 at batch one,
excluding the encoder. State counts exclude weights and temporary tensors.
The Transformer caches keys and values for all eight field streams.

## Feedback between turns

[Feedback](../loops/feedback.py) controls whether the next GRU step receives
its own state or the two-round Exchange output. The current prediction is
made before this decision. Same dialogue protocol, width 64, about 1.06M
parameters. Selective mode uses a learned binary decision per slot with a
straight-through gradient. All slots are computed in every mode.

| Mode | Refinements saved | Joint | Active | Retained without repetition | Changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRU state only | 0 | 56.26 | 84.95 | 87.44 | 66.98 |
| Full feedback | 100 | 56.26 | 84.73 | 87.54 | 64.13 |
| Selective feedback | 17.95 | 56.16 | 85.08 | 87.73 | 65.71 |

## Held-out domain and value combinations

Each column excludes all training dialogues with the indicated combination,
including mixed labels. The same value remains available in the other domain.
The [binding readout](../loops/associations.py) learns how much previous
evidence to keep and how much to take from each speaker. Shared area and price
tokens become type tokens in the encoder. Exact token matches from the known
schema supply candidate evidence. Scores measure recall on the excluded
combination. This protocol requires a known vocabulary.

| Width 64 | Hotel west (110) | Restaurant north (125) | Expensive hotel (337) |
| --- | ---: | ---: | ---: |
| Situation with ordinary classifier | 0.00 | 0.00 | 0.00 |
| Situation with current evidence only | 19.39 | 25.33 | 26.41 |
| Causal Transformer with binding | 70.61 | 89.87 | 78.64 |
| Situation with binding | 75.76 | 94.13 | 82.20 |

On hotel west, combining selective feedback and binding yields 76.36%.
Incorrect assignments when west belongs to the restaurant rise from 2.32%
to 3.81% (201 positions). With all combinations available in training,
binding raises joint accuracy from 56.51% to 57.68% but reduces retention
without repetition from 87.83% to 85.52%. The readout is experimental.

## Continuous ratings stream

[MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) is sorted
by timestamp with stable ties. Train on 80,000 events and predict each next
rating before observing it. Report mean absolute error in stars on 19,934
returning reviews. Each movie ID routes to a separate history of its prior
ratings. The longest movie history has 583 observations. Gaps count other
movies' events, which never update this movie's state.

| Predictor | All, lower is better | Gap ≥1,000 (6,096) |
| --- | ---: | ---: |
| Situation, 7,058 parameters | 0.81687 | 0.84256 |
| Causal Transformer, 7,013 parameters | 0.82031 | 0.84496 |
| Running mean | 0.82871 | 0.86183 |
| Running median | 0.79728 | 0.82800 |

Keeping the last rating by explicit ID solves exact recall with 1,683 bytes
for this closed catalog. Prediction requires estimating a different user's rating.

## Audiovisual memory

On GRID, recall the first two words after six successive 480 ms chunks
of a real utterance. The test set contains 1,000 clips from two held-out
speakers. Scores are mean word accuracy and accuracy on both words.

| Model | Parameters | Updates | Word | Both |
| --- | ---: | ---: | ---: | ---: |
| [Exchange](exchange.py) | 119,564 | 360 | 76.57 | 57.40 |
| Full-history Transformer | 120,012 | 360 | 70.08 | 47.80 |
| Full-history Transformer | 120,012 | 1,080 | 76.48 | 58.37 |

The longer Transformer run took less training time than Exchange. Audio
alone gives Exchange 75.83% word accuracy.

On CMU-MOSI, use the first half of a past transcript to identify the paired
audio and video among four historical choices. Scores use overlapping
prefixes, 202 from 21 videos at short delays and 37 from eight videos at
long delays. The [packed buffer](episodic.py) uses 2,016 payload bytes.
The associative matrix uses 2,048 bytes. A shorter search history also
removes distractors.

| Retrieval method | 10–16 events | 22–28 events |
| --- | ---: | ---: |
| Learned associative key and write gate | 61.51 | 65.77 |
| INT8 buffer, 21 events | 92.20 | 27.70 |
| INT4 buffer, 42 events | 90.47 | 85.81 |
| Full history, nearest transcript | 90.97 | 82.43 |

## TESSERA-1 parameter sweep

Historical [operator model](one.py), seed 17 only. Equal-weight accuracy
across CIFAR-10, Covertype, AG News, ESC-50, GRID words and binary GQA.
GQA includes scene-graph-generated questions. Each model uses 1,152 batches
of 128 with up to 512 evaluation examples per task. The earliest best round
on validation selects the test readout separately for each task. Parameter
counts are approximate matches. Compute and training time differ.

| Operator parameters | TESSERA-1 | Looped Transformer | Untied Transformer |
| --- | ---: | ---: | ---: |
| 9,880,459 | 50.19 | 54.07 | 54.84 |
| 50,092,619 | 47.58 | 54.55 | 55.60 |
| 99,890,315 | 47.29 | 53.16 | 55.19 |

The large operator checkpoints do not measure scaling of Situation.
