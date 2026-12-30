# TESSERA benchmark comparisons

Compare models within each table. Scores are test percentages averaged over
seeds 17, 29 and 41 unless specified. MultiWOZ has been used in prior
model development. The tables describe separate models and protocols.
Training data and checkpoints are not bundled here.

## TESSERA Joint

### Temporal extrapolation

Both models trained to predict four steps of simulated 2D motion. At test
time each received five frames and a sequence of commands. After the fifth
frame, the observation channel stayed blank. The models predicted positions
without feeding their predictions back as observations.

Mean Euclidean position error in simulator coordinates, lower is better.
The last column measures the reduction relative to the Transformer.

| Forecast step | Joint | Transformer | Last position | Error reduction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0348 | 0.0379 | 0.1259 | 8% |
| 4 | 0.0523 | 0.0543 | 0.3069 | 4% |
| 8 | 0.0803 | 0.2418 | 0.3662 | 67% |
| 16 | 0.1030 | 0.3437 | 0.3389 | 70% |

The same 512 trajectories cover 127 held-out object identities. At step 16,
predicting the origin gave 0.2352. The paired error difference (Transformer
minus Joint) was 0.2408, with a 95% bootstrap interval of 0.2227 to 0.2589.
At step 4 the interval included zero. We averaged three runs before
resampling object identities 5,000 times.

Each run used 800 updates of 48 episodes with supervision on position,
displacement, action effect and a hidden response coefficient. The models
started from different pretrained cores. The Joint forecasting path had
781,449 parameters and the three-layer Transformer had 663,431 with absolute
sinusoidal positions. These results apply to the fine-tuned models in this
simulator. The pre-production checkpoint has separate weights.

#### Transfer to recorded motion

The same six trained models received five measured positions rendered as
Gaussian points on the training grid. We used no target-domain fitting.
The table gives mean endpoint error 16 steps after the last observation.
Constant velocity extends the displacement between the last two observations.

| Recordings | Joint | Transformer | Last position | Constant velocity |
| --- | ---: | ---: | ---: | ---: |
| Robot pushes, 400 ms (mm) | 7.08 | 4.72 | 3.89 | 1.88 |
| Football, 640 ms (m) | 29.86 | 26.07 | 7.52 | 0.74 |

The [MIT MCube pushing dataset](https://mcube.mit.edu/push-dataset/)
subset covers 1,676 straight pushes of one rectangular object on plywood.
The models received the nominal push direction. The football test uses
1,650 non-overlapping pass and shot windows from two matches provided by
[Metrica Sports](https://github.com/metrica-sports/sample-data/tree/e706dd506b360d69d9d123d5b8026e7294b13996).
No future commands were available for the ball, so that channel was zero.
Both tests change the dynamics and timing relative to training.

### Joint Recurrent

For the current [Joint 0.0.1 comparison](../README.md#joint-001-vs-transformer), see the README.
The table below covers [Joint Recurrent v2](../docs/joint.md#earlier-checkpoints).
The distributed seed-17 checkpoint has one shared recurrent core. It
keeps the original speech, dialogue, meeting, question answering and
world readers. It incorporates the adapted visual arithmetic encoder,
pen projection, observation encoders and a two-slot recall decoder.

| Accuracy (%) | v1 seed 17 | v2 seed 17 | v1 mean | v2 mean | Transformer mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five-task mean | 52.64 | 52.64 | 52.71 | 52.71 | 49.06 |
| USPS, all four correct | 60.62 | 62.51 | 65.30 | 66.92 | 48.53 |
| MNIST, all four correct | 39.11 | 52.78 | 42.23 | 56.40 | 31.77 |
| Mixed image and touch, all four correct | 16.53 | 19.31 | 18.94 | 21.53 | 6.57 |
| Mixed image and touch, per operation | 35.80 | 36.74 | 38.09 | 39.47 | 28.59 |

Means cover seeds 17, 29 and 41 on the existing tasks. The Transformer
uses its adapted visual encoder for arithmetic and the original
control for the five tasks. Training budgets
differ. The five individual task scores and the existing delayed order
scores were unchanged at each seed. Individual operations can regress.
For touch followed by image, addition fell from 29.72% to 29.17% for
seed 17. See [transfer conditions](#transfer-with-a-frozen-core).

#### Two-slot recall in v2

The deployed core stays frozen. A new input projection and decoder
were fitted to it using synthetic demonstrations and paired training
objects. The decoder sees both slots. Each test asks which of two
demonstrated successors is closer to the prediction. These results
use one initialization and previously evaluated data.

| Recall accuracy (%) | v2 | Transformer |
| --- | ---: | ---: |
| Synthetic, one blank step | 98.73 | 99.63 |
| Synthetic, four blank steps | 98.32 | 90.23 |
| Synthetic, eight blank steps | 77.66 | 49.93 |
| Same tactile map, four steps | 94.75 | 88.17 |
| Fresh contacts, four steps | 67.17 | 58.58 |
| Silhouette query, four steps | 49.50 | 53.50 |

Both systems use the same observation encoders, initial input projection,
decoder fitting schedule and validation rule. The input initialization
was learned with Joint, which can favor Joint. Synthetic evaluation uses
16 held sensor banks. Physical evaluation uses 50 pairs of objects of
the same digit. See [measurement controls](#recall-across-measurements-of-the-same-object).
Fresh contacts remain below the 75% target.

The separately trained recall model reached 96.48% at eight synthetic
steps. Replacing the shared core with its weights reduced the original
eight-step order score from 96.75% to 50.08% and MultiWOZ from 65.10%
to 61.15% at seed 17. The v2 checkpoint retains the original core.

#### Joint Recurrent v1

Pinned is seed 17. Recurrent, Continuous and Transformer are three-seed
means. The Transformer here is the three-stage sequence control. Recurrent
received additional training, so this is a system comparison with unequal
budgets. The datasets have been reused during development.

| Accuracy (%) | Pinned | Recurrent | Continuous | Transformer |
| --- | ---: | ---: | ---: | ---: |
| GRID | 80.50 | 81.87 | 79.63 | 77.43 |
| GQA | 59.67 | 59.77 | 59.79 | 59.41 |
| MultiWOZ | 65.10 | 64.72 | 61.76 | 58.96 |
| MSC | 9.56 | 9.50 | 9.84 | 9.47 |
| QMSum | 48.36 | 47.68 | 46.04 | 40.03 |
| Five-task mean | 52.64 | 52.71 | 51.41 | 49.06 |
| USPS, all four correct | 60.62 | 65.30 | 65.73 | 48.10 |
| Mixed image and touch | 35.80 | 38.09 | 38.81 | 27.62 |

Across seeds, each task and both arithmetic aggregates stayed within
one point of Continuous or improved. The mean rose by 1.30 points. Individual
operations can regress further. Image-to-touch subtraction lost 3.06
points for seed 17. With the core frozen, adapting a copy of the visual encoder
to touch on 500 matched objects gave 38.48% on 100 held-out objects, versus 18.76%
with shuffled pairs and 28.43% with the visual encoder alone.

The extra projection of the current observation feeds only the Exchange
correction. Training used PCGrad and teacher replay for the projection
and recurrent fusion. We retained two thirds of the learned update to
these weights, then tuned the existing speech encoders and transcript
layer on GRID. Validation speakers determined the stopping point for
each seed. No teacher runs at inference.

| Adaptive GRID ranking (%) | Current | Future | Recall |
| --- | ---: | ---: | ---: |
| Three-stage Joint | 53.64 | 52.57 | 58.88 |
| Full update before speech tuning | 57.99 | 51.16 | 58.05 |
| Two-thirds update before speech tuning | 56.37 | 51.80 | 58.40 |
| Joint Recurrent | 56.43 | 51.78 | 58.27 |
| Three-stage Transformer | 52.17 | 52.31 | 52.77 |

These scores average both directions against same-speaker negatives
using each system's own target embeddings. With targets fixed to the
three-stage Joint, current ranking reached 56.48% with Recurrent, 53.74%
with only the new sensors and 49.50% after resetting the core. On the
controlled four-step delay task, disabling recurrent fusion reduced
accuracy from 95.09% to 50.23%.

Recurrent trailed the Transformer on future ranking for every seed.
On 302 LRS3 clips its within-clip advantages over shuffled predictions
were +0.75, −0.70 and +0.51 points for current, future and recall.
On SO101, fitting a linear displacement readout on frozen features gave
RMSE 4.67 versus 3.78 for Transformer, 3.96 with a reset Joint core and
4.27 with raw inputs. SO101 used training-split normalization and the
existing Candy input tag. The native one-step video predictor also
trailed persistence (RMSE 0.892 versus 0.304). These results do not
establish general transfer to unseen streams.

### Transfer with a frozen core

The task is to get all four rounded arithmetic answers right for the same
two operands. Percentages average seeds 17, 29 and 41. Each row equally
weights the 36 ordered digit combinations with absolute gaps 1, 4 or 7
withheld from arithmetic training. Mixed rows average the two sensor
orders. The core, operation embeddings and output head stay frozen.

The adapted columns use the same training protocol for Joint Recurrent
and the three-stage Transformer. A copy of the visual encoder learns to
reproduce the original clean embedding of each USPS training image
without evaluation samples, labels or arithmetic targets. Distortions
vary stroke width, contrast, resolution and affine geometry. Training uses
1,600 AdamW updates with clean and distorted views of 128 images per
step, cosine decay from 0.0003 and frozen
batch normalization statistics. The original training budgets differ.

| All four correct (%) | Pairs | Joint | Adapted Joint | Transformer | Adapted Transformer |
| --- | ---: | ---: | ---: | ---: | ---: |
| USPS | 5,292 | 65.30 | 66.92 | 48.10 | 48.53 |
| MNIST | 3,996 | 42.23 | 56.40 | 20.35 | 31.77 |
| Optdigits, training split held out | 1,692 | 20.78 | 28.41 | 7.82 | 13.93 |
| Optdigits, test split | 756 | 18.61 | 26.50 | 8.07 | 12.87 |
| Mesh projection and touch | 360 | 18.94 | 21.53 | 5.79 | 6.57 |
| Semeion and touch | 57,330 | 10.30 | 12.19 | 3.40 | 3.97 |
| Pen and touch | 126,210 | 10.23 | 11.38 | 3.63 | 3.84 |
| Pen and Semeion | 1,368 | 8.65 | 11.88 | 3.80 | 5.38 |

Both [Optdigits](https://doi.org/10.24432/C50P49) splits were used only
for evaluation. The test split had been evaluated in earlier work.
On the other split Joint improved by 7.62 percentage points (paired 95%
interval +6.46 to +8.85) and Transformer by 6.11 (+5.08 to +7.13).
These intervals resample pairs within digit combinations after averaging
seeds, without writer clustering. MNIST, Optdigits and pen with
[Semeion](https://doi.org/10.24432/C5SC8V) use disjoint operands within
each row. USPS and the three touch rows reuse inputs. All touch tests use
the same 100 held objects and a previously adapted tactile encoder.

For the pen rows, a separate point encoder learned to predict a grayscale
map from 7,494 random synthetic curves. It applies the same network with two
hidden layers to each coordinate and pools by pixelwise maximum. It
never sees a real digit in training. The frozen visual path processes
the map from 32 sampled points of a [PenDigits](https://doi.org/10.24432/C5MG6K)
trace. This supplies a common spatial frame. No digit classifier,
arithmetic rule or test-time teacher is involved.

With the original Joint, directly rendering the pen trace gave 12.48%
against touch and 10.90% against Semeion, ahead of the learned point
encoder. On pen with Semeion, permuting the pen or image inputs separately
reduced 8.65% to 2.07% or 1.39%. A fresh core with the trained head
scored 0%. The preceding three-stage Joint scored 8.54%, so this test
does not isolate a benefit from the new recurrent update.

### Calibration without paired observations

The adapted arithmetic models above stay frozen. Both operands pass
through the same calibration map. The input channels have a fixed
unknown permutation. A separate estimator matches channels by mean
intensity and by the correlations between channels within each sensor.
It uses 25 soft assignment updates, with approximate mass balancing.
No digit labels, paired images or arithmetic targets enter calibration.

| All four correct (%) | Joint | Transformer |
| --- | ---: | ---: |
| MNIST, original input | 56.40 | 31.77 |
| MNIST, shuffled channels | 0.43 | 0.38 |
| MNIST, disjoint MNIST reference, means only | 0.28 | 0.23 |
| MNIST, disjoint MNIST reference, correlations | 56.38 | 32.27 |
| MNIST, normalized USPS reference, raw input | 1.41 | 0.92 |
| MNIST, raw USPS reference, raw input | 0.63 | 0.29 |
| MNIST, USPS reference, both normalized | 29.60 | 12.71 |
| USPS, original input | 66.72 | 48.30 |
| USPS, raw MNIST reference, raw input | 0.62 | 0.93 |
| USPS, MNIST reference, both normalized | 40.23 | 24.23 |

Each MNIST calibration pool contains 7,000 training images. USPS uses
7,291. Evaluation uses 3,996 MNIST or 648 USPS pairs without operand
reuse across pairs. The model seeds share calibration data. Within
MNIST, the Joint difference from original input was −0.02 percentage
points (paired 95% interval −0.42 to +0.38, resampling pairs within
digit combinations). Two more disjoint calibration splits gave 56.45%
and 56.06%. Shuffling the left or right operand separately gave 6.09%
and 5.74%. Replacing the core with random weights gave 0%.

Raw inputs are normalized after reconstruction into a raw reference
grid. In the follow-up with both sides normalized, each sensor uses
its own spatial layout for centering and scaling before scrambling
the input. Matching then operates on anonymous intensity channels.
This retains a common spatial prior. The results measure input
recovery and reuse of a trained calculation, with unequal training
budgets and previously evaluated data.

#### Touch and projected silhouettes

A fresh affine sensor predicts a projected silhouette from permuted
tactile intensities. It uses ridge regression on 100 corresponding
groups of five training objects, independently shuffled within each
group. Acquisition still uses local coordinates. The old touch encoder
is bypassed. Test scores average both input orders on all 3,600
eligible ordered pairs of 100 held objects.

| All four correct (%) | Joint | Transformer |
| --- | ---: | ---: |
| Mismatched groups | 3.22 | 3.31 |
| Matched groups | 4.10 | 2.63 |
| Exact pairs for calibration | 5.28 | 2.51 |
| Channel correlations, disjoint pools of 250 | 5.23 | 3.28 |

The Joint gain from matching groups was +0.88 points (95% interval
−0.90 to +2.85, resampling objects within digit on both axes).
Both models retrieved the corresponding silhouette from 100 held
embeddings with 1.00% accuracy using matched groups, equal to chance.
The last row uses channel correlations in place of ridge regression,
with 250 different objects per sensor and no groups. Its Joint gain
over mean matching was +1.49 points
(−0.42 to +3.45). Neither comparison establishes reliable transfer.

#### Audio and video retrieval

Frozen GRID-trained Joint sensors encode six windows of 12 frames
per LRS3 clip. A 16-dimensional regularized canonical correlation
analysis uses 200 training clips. Each query ranks six windows from
the other modality in its own clip. Scores average both directions
on 102 held clips. Speaker separation is unknown. This measures a
linear readout before Exchange.

| Calibration signal | Top 1 (%) |
| --- | ---: |
| Window synchronization | 27.86 |
| Clip means, no window correspondence | 20.86 |
| Mismatched clips | 15.69 |
| Independent recordings, recurrence ranks | 16.67 |
| Independent recordings, local Gaussian similarity | 16.48 |

Clip means gained 5.17 points over mismatched clips (paired 95%
interval +2.75 to +7.63 by clip). Matching positions across unrelated
clips gave 16.57% with the same projection. The independent conditions
used 100 video clips and 100 different audio clips. They aligned
windows by estimated recurrence within each stream. Neither reliably
beat the one-in-six chance level.

A separate statistical control used [Multiple Features](https://archive.ics.uci.edu/dataset/72/multiple+features)
profile correlations and Zernike moments of the same glyphs. After
a post hoc duplicate check, paired means of 398 groups of four gave
53.54% bidirectional top 1 among 400 candidates, versus 0.42% with
shuffled groups and 61.13% with exact pairs. On two disjoint pools
of 796, matching within-view similarity graphs gave 0.38% versus
0.29% with shuffled assignments. This control uses no Joint weights.

#### Independent synthetic streams

Two new waveform sensors feed the frozen Joint Recurrent core and
its trained head for delayed agreement of movement directions.
Each stream has three distinct noisy states. Across 32 noise grids
the test covers nine starting pairs and four direction combinations.
A separate affine map per sensor is learned before evaluation.

| Calibration | Accuracy (%) |
| --- | ---: |
| Original sensors | 94.73 |
| Unordered groups with shared, varying state counts | 99.88 |
| Groups with identical counts throughout | 50.78 |
| Independent streams, three clusters per sensor | 100.00 |
| Independent streams, continuous cosine recurrence | 65.55 |
| Independent streams, continuous local Gaussian recurrence | 88.47 |
| Local Gaussian recurrence, randomized core | 50.04 |
| Local Gaussian recurrence, time shuffled during calibration | 49.94 |
| Local Gaussian recurrence, symmetric transition law | 50.50 |

Independent calibration uses 3,072 observations per stream with
uniform stationary frequencies and repeat probabilities 0.70, 0.50
and 0.33. Clustering uses the known state count and orders centroids
by repeat probability. Swapping two persistence signatures in one
sensor inverted every answer with that estimator.

The continuous estimators rank observations by how often similar
events have similar successors, then fit ridge regression on
rank-matched samples. They receive no state count. Cosine similarity
uses nine calibrations across three model seeds. The local Gaussian
variant scored 88.35% on those same calibrations and 88.59% on nine
additional ones. Only 15 of 18 exceeded 80%, with a minimum of 0.17%.
This sensitivity to calibration and the chance-level LRS3 results
limit the evidence for transfer without shared observations.

### Learning transitions in independent streams

**Natural recordings.** On the same LRS3 split, training uses 100 video
clips and 100 different audio clips. The GRID encoders stay frozen.
Situation receives each event and an empty query slot. Its query output
ranks the next window against the one after it by cosine similarity.
Training uses both playback directions, 160 AdamW updates and no
transcripts. Evaluation averages four prefixes per direction on 102 held
clips. Math checks all four answers on 360 mixed image and touch pairs
in both input orders.

| Trainable weights | Video (%) | Audio (%) | Math (%) |
| --- | ---: | ---: | ---: |
| Original Joint Recurrent | 50.49 | 49.55 | 18.94 |
| Full recurrent core | 52.82 | 56.74 | 1.53 |
| Writeback GRU and projection only | 53.31 | 56.00 | 18.94 |
| Writeback only, shuffled time | 50.94 | 49.22 | 18.94 |

Writeback training preserved every rounded arithmetic answer in this
check. The writeback correction vanishes on a single step up to
floating-point error. Training on video alone changed audio by −0.16
percentage points and training on audio alone changed video by +0.04.

The proximity scores include positional information. With writeback
training, substituting a different clip at the same position still gave
51.40% video and 55.11% audio. A separate fit used the same two middle
candidates with opposite targets for forward and reverse prefixes. It
subtracted a different clip's query at the same position in training
and averaged over all 101 other clips at evaluation. Scores were
50.51% video and 49.95% audio, with video-to-audio at 48.47% and
audio-to-video at 49.35%. Chance is 50%.

**Controlled recall.** A separate seed-17 experiment presents two
transitions, a silent interval and a noisy repeat of either cue.
The model predicts the next eight-dimensional observation. Each
synthetic sensor has its own bank of 64 random vectors. All banks
share the same distribution. Training the whole recurrent core with
a linear input and a single-slot output by squared error gave 49.98%
when selecting the closer of two successors. The output approximated
their average.

A follow-up froze that input and core and trained a two-hidden-layer
decoder on future observations from 64 new banks. It received no
branch labels. The original-core control uses the same learned input
and its own identically trained decoder. Test scores use 16 further
banks, each with 128 histories and both queries.

| Frozen core and decoder inputs | One silent step (%) | Four silent steps (%) |
| --- | ---: | ---: |
| Original, second slot | 82.47 | 54.69 |
| Original, both slots | 97.00 | 54.27 |
| Updated, second slot | 50.10 | 50.20 |
| Updated, both slots | 99.80 | 50.98 |

At one step, updating the core added 2.81 points with both slots
(paired 95% interval +2.34 to +3.32 over banks). This missed the
10-point target. Shuffling histories reduced 99.80% to 49.71%.

In controlled repeats built from LRS3 windows, cues came from one
modality and successors from the other. Each modality used a separate
random projection to eight dimensions. The two-slot model scored
99.59% versus 96.49% with the original core, averaging both directions
and three projections. Replacing only the repeated cue with its
synchronized counterpart in the other modality gave 49.92%.
This tests recall of demonstrated links at fixed timing.

**Variable delays.** In another fit, decoder training cycled through
one, two and five silent steps across 65,536 sequences from 32,768
histories. Tests used 16 fresh synthetic banks. The fixed-delay decoder
was evaluated again on these same banks. All rows use both slots.

| Frozen core and decoder training | 1 step (%) | 4 steps (%) | 8 steps (%) |
| --- | ---: | ---: | ---: |
| Updated, fixed delay | 99.83 | 51.71 | 49.71 |
| Random, variable delay | 97.34 | 93.63 | 63.18 |
| Original, variable delay | 93.75 | 89.92 | 67.07 |
| Updated, variable delay | 99.32 | 99.44 | 92.99 |

At four steps the gain over the original core was 9.52 points and
over the random core 5.81, below the 10-point criterion. At eight
steps it was 25.93 points (95% interval +24.71 to +27.12) and 29.81
(+28.81 to +30.86), respectively. These intervals condition on a
single set of learned weights. The random core also used the learned
input map and a separately fitted decoder.

On controlled mixed LRS3 repeats with four silent steps the variable
decoder scored 98.86% versus 89.38% with the original core. An
exploratory eight-step check gave 91.99% versus 65.77% with the
original and 62.01% with the random core. This advantage concerns
delayed recall of explicit examples. Natural cross-modal prediction
remains unconfirmed.

### Recall across measurements of the same object

Each of 100 held printed digits has 256 GelSight contacts. Two disjoint
random halves of 128 contacts were converted separately to intensity
maps using spatial offsets calibrated on training data. The visual
input is a projected mesh silhouette. Each history assigns two different
objects independent random eight-dimensional successors. Both queries
are tested after four silent steps. The score is the percentage of
predictions closer to the correct successor than to the alternative.
Chance is 50%.

The primary split pairs different objects of the **same digit** without
reuse (50 pairs). With random projections, the previous variable-delay
model scored 98.92% on a noisy repeat of the same map, 54.58% on fresh
contacts, and 50.00% after switching to an independently projected
silhouette. Sharing spatial coordinates and a projection gave 51.17%
on silhouettes. Linear canonical correlation analysis fitted on 500
paired training objects gave 49.75%.

A separate model started from Joint Recurrent and updated only the
writeback GRU and projection inside the core during synthetic training.
It used a learned input and a two-slot variable-delay decoder. On
synthetic recall at eight silent steps it scored 90.97% versus 72.68%
with the original core, matched input and separately fitted decoder.

The following comparison uses two convolutional encoders trained with
contrastive supervision from the 500 training object identities. The
encoders then stayed frozen. Adaptation used raw successor prediction
with random assignments, both query branches and delays of one, two
or five steps. No digit labels were used for training.

| Adaptation on training objects | Same map (%) | Fresh contacts (%) | Silhouette (%) |
| --- | ---: | ---: | ---: |
| None after sensor training | 92.33 | 59.33 | 53.25 |
| Decoder only | 88.25 | 60.17 | 52.75 |
| Writeback and decoder | 94.58 | 64.92 | 52.92 |

With fresh contacts, updating writeback added 4.75 points over decoder
training alone (paired 95% interval +0.75 to +8.59). On silhouettes
the difference was +0.17 (−4.17 to +4.42). Intervals resample pairs
within each digit after averaging 12 assignments with measurement
noise, conditional on one set of weights. The 75% target was missed.
Comparing the query directly to the two stored cues by cosine selected
the correct object 80.83% of the time on fresh contacts and 56.58% on
silhouettes. This diagnostic bypasses prediction of the successor.

Checking all 450 same-digit pairs in both orders gave 63.89% on
fresh contacts and 52.22% on silhouettes for the jointly adapted
model. Objects recur across these pairs. All 2,880 scalar arithmetic
outputs on 360 mixed pairs in both orders matched the original
seed-17 model before rounding. Other tasks were not tested for retention.

### Limits of delayed transfer

On 151 pairs of LRS3 recordings, seed 17 scored 49.67% on agreement
between the chronological directions of two windows after four blank
steps with balanced preprocessing. Transformer scored 50.17%. Ordinary
normalization gave 52.65% and 49.34%. The Joint control on artificial phase
codes reached 95.83%. Natural windows do not supply a known common phase.

A second test compares turns from two independent trajectories. Each
sensor receives one unit displacement at a time. An affine map calibrated
on three known directions aligns each sensor with the synthetic phase
embeddings. On 2,102 constructed PenDigits and PushT pairs with four
order variants, Joint reached 53.29% per variant versus 50.00% for
Transformer. Joint solved all four variants for 1.93% of the pairs.
The median smaller turn was 4 degrees. Joint reached 70.93% on uniform
random directions. Fitting the maps for agreement under random rotations
without turn labels scored 53.22% on real pairs. Supervised fitting on
synthetic turns reached 57.20%. The unsupervised result missed the 55%
threshold across seeds. General transfer of temporal computation remains
unconfirmed.

### Joint Continuous

Joint Continuous is the previous baseline.
The pinned column gives seed 17. Other columns average seeds 17, 29 and 41.
All results below are development comparisons on reused data, outside
the [20-task evaluation](../docs/evaluation.md).

Each model trained independently from scratch. Each of 2,400 AdamW updates
combined GRID, GQA, MultiWOZ, MSC, QMSum and arithmetic on USPS images
through one core. The architectures used the same batch schedule, input
augmentation and encoder initialization. The pre-calibration column matches
the Transformer training protocol. Joint then refit only its 129 stopping
parameters using the outcomes of one versus two rounds on training examples.
ABA reuses its first Transformer block on the third pass.

| Accuracy (%) | Pinned | Joint Continuous | Before calibration | Transformer | ABA | Previous Joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GRID | 79.60 | 79.63 | 79.57 | 79.83 | 78.47 | 80.77 |
| GQA | 59.44 | 59.79 | 59.79 | 59.51 | 59.54 | 59.47 |
| MultiWOZ | 61.85 | 61.76 | 58.58 | 51.65 | 52.11 | 62.64 |
| MSC | 10.15 | 9.84 | 9.92 | 9.39 | 9.75 | 9.37 |
| QMSum | 47.13 | 46.04 | 46.86 | 44.95 | 40.44 | 47.40 |
| Five-task mean | 51.63 | 51.41 | 50.94 | 49.07 | 48.06 | 51.93 |

The mean exceeds both Transformer controls but trails the previous Joint
by 0.52 percentage points. GRID and QMSum fell by more than one point.
The model missed the retention targets of at most 0.5 points of mean loss
and at most one point of loss per task. The pinned mean was 51.63% versus
51.59% for the previous seed 17. Its GRID score fell from 81.70% to 79.60%.

### Continuous arithmetic after multimodal training

The visual encoder emits 128 features directly. No digit classifier or
ten-class basis enters inference. The targets are supervised arithmetic
outcomes. For transfer, only a copy of the visual encoder adapted for
400 steps to 500 matched pairs of projected meshes and contact maps.
The core and readout stayed frozen. The pinned file includes the adapted
touch encoder. The [sensor protocol](#from-object-silhouettes-to-real-touch)
uses 100 separate test objects and averages both mixed input orders.

| Accuracy (%) | Pinned | Joint Continuous | Before calibration | Transformer | ABA |
| --- | ---: | ---: | ---: | ---: | ---: |
| USPS, operation mean | 81.28 | 83.65 | 83.65 | 74.47 | 75.16 |
| USPS, all four correct | 60.62 | 65.73 | 65.73 | 49.00 | 50.52 |
| Two projections | 65.62 | 68.94 | 68.94 | 53.96 | 54.49 |
| Mixed, no adaptation | 26.77 | 28.50 | 28.50 | 23.48 | 23.96 |
| Mixed, shuffled objects | 22.53 | 18.67 | 18.65 | 16.17 | 17.92 |
| Mixed, matched objects | 36.35 | 38.81 | 38.80 | 26.76 | 27.40 |
| Two touches | 21.60 | 23.91 | 23.89 | 16.64 | 16.02 |

The [arithmetic-only experiment](#continuous-inputs-and-sensor-transfer)
trained from scratch reached 87.25% on USPS and 41.03% on mixed inputs
with vector matching. Training on all six objectives reduced those scores
to 83.65% and 38.81%. The older AudioMNIST and FSDD interface consumes
external probability vectors and is available with the previous checkpoint.

### Previous Joint with digit probabilities

In the following historical tables, pinned refers to the previous adaptive
seed 17 checkpoint. The earlier training procedure shared encoders across
architectures.

### Shared multimodal training

The input encoders and output heads received equally weighted losses from
three cores on the same batches for 2,400 updates. Each prediction uses only
one core. Joint has 384,002 core parameters. The causal Transformer has
496,128. ABA repeats its first Transformer block on the third pass and has
380,096. All use width 128. Joint before calibration is the matched training
comparison. The calibrated model received extra supervision on training
examples where one and two rounds gave different outcomes. Only the 129
stopping parameters were refit.

| Metric (%) | Pinned | Joint | Joint before calibration | Transformer | ABA |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRID three-word exact | 81.70 | 80.77 | 80.90 | 79.57 | 77.77 |
| GQA balanced yes/no | 59.44 | 59.47 | 59.40 | 59.32 | 59.34 |
| MultiWOZ eight-field joint | 61.64 | 62.64 | 57.89 | 54.69 | 55.67 |
| MSC next content word hit@1 | 9.65 | 9.37 | 9.26 | 9.41 | 9.23 |
| QMSum evidence hit@1 | 45.49 | 47.40 | 47.54 | 43.58 | 42.90 |
| Five-task mean | 51.59 | 51.93 | 51.00 | 49.31 | 48.98 |
| AudioMNIST arithmetic | 79.24 | 75.76 | 75.52 | 59.97 | 61.19 |
| FSDD arithmetic | 57.41 | 54.17 | 53.94 | 43.96 | 46.63 |

The mean weights the first five rows equally. GQA uses frozen DINOv3
features. MSC predicts one of 512 words. QMSum ranks candidates using
lexical features. For Joint versus Transformer, only MultiWOZ had a paired
95% bootstrap interval excluding zero among those five tasks (+6.92 to
+8.95 percentage points, 10,000 resamples of dialogues after averaging
seeds). GRID has only two held-out speakers. Joint scored 81.63% on audio
alone and 3.80% on video alone. These results do not establish a benefit
from adding video.

### Transfer to pen trajectories and tactile measurements

The frozen cores learned four operations on pairs of SVHN digit predictions.
The same input probability vectors and output head are used across cores
within each seed. The test covers all 36 ordered digit combinations with
absolute gaps of 1, 4 or 7, disjoint from the 64 training combinations.
Scores average exact rounded answers for sum, directed difference, maximum
and absolute difference. The same rule metric applies to the two spoken
digit datasets above.

- [Pen trajectories](https://huggingface.co/datasets/MLLab-TS/pen_digits)
  use 16 coordinates verified row by row against [UCI](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits).
  UCI supplies the ten digit labels and the writer split (7,494 train,
  3,498 test). The binary target in the mirror is unused.
- [Real Tactile MNIST](https://huggingface.co/datasets/TimSchneider42/tactile-mnist-touch-real-single-t256-64x64)
  uses 256 GelSight measurements per object, 500 training objects and
  100 separate test objects. Spatial maps retain an 8 × 8 grid of local
  contact magnitudes per touch. Offsets are estimated from training data.

With target labels, separate classifiers learn single digits only. Without
target labels, a shared classifier learns from 7,291 [USPS scans](https://huggingface.co/datasets/flwrlabs/usps).
Pen traces are rasterized and contact maps are normalized by spatial moments.
For each sensor, an external alignment step selects one of eight rotations
and reflections by maximizing the entropy of the mean prediction minus
the mean prediction entropy on up to 2,000 unlabeled training inputs.
The classifier sees no paired examples across sensors. This protocol
assumes common digit shapes and a shared ten-class output space. The
core does not discover a mapping between arbitrary symbols.

| Target digit labels | Ordered inputs | Pinned (%) | Joint (%) | Transformer (%) | ABA (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| Yes | Pen, pen | 76.97 | 73.36 | 58.22 | 58.94 |
| Yes | Touch, touch | 24.31 | 25.49 | 21.90 | 22.34 |
| Yes | Pen, touch | 43.26 | 42.08 | 34.51 | 34.12 |
| Yes | Touch, pen | 40.49 | 41.16 | 32.22 | 34.03 |
| Yes | Mixed mean | 41.88 | 41.62 | 33.37 | 34.07 |
| No | Pen, pen | 27.12 | 23.10 | 21.69 | 21.62 |
| No | Touch, touch | 20.49 | 21.13 | 18.82 | 19.75 |
| No | Pen, touch | 29.17 | 26.55 | 23.19 | 23.01 |
| No | Touch, pen | 28.40 | 26.88 | 22.75 | 23.59 |
| No | Mixed mean | 28.78 | 26.71 | 22.97 | 23.30 |

Each mixed mean weights the two input orders equally. There are 12,060
pen-only pairs and 360 pairs per other row. Objects recur across pairs.
Spatial features were developed after evaluating a simpler sensor with
one magnitude per touch (supervised mixed mean 36.98% for Joint and
31.23% for Transformer). The same test objects were reused.

### Mixed inputs without target labels

| Model | Sum | Difference | Maximum | Absolute difference | All four correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint | 28.38 | 27.59 | 34.49 | 16.39 | 10.42 |
| Transformer | 20.00 | 19.86 | 32.64 | 19.40 | 5.60 |
| ABA | 19.35 | 20.74 | 30.51 | 22.59 | 5.74 |

Joint scored 28.78%, 26.63% and 24.72% across seeds versus 25.38%,
21.77% and 21.77% for Transformer. Single-digit recognition averaged
59.57% for pen and 48.33% for touch. Keeping the original orientations
reduced Joint's mixed mean to 10.08%. Averaging predictions over all eight
orientations gave 10.52%. With alignment, cyclically shifting the digit
channels gave 15.31%, disabling Exchange gave 8.33% and replacing the
trained core with a random one gave 7.86%. These controls measure
dependence on the input representation and trained weights.

## Continuous inputs and sensor transfer

These experiments replace the digit probability input with a learned
128-dimensional vector. They use separate experimental encoders. The
[pre-production checkpoint](../docs/joint.md) and its public input contract
remain unchanged. Each architecture trains its own encoder with the same
initialization, batches and schedule. Comparisons therefore include how
each core shapes its encoder.

### Arithmetic from images

A convolutional encoder learns from the four numerical outcomes on USPS
images for 1,500 AdamW updates. There is no digit classifier or digit
classification loss. Digit labels generate the training targets and the
split. Sum and directed difference together identify both operands, so
this is supervised learning. The 5,292 evaluation pairs use official test
images and the 36 held-out combinations described above.

| Source training | Joint (%) | Transformer (%) | ABA (%) |
| --- | ---: | ---: | ---: |
| Frozen core and readout, new encoder | 80.53 | 72.95 | 74.23 |
| Frozen, old digit directions excluded throughout | 78.98 | 71.33 | 74.93 |
| Encoder, core and readout trained from scratch | 87.25 | 81.95 | 80.16 |

The frozen Joint checkpoint previously trained with ten digit probabilities.
Removing the span of its ten original input vectors **after** fitting the
encoder reduced accuracy to 44.93%. Removing ten random directions instead
gave 72.33% averaged over ten draws per seed. The second row excludes
the original span during both training and evaluation. Recovery shows
that the specific directions can be avoided. A different internal digit
code remains possible. Fresh models are arithmetic-only experiments.

### From object silhouettes to real touch

The source sensor receives silhouettes projected from the
[printed meshes](https://huggingface.co/datasets/TimSchneider42/tactile-mnist-mnist3d).
A copy of the visual encoder adapts to GelSight inputs for 400 updates
with the core and readout frozen. The 500 training pairs identify the same
physical object across sensors. Neither digit labels nor task outputs
enter adaptation. Evaluation uses the other 100 objects, with 360 pairs
per order. The mixed mean averages both orders and the four operations.
These objects also appear in the earlier development experiments.

| Input or adaptation | Frozen Joint | Frozen Transformer | Frozen ABA | Fresh Joint | Fresh Transformer | Fresh ABA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two silhouettes | 66.83 | 56.57 | 53.43 | 75.79 | 60.60 | 63.31 |
| Mixed, no adaptation | 25.45 | 24.55 | 23.78 | 32.47 | 26.71 | 27.93 |
| Mixed, shuffled object pairing for vector matching | 19.10 | 20.42 | 17.69 | 22.42 | 19.55 | 19.34 |
| Mixed, match encoder vectors | 33.75 | 29.75 | 28.39 | 41.03 | 28.41 | 32.57 |
| Mixed, match object state after the core | 33.69 | 28.77 | 24.64 | 41.15 | 27.41 | 25.49 |
| Mixed, match effects on two random context slots | 28.87 | 28.14 | 26.19 | 34.61 | 27.06 | 26.92 |
| Two touches, match encoder vectors | 18.73 | 19.40 | 17.96 | 23.03 | 16.13 | 19.05 |

All entries are percentages. Fresh and frozen refer to source training.
The object-state comparison uses two zero context slots. For frozen Joint,
vector matching answered all four operations correctly on 12.64% of mixed
pairs. The fresh Joint result was 26.67%. Both models benefit from object
pairing. The frozen Transformer scores higher on two touches with vector
matching.

The old input directions can also be excluded from **both** encoders.
The following mixed scores use the same frozen cores and training pairs.
The restriction applies during fitting and evaluation.

| Adaptation with excluded directions | Joint (%) | Transformer (%) | ABA (%) |
| --- | ---: | ---: | ---: |
| No adaptation | 26.55 | 25.01 | 24.81 |
| Vector matching | 34.58 | 28.06 | 28.19 |
| Object-state matching | 35.59 | 27.03 | 26.74 |
| Object-state matching with shuffled pairs | 16.63 | 18.43 | 16.81 |
| Context effects | 29.72 | 26.22 | 26.31 |

### Width of physical designs

A separate experiment replaces digit values with the horizontal extent of
each mesh. Fixed-scale projections preserve size. Of 500 training objects,
400 provide arithmetic targets and 100 provide only paired observations
for vector matching. All 100 test widths are distinct from training widths.
The table reports mean absolute error in millimetres over four operations
and 9,900 ordered pairs of distinct test objects. Lower is better.

| Source training | Inputs | Joint | Transformer | ABA |
| --- | --- | ---: | ---: | ---: |
| Frozen | Two projections | 2.16 | 2.16 | 2.19 |
| Frozen | Mixed, shuffled pairs | 10.54 | 10.52 | 10.91 |
| Frozen | Mixed, matched pairs | 6.81 | 6.89 | 6.76 |
| Frozen | Two touches | 9.79 | 9.89 | 9.68 |
| Fresh | Two projections | 1.99 | 2.05 | 2.00 |
| Fresh | Mixed, matched pairs | 6.64 | 7.05 | 6.97 |
| Fresh | Two touches | 9.60 | 10.19 | 10.03 |

The training-median predictor scores 12.47 mm. Reference widths come
from the designs, without independent measurements of printed objects.
Paired adaptation improves transfer, but no consistent Joint advantage
over both controls holds across seeds. The pair counts reuse objects
and do not represent independent observations.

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

## Continued training of Joint Continuous

This comparison starts from the calibrated Joint Continuous weights
and the corresponding supervised Transformer for each seed. The same
core serves the six original tasks, masked and future prediction on
four streams, audiovisual context matching with an exponential moving
average teacher, and a delayed order readout. The touch encoder stays
fixed. The Joint candidate has 8,485,868 parameters including training
heads. Teachers are used only during training.

After 1,200 additional updates, validation selects the largest fraction
of the change to existing weights from 1, 0.5, 0.25, 0.1 and 0.05 that
limits each of the five validation drops to 0.5 points and their average
drop to 0.25 points. This rule was introduced after observing a dialogue
validation drop. Joint retained 0.25, 0.1 and 0.5 for seeds 17, 29 and 41.
The Transformer retained 1 for each seed. Added weights are kept in full.
The Transformer touch alignment was fitted again before continuation
and held fixed on both sides of this comparison.

| Accuracy (%) | Joint before | Joint after | Transformer before | Transformer after |
|---|---:|---:|---:|---:|
| GRID | 79.63 | 79.93 | 79.83 | 79.70 |
| GQA | 59.79 | 59.81 | 59.51 | 59.52 |
| MultiWOZ | 61.76 | 61.18 | 51.65 | 51.55 |
| MSC | 9.84 | 9.82 | 9.39 | 9.40 |
| QMSum | 46.04 | 46.31 | 44.95 | 44.54 |
| Five-task mean | 51.41 | 51.41 | 49.07 | 48.94 |
| USPS per operation | 83.65 | 83.65 | 74.47 | 74.58 |
| USPS all four | 65.73 | 65.68 | 49.00 | 48.96 |
| Mixed image and touch | 38.81 | 38.72 | 26.84 | 27.01 |
| Touch only | 23.91 | 23.91 | 16.85 | 16.78 |

The frozen [four-stream probes](#shared-pretraining-across-four-streams)
give PushT recall RMSE of 13.88 for Joint and 14.70 for Transformer.
Restoring the original Joint core with the new encoder gives 13.87.
Randomly resetting that core gives 14.21. The gain over random reset
falls short of 5%. ALOHA displacement RMSE is 0.0562 versus 0.0483,
and SO-101 RMSE is 4.44 versus 3.90. The delayed order readout scores
50.03% for both models with a four-step wait. It uses the live speech
encoders and mixed-speaker training batches, unlike the separate
[delayed control](#delayed-audiovisual-decisions). Retaining the
supervised scores did not reproduce the separate memory and order results.

MultiWOZ fell by 1.19 points for seed 41. The average hides this
individual regression.

An exploratory follow-up continued seed 17 for another 1,200 updates
with frozen teachers from the context-matching and four-stream models.
The student matched similarities between hidden states. No teacher is
needed at inference. Joint recall RMSE improved from 14.06 to 12.93
(Transformer 13.36). With the same updated encoder and the original
Joint core the error was 12.89, so this improvement cannot be attributed
to the new core weights. The five-task means were 51.58% and 49.28%
for this seed. The pre-production checkpoint remains unchanged.

### Task interference during continued training

These are **validation** scores before weight interpolation. Each of 11
training configurations used the same starting weights and input schedule
per seed for 1,200 updates. Joint training used six original and five
additional objectives. Each isolated run kept one objective. Order measures
audiovisual order accuracy after four empty steps. Effect measures how often
the correct audio matches the video-induced state change better than
shuffled audio from the same speaker two windows later.

| Initial core learning rate | Order alone (%) | Order jointly (%) | Context matching alone, effect (%) | Joint effect (%) | Joint five-task mean (%) |
|---|---:|---:|---:|---:|---:|
| 0.000003 | 56.50 | 50.50 | 51.22 | 50.99 | 49.85 |
| 0.0004 | 80.83 | 68.67 | 55.71 | 53.84 | 49.61 |

At the original rate, the isolated order advantage was 3.4, 9.0 and
5.6 points. The effect advantage changed sign across seeds. The higher
rate was exploratory. It improved joint order accuracy but reduced
GRID validation accuracy from 73.33% to 71.80%.

The two groups of objectives had negative gradient cosine on the shared
core in 124 of 180 sampled updates at the original rate (mean cosine
−0.139). The actual AdamW update opposed order learning to first order
in 42 of 180 samples. These observations are correlated within each run.
Isolation also changes clipping and optimizer history, so the accuracy
gap cannot be attributed to gradient direction alone.

| MultiWOZ validation | All eight fields correct (%) | Accuracy on populated fields (%) | False fills on empty fields (%) |
|---|---:|---:|---:|
| Before continuation | 62.55 | 83.07 | 3.82 |
| Dialogue alone, empty weight 0.12 | 58.61 | 87.43 | 6.35 |
| Joint, empty weight 0.12 | 58.91 | 87.23 | 6.20 |
| Dialogue alone, empty weight 1 | 65.68 | 81.18 | 2.52 |
| Joint, empty weight 1 | 64.94 | 81.25 | 2.71 |

At the original core rate, dialogue accuracy fell even in isolation.
Giving empty and populated targets equal weight improved exact matches
at the cost of accuracy on populated fields.

### Shared-core gradient updates

Validation before interpolation, using all 11 objectives and the higher
core learning rate above. Each method uses AdamW. GradNorm adjusts loss
weights for the shared core only (exponent 1.5). PCGrad projects each
task gradient against conflicting gradients in random order. Both use
the same unweighted gradients outside the core before global clipping.
After each update the core step length is matched to the recorded AdamW
step for that seed within 0.1%. This comparison requires a control run.

| Validation metric | AdamW | GradNorm | PCGrad |
|---|---:|---:|---:|
| Order after 4 steps (%) | 68.67 | 71.27 | 77.87 |
| Order after 8 steps (%) | 57.63 | 59.73 | 64.90 |
| Effect after 2 windows (%) | 53.88 | 53.47 | 54.08 |
| GRID (%) | 71.70 | 72.43 | 72.57 |
| GQA (%) | 60.01 | 59.98 | 60.03 |
| MultiWOZ (%) | 59.28 | 59.28 | 59.22 |
| MSC (%) | 8.60 | 8.72 | 8.74 |
| QMSum (%) | 48.38 | 47.68 | 48.52 |
| Five-task mean (%) | 49.60 | 49.62 | 49.82 |
| PushT recall RMSE (lower is better) | 13.46 | 13.47 | 13.41 |

PCGrad improved four-step order by 10.0, 4.4 and 13.2 points across
the three seeds. Its largest single drop on the five original validation
tasks was 0.29 points. GradNorm lost 0.84 points on QMSum for two seeds.
The small difference in effect accuracy was inconsistent across seeds.

The AdamW control reproduced the previous four-step order scores exactly.
For seed 41, GRID accuracy differed by 0.20 points from the previous run,
exceeding the 0.10-point replay tolerance. Comparisons here use the new
control. These validation scores do not establish parity with the original
pre-production checkpoint.

### PCGrad without a reference trajectory

The calibrated Joint Continuous and Transformer each receive 1,200
updates with all 11 objectives. The shared core and new parameters use
an initial learning rate of 0.0004, other trainable parameters 0.000003.
Empty and populated dialogue fields have equal loss weight. Both models
use PCGrad on their shared core, global clipping and AdamW. These are
the final weights without interpolation or matching to recorded steps.
Joint retains its adaptive halt objective. The models have 8,485,868
and 8,597,994 parameters respectively, including training heads.

| Test accuracy (%) | Joint before | Joint after | Transformer before | Transformer after |
|---|---:|---:|---:|---:|
| GRID | 79.63 | 79.43 | 79.83 | 79.93 |
| Audio only | 80.10 | 80.17 | 81.27 | 81.13 |
| Video only | 4.17 | 4.47 | 3.20 | 3.57 |
| GQA | 59.79 | 59.78 | 59.51 | 59.28 |
| MultiWOZ | 61.76 | 64.98 | 51.65 | 60.47 |
| Populated fields | 80.90 | 78.52 | 81.60 | 74.32 |
| False fills on empty fields (lower is better) | 3.61 | 2.12 | 7.36 | 2.47 |
| MSC | 9.84 | 9.61 | 9.39 | 9.47 |
| QMSum | 46.04 | 47.54 | 44.95 | 42.35 |
| Five-task mean | 51.41 | 52.27 | 49.07 | 50.30 |
| USPS per operation | 83.65 | 82.68 | 74.47 | 73.93 |
| USPS all four | 65.73 | 63.37 | 49.00 | 47.66 |
| Image pairs | 68.94 | 66.64 | 53.96 | 53.91 |
| Mixed image and touch | 38.81 | 37.72 | 26.84 | 27.45 |
| Touch only | 23.91 | 23.40 | 16.85 | 17.22 |

The added readouts use the same test examples for both models.
Core substitutions keep the trained encoders and order readout.
PushT uses a fresh ridge probe for each core. Lower RMSE is better.

| Test metric | Joint | Transformer |
|---|---:|---:|
| Order after 4 steps (%) | 79.83 | 52.90 |
| With original core (%) | 50.33 | 50.20 |
| With random core (%) | 49.93 | 50.00 |
| Order after 8 steps (%) | 66.50 | 51.80 |
| Effect after 1 window (%) | 55.53 | 56.00 |
| Effect after 2 windows (%) | 53.10 | 54.25 |
| PushT recall RMSE | 13.73 | 14.62 |
| With original core, RMSE | 14.52 | 14.35 |
| With random core, RMSE | 13.80 | 14.19 |
| ALOHA displacement RMSE | 0.0565 | 0.0477 |
| SO-101 displacement RMSE | 4.63 | 3.80 |

Joint validation controls vary one setting at a time. The sum column
uses ordinary gradient addition with equal field weights. The last
column restores the previous empty-field weight while keeping PCGrad.

| Validation metric (%) | PCGrad | Sum | PCGrad, empty weight 0.12 |
|---|---:|---:|---:|
| Order after 4 steps | 76.67 | 69.53 | 76.53 |
| Order after 8 steps | 62.67 | 59.53 | 63.87 |
| MultiWOZ | 66.96 | 67.01 | 59.35 |
| Populated fields | 81.16 | 81.16 | 87.66 |
| False fills (lower is better) | 2.17 | 2.16 | 6.22 |
| Five-task mean | 51.18 | 51.29 | 49.76 |

The five-task mean increased on each seed for Joint. Compared with
the starting Joint model, exact dialogue states improved while accuracy
on populated fields fell. Accuracy also declined on image pairs and on
getting all four USPS operations correct.

In an additional four-step order check, a linear readout fitted again
on training examples scored 79.37% with the trained Joint core, 50.10%
with its original core and 50.37% with a random core. Removing either
sensor gave 50% with the trained readout. Order was explicitly trained
at four steps. The eight-step delay was evaluated without further fitting.
PushT recall error improved by less than 1% over a random Joint core.
These datasets have been used in earlier experiments.

### Frozen teachers and cross-dataset transfer

Starting from the PCGrad endpoints above, each model receives 400 more
updates with all 11 objectives. The core and new components use an initial
rate of 0.00006. The other trainable parameters use 0.000003. The frozen
teacher is the corresponding supervised model before continuation. It
provides arithmetic predictions on clean training pairs and dialogue
probabilities on populated training fields. The control receives the same
updates without these extra targets. The audiovisual EMA teacher remains
in every run. Neither teacher is needed for inference.

| Test accuracy (%) | Joint before these updates | Joint control | Joint with teacher | Transformer with teacher |
|---|---:|---:|---:|---:|
| Five-task mean | 52.27 | 52.19 | 52.10 | 50.10 |
| MultiWOZ | 64.98 | 65.06 | 64.61 | 58.99 |
| Populated fields | 78.52 | 78.35 | 79.19 | 78.08 |
| USPS per operation | 82.68 | 82.55 | 82.76 | 74.60 |
| USPS all four | 63.37 | 63.09 | 63.70 | 49.02 |
| Image pairs | 66.64 | 66.85 | 67.99 | 54.12 |
| Image and touch | 37.72 | 37.77 | 37.72 | 27.66 |
| Touch only | 23.40 | 23.33 | 23.66 | 17.27 |
| GRID order after 4 steps | 79.83 | 80.10 | 79.97 | 53.83 |
| GRID order after 8 steps | 66.50 | 66.73 | 66.90 | 52.50 |
| Effect after 2 windows | 53.10 | 52.88 | 52.78 | 54.47 |

The two extra targets improved populated fields and arithmetic relative
to the control. Both measures remained below the initial supervised
Joint scores of 80.90% on populated fields and 65.73% on all four
USPS operations. PushT recall RMSE was 13.74 with the trained Joint
core and 13.83 with a random replacement.

The following datasets were evaluated without fitting or calibration.
For [Optdigits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits),
6,264 balanced pairs reuse images from the 1,797-image test split.
The two input transforms are bilinear resizing and the standard Joint
digit normalization. Scores average four operations.

For [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc),
four clips per actor form two disjoint video/audio pairs. Each pair
has four balanced order variants. Clips are resampled to the GRID input
length. Chance is 50%.

| External accuracy (%) | Joint before these updates | Joint control | Joint with teacher | Transformer with teacher |
|---|---:|---:|---:|---:|
| Optdigits resized | 17.04 | 17.08 | 16.94 | 15.85 |
| Optdigits normalized | 35.58 | 35.43 | 35.57 | 25.92 |
| CREMA-D order after 4 steps | 40.80 | 39.65 | 39.70 | 50.05 |
| CREMA-D order after 8 steps | 48.35 | 48.72 | 48.95 | 50.27 |

The 95% bootstrap interval for Joint with the frozen teacher on four-step
CREMA-D order was 35.76–43.68% (10,000 resamples of 91 actors after
averaging seeds). Either sensor alone scored 50%. In an exploratory
crossover, GRID video with CREMA-D audio scored 71.70%, while CREMA-D
video with GRID audio scored 37.77%. On 74 pairs long enough for both
windows at the original playback speed, Joint scored 45.16% at that
speed and 41.22% after resampling to a common duration.

### Order controls across speech datasets

Starting from the 1,200-update PCGrad checkpoints, the models train
for 800 more updates with the original 11 objectives and frozen teacher
targets. The order loss averages the original GRID task and a second
task using adjacent interior windows. Each mixed batch for this second
task contains eight GRID and eight CREMA-D pairs. The GRID control uses
16 GRID pairs. The two clips in each pair come from the same speaker.
The label says whether the two orders agree across video and audio.

Within a window, temporal centering and binary ranks conditional on the
two preceding signs give every frame equal numbers of both signs. The
first two lag difference energies are constant. All four orientations
occur equally often. This removes these specific cues. Wider statistical
probes can still use spatial and spectral patterns.

[RAVDESS](https://zenodo.org/records/1188976) is excluded from training
and alignment. Eight speech clips per actor give 96 disjoint pairs from
24 actors and 384 orientations. CREMA-D evaluation uses 11 excluded
actors from the same development corpus.

| Adjacent order accuracy after 4 steps (%) | GRID | CREMA-D | RAVDESS |
|---|---:|---:|---:|
| Joint before | 49.98 | 48.48 | 48.96 |
| Joint, GRID only for order | 50.30 | 49.24 | 50.26 |
| Joint, two sources | 50.82 | 51.52 | 48.70 |
| Transformer, two sources | 50.15 | 48.11 | 48.61 |
| Joint, random core | 50.02 | 49.62 | 49.74 |
| Joint, untrained replacement encoders | 50.07 | 50.00 | 50.26 |
| Joint, aligned video replacement | 50.68 | 51.14 | 48.00 |
| Joint, aligned audio replacement | 49.78 | 48.86 | 49.31 |
| Joint, both aligned replacements | 50.55 | 50.00 | 47.48 |

Replacement encoders use a different video convolutional network and a
temporal audio convolutional network. Only these encoders are fitted,
using paired training embeddings for 800 updates without order labels.
The core and linear readout remain frozen.

| Test accuracy (%) | Joint before | Joint, GRID order | Joint, mixed order | Transformer, mixed order |
|---|---:|---:|---:|---:|
| Original GRID order, 4 steps | 79.83 | 81.63 | 81.73 | 53.97 |
| Original GRID order, 8 steps | 66.50 | 70.60 | 70.50 | 52.30 |
| Five-task mean | 52.27 | 52.03 | 52.01 | 49.91 |
| MultiWOZ populated fields | 78.52 | 79.48 | 79.49 | 78.31 |
| USPS all four | 63.37 | 64.83 | 64.80 | 49.19 |
| Image and touch | 37.72 | 38.03 | 38.03 | 27.88 |

On the original GRID task, a separate pair of replacement encoders
aligned on original GRID training inputs scored 82.23% together versus
50.40% before alignment and 81.73% with the original sensors.

On adjacent RAVDESS windows the mixed Joint score was 48.70% (95%
interval 45.66–51.65%, 10,000 actor bootstrap samples after averaging
seeds). A linear probe using additional spatial, spectral and temporal
statistics scored 47.92% and a small nonlinear probe scored 56.25%.
Giving equal weight to all four combinations of the linear probe's
binary direction predictions gave Joint 49.98%.

On the same GRID pairs with windows 0 and 4, the mixed Joint model
scored 79.00% before the binary transformation and 51.77% after it.
The transformation may also remove useful information. This comparison
does not identify which features the original model used.

### Controlled audiovisual transitions

Each channel moves one step clockwise or counterclockwise on a
three-state cycle. Two video events precede two audio events with
two blank steps between channels. After four more blank steps, the
model predicts whether the directions agree. The inputs are synthetic
binary patterns with the same dimensions as the speech inputs.
A fixed block identifies the state exactly. A quarter of the blocks
carry random patterns. The test reuses all 36 transition combinations
with 100 new noise draws. This tests a fixed rule under new noise.
Generalization to unseen rules remains untested.

Each run continues the corresponding two-source checkpoint for 800
updates, retaining the previous objectives and assigning half the
order loss to this task. Values are percentages averaged over seeds
17, 29 and 41. Removing any one event or either channel gives 50%
by construction and in evaluation.

| Accuracy | Joint | Transformer |
|---|---:|---:|
| Agreement before training | 49.90 | 50.02 |
| Agreement after training | 50.05 | 50.06 |
| Starting core restored, trained sensors and readout | 50.23 | 50.06 |
| Random core, trained sensors and readout | 49.95 | 50.00 |
| Agreement with half the blocks randomized | 49.87 | 50.21 |
| Original GRID order after training | 82.27 | 54.80 |
| Five-task mean after training | 52.23 | 49.61 |

Separate controls freeze the starting sensors and update only the
core and linear readout for 800 steps. Video and audio direction
use separately trained checkpoints with the other channel blank.
The last two direction rows restore the starting core while keeping
the corresponding trained readout.

| Isolated task | Joint | Transformer |
|---|---:|---:|
| Agreement | 50.07 | 50.18 |
| Agreement with progressively varied starting states | 50.44 | 50.05 |
| Video direction | 92.22 | 96.89 |
| Audio direction | 98.94 | 99.89 |
| Video direction, starting core | 49.44 | 50.50 |
| Audio direction, starting core | 51.50 | 49.50 |

A second joint training condition assigns half the synthetic loss
to agreement and a quarter to each direction with the other channel
blank. All three predictions use the same head. This adds training
examples per step. Both conditions below use the same fresh noise.

| Shared readout | Joint | Transformer |
|---|---:|---:|
| Agreement without direction targets | 49.97 | 50.04 |
| Agreement with direction targets | 50.03 | 50.06 |
| Video direction with direction targets | 47.94 | 49.11 |
| Audio direction with direction targets | 86.56 | 79.22 |

Ridge classifiers fitted on separate noise draws measure how well
video direction can be read from the frozen outputs of the first
training condition. Each column uses a separate fit. Silent trials
zero the audio embeddings and preserve timing.

| Video direction probe | After video | Before audio | After audio interval | At answer |
|---|---:|---:|---:|---:|
| Joint, paired | 77.39 | 77.44 | 55.87 | 54.81 |
| Joint, silent | 77.39 | 77.44 | 78.72 | 74.11 |
| Transformer, paired | 55.67 | 55.06 | 49.86 | 50.07 |
| Transformer, silent | 55.67 | 55.06 | 55.39 | 56.94 |

In Joint, the final video memory before Exchange was identical with
and without audio. With audio present, the following probes read the
final video slot at different stages, then both adaptive output slots.
These stage probes use FP32. The penalty is relative to the mean diagonal of the centered Gram
matrix. Lower linear accuracy does not establish information loss.

| Ridge penalty | Before Exchange | One round | Two rounds | Adaptive | Adaptive, both slots |
|---|---:|---:|---:|---:|---:|
| 0.001 | 65.50 | 55.56 | 54.27 | 53.40 | 54.84 |
| 0.000001 | 71.11 | 55.49 | 54.30 | 53.57 | 54.27 |

Separate nonlinear probes predict agreement from both final Joint
slots with the model frozen. Each probe uses 256 hidden units, GELU,
training-set standardization and 800 AdamW updates on 400 noise draws.
Paired probes share initial weights and batches. Test accuracy on
100 fresh noise draws measures what the probes can learn from each
representation. These probes are absent from the model at inference.

| Agreement probe | Seed 17 | Seed 29 | Seed 41 | Mean |
|---|---:|---:|---:|---:|
| Before Exchange | 77.17 | 79.94 | 70.92 | 76.01 |
| After adaptive Exchange | 52.11 | 53.56 | 50.25 | 51.97 |

### Recurrent memory for exchanged signals

A second GRU receives each normalized local state, the mean of the
normalized slots and the normalized change produced by Exchange.
A zero-initialized projection adds its output to the adaptive readout.
The original slot memories remain separate. Both experimental variants
have 8,699,628 parameters. One resets the second GRU at each step.
The other carries its state across steps.

Both start from the same two-source Joint weights and use the same
800 updates, tasks and data schedule as direct agreement training.
All four models are scored on the same 100 new noise draws and 36
transition combinations per draw. Values are percentages averaged over
three seeds. The first two columns give delays in blank steps.
The higher-noise condition randomizes half the blocks at delay four.

| Model | 4 steps | 8 steps | Higher noise | GRID order | Five-task mean |
|---|---:|---:|---:|---:|
| Joint | 49.98 | 50.32 | 49.79 | 82.27 | 52.23 |
| Transformer | 50.05 | 49.99 | 49.98 | 54.80 | 49.61 |
| Joint with reset | 49.95 | 50.11 | 49.79 | 82.33 | 52.25 |
| Joint with carry | 50.15 | 49.80 | 49.73 | 82.20 | 52.24 |

Nonlinear probes trained as above on frozen features give the
following agreement accuracy. The output column includes the new
projection. The probes are used only for evaluation.

| Joint variant | Before Exchange | After Exchange | Second GRU | Output |
|---|---:|---:|---:|---:|
| Reset | 75.94 | 52.31 | 56.33 | 52.12 |
| Carry | 76.06 | 52.01 | 68.49 | 51.96 |

A separate experiment freezes the directly trained Joint, including
its original linear readout. Only the second GRU and its projection
train. The 800-update condition uses 400 training noise draws. The
3,200-update condition uses 1,600 draws and adds a squared penalty
on changes to the outputs for original and delayed GRID training
inputs. Both use AdamW at 0.001. Duration, data volume and the penalty
change together. These conditions have no matched Transformer run.

| Frozen Joint, fresh noise | Reset | Carry | Carry disabled at evaluation |
|---|---:|---:|---:|
| 800 updates | 52.07 | 68.51 | 50.05 |
| 3,200 updates with GRID replay | 62.94 | 96.56 | 49.96 |

For the longer carry run, a single multiplier on the projection
is shared by all tasks and seeds. Validation on 200 fresh noise draws
selected 0.125, the smallest tested multiplier reaching 90% on every
seed. The following FP32 results use another 100 draws. The previous
tasks reuse their established test sets. USPS requires all four
arithmetic outputs to be correct.

| Model | 4 steps | 8 steps | Higher noise | GRID 4 | GRID 8 | Five-task mean | USPS all four |
|---|---:|---:|---:|---:|---:|---:|---:|
| Starting Joint | 50.08 | 50.03 | 50.08 | 82.27 | 74.40 | 52.20 | 65.18 |
| Reset | 62.67 | 50.03 | 52.69 | 81.83 | 57.20 | 50.97 | 0.08 |
| Carry | 95.61 | 95.06 | 69.44 | 80.03 | 57.33 | 51.33 | 5.83 |
| Carry, scaled | 95.53 | 94.77 | 68.81 | 82.27 | 70.73 | 52.15 | 55.45 |

Scaled agreement by seed was 97.03%, 98.39% and
91.17%. Disabling recurrent carry at evaluation reduced
the mean to 50.09%. The gain is specific to the controlled
task. Accuracy drops on longer GRID delays and USPS arithmetic.

### Arithmetic retention and transfer to recorded speech

The history difference subtracts the output of the same communication
GRU with empty memory from its output with prior memory. Only the
difference enters the residual projection. It is zero on one-step
inputs, including the arithmetic tasks. Recurrent state updates remain
unchanged. No task identifier selects the correction.

The projection fit uses least squares to retain the synthetic training
correction and suppress corrections on training examples from USPS and
GRID, including delays of four and eight steps. All other parameters
stay frozen. The starting Joint is the model before the second GRU.
Results average seeds 17, 29 and 41. The synthetic test uses 100 fresh
noise draws. USPS requires all four outputs correct. Mixed averages the
two image and touch orders over operations.

| Model | Synthetic 4 | Synthetic 8 | USPS | Mixed | GRID 4 | GRID 8 | Five-task mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Starting Joint | 50.01 | 49.75 | 65.18 | 38.34 | 82.27 | 74.40 | 52.20 |
| Scaled recurrent memory | 95.45 | 95.00 | 55.45 | 37.38 | 82.27 | 70.73 | 52.15 |
| Projection fit | 95.39 | 94.76 | 63.78 | 38.24 | 82.23 | 70.87 | 52.20 |
| History difference | 95.23 | 94.73 | 65.18 | 38.34 | 82.03 | 70.03 | 52.20 |
| History difference with fit | 95.33 | 94.86 | 65.18 | 38.34 | 82.07 | 70.33 | 52.18 |

For transfer, windows 0, 2 and 4 of a recording serve as the three
states of the same cycle. Each pair uses video from one clip and
audio from another clip by the same speaker. The test enumerates
all 36 combinations of starting states and directions. The original
sensors receive no window indices. These are constructed transitions
on recorded inputs. All three datasets have been evaluated previously.

| Direct cycle accuracy (%) | GRID | CREMA-D | RAVDESS |
|---|---:|---:|---:|
| Starting Joint | 49.97 | 49.54 | 49.59 |
| Scaled recurrent memory | 49.89 | 49.45 | 49.72 |
| Projection fit | 49.81 | 49.37 | 49.66 |
| History difference | 49.88 | 49.62 | 49.73 |
| History difference with fit | 49.90 | 49.41 | 49.68 |

A separate diagnostic trains copies of the video and audio encoders
for 800 updates on GRID training speakers. Window positions specify
the target synthetic state centroids. This supplies a known mapping
without exposing paired answers. The history-difference model with
the fitted projection and its readout stay frozen. In single-channel
controls, the other channel receives the exact synthetic centroid.
Retention scores above use the original sensors.

| Dataset | Both recorded | Carry disabled | Recorded video + ideal audio | Ideal video + recorded audio |
|---|---:|---:|---:|---:|
| GRID | 54.06 | 50.08 | 55.63 | 86.66 |
| CREMA-D | 50.21 | 50.21 | 47.73 | 59.76 |
| RAVDESS | 49.69 | 49.80 | 48.95 | 63.67 |

Single-step arithmetic matches the starting model. Longer GRID delays
still regress. The direct cycle test remains near chance. With both
recorded channels, supervised sensor alignment did not reliably transfer
the rule across datasets.

### Matching cross-slot effects on GRID

Only a copy of the video encoder trains. The Joint core, recurrent
memory, audio encoder and readouts stay frozen. Each condition uses
800 AdamW updates on the same batches of 32 clips. GRID speakers
are split 8/2/2. Results average seeds 17, 29 and 41.

For each intervention, the video prediction or target replaces one
slot at one time in the same recorded context. The effect measures
changes to the other slot now and one step later when available.
The reference is an empty slot. Each of the two Exchange rounds
uses a fixed 16-dimensional subspace estimated from training effects
predictable from the original video features. The loss compares
direction and magnitude. Combined losses scale each term by its
initial value. Exploratory centered runs use the training mean event
as reference. Evaluation uses the original adaptive depth.

For speech, video predicts native audio features from synchronized
windows. Adaptation uses no transcripts. The starting model has
already had supervised training. At test time video alone occupies
the audio slot. Exact match requires all three words. The native
video path scores 5.00% and real audio scores 79.93%.
The shuffle control exchanges clips within speakers. The effect
loss column uses the original empty reference for every row.

| Video in audio slot | Exact (%) | Per word (%) | Shuffled exact (%) | Effect loss |
|---|---:|---:|---:|---:|
| Unadapted video | 2.43 | 27.03 | 1.43 | 0.7732 |
| Embedding | 4.63 | 35.09 | 1.67 | 0.1846 |
| Effect | 3.77 | 32.52 | 1.50 | 0.1518 |
| Embedding + effect | 3.93 | 34.32 | 1.57 | 0.1629 |
| Centered effect | 3.47 | 33.38 | 1.77 | 0.1667 |
| Embedding + centered effect | 3.77 | 34.00 | 1.87 | 0.1718 |

For the cycle task, the target is a synthetic video centroid chosen
by window position. This supplies a known mapping. The audio encoder
is the previously aligned copy. The embedding control is retrained
with only video gradients. The full model uses its original sensors
outside these diagnostics.

| Cycle accuracy (%) | GRID | GRID without carry | CREMA-D | RAVDESS |
|---|---:|---:|---:|---:|
| Unadapted video | 50.40 | 50.02 | 50.55 | 49.36 |
| Embedding | 55.46 | 50.13 | 50.76 | 49.59 |
| Effect | 50.00 | 50.02 | 49.49 | 49.96 |
| Embedding + effect | 54.17 | 49.98 | 49.96 | 50.25 |
| Centered effect | 54.37 | 49.79 | 50.67 | 50.12 |
| Embedding + centered effect | 55.88 | 50.05 | 49.96 | 50.65 |

On the cycle task, substituting the same training mean at every
position gives an effect loss of 0.0040. The effect-only encoder
scores 0.0014, compared with 0.0020 after rotating its predictions
among windows of each clip. A small effect loss alone is insufficient
evidence of correct downstream decisions.

### Paired event substitution on frozen Joint

The same video adaptation protocol now compares two recorded windows
from a clip in the same slot and context. Each window is paired with
the next selected window, wrapping at the end. Each round's projection
is refitted on training differences. Speech uses synchronized audio.
The cycle task retains its known mapping to synthetic phase centroids.
The embedding and empty-slot rows are the controls above.

| Loss | Speech exact (%) | Per word (%) | Shuffled exact (%) | GRID cycle (%) | Without carry (%) | CREMA-D (%) | RAVDESS (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Embedding | 4.63 | 35.09 | 1.67 | 55.46 | 50.13 | 50.76 | 49.59 |
| Empty-slot effect | 3.77 | 32.52 | 1.50 | 50.00 | 50.02 | 49.49 | 49.96 |
| Embedding + empty-slot effect | 3.93 | 34.32 | 1.57 | 54.17 | 49.98 | 49.96 | 50.25 |
| Paired effect | 3.03 | 30.08 | 1.73 | 51.93 | 49.90 | 50.17 | 50.30 |
| Embedding + paired effect | 4.40 | 33.63 | 2.20 | 58.61 | 50.11 | 50.13 | 50.01 |
| Embedding + rotated pairs | — | — | — | 55.01 | 49.94 | 50.29 | 49.96 |

Rotating student windows by one position during training changes
only the paired term. With matched pairs the combined loss improved
GRID cycle accuracy over embeddings by 1.02, 5.82, 2.63 percentage
points in seed order. Accuracy stayed near chance on both external
corpora. Speech exact match did not improve.

### Self-supervised paired effects on GRID

Fresh audio and video encoders train with the recurrent Joint core
and its history correction at two fixed Exchange rounds. No pretrained
weights are loaded. Each trained condition uses 600 AdamW steps of
128 clips. The 3,997 training clips and 1,000 test clips have disjoint
speakers. Results average seeds 17, 29 and 41.

SSL0 uses random weights. SSL1 uses all training transcripts. SSL2
matches pooled states of an exponential moving average teacher.
SSL3 predicts teacher states at three consecutive masked windows
out of six. SSL2–6 also drop one sensor on 30% of clips and penalize
low feature variance. SSL4 adds adjacent state differences, SSL5 adds
paired effects, and SSL6 adds both. Paired effects compare changes
in the other slot now and one window later, using adjacent events
from opposite sensors in a shared teacher context. The direction
and magnitude losses use the full output of each round.

Frozen ridge probes predict three words from all six windows.
Columns give exact match (%) by fraction of probe labels. Mean
weights fractions equally. Reset restores the initial core, retains
trained sensors and refits the probe. Audio and video use separate
probes. A→V applies the audio probe to video without refitting.

| Joint | 1% | 5% | 10% | 100% | Mean | Reset | Audio | Video | A→V |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SSL0 | 3.03 | 4.97 | 7.17 | 21.70 | 9.22 | 9.22 | 13.50 | 1.95 | 1.63 |
| SSL1 | 54.23 | 54.57 | 55.10 | 57.03 | 55.23 | 37.13 | 59.98 | 1.94 | 1.77 |
| SSL2 | 3.00 | 5.30 | 7.43 | 18.03 | 8.44 | 9.17 | 11.18 | 2.03 | 1.59 |
| SSL3 | 3.13 | 5.63 | 7.50 | 19.20 | 8.87 | 10.44 | 12.97 | 2.21 | 1.62 |
| SSL4 | 2.77 | 6.53 | 9.30 | 24.70 | 10.83 | 12.29 | 15.05 | 2.16 | 1.87 |
| SSL5 | 3.67 | 7.77 | 12.27 | 31.20 | 13.73 | 13.95 | 18.16 | 3.25 | 1.58 |
| SSL6 | 3.20 | 7.47 | 9.73 | 28.50 | 12.23 | 12.65 | 17.98 | 3.00 | 1.59 |
| SSL5 separate context | 3.17 | 7.33 | 11.17 | 28.63 | 12.58 | 12.76 | 16.78 | 3.14 | 1.43 |
| Separate context, reversed pair | 3.30 | 7.77 | 10.53 | 27.43 | 12.26 | 13.18 | 16.72 | 3.13 | 1.68 |
| SSL5 frozen from start | 2.80 | 6.90 | 11.07 | 23.60 | 11.09 | 11.09 | 13.88 | 3.33 | 1.59 |

The standard context retains the teacher event in the other slot,
so the teacher can see a duplicate. The separate-context control
rotates contexts across the batch. The reversed control additionally
swaps the student's pair. The frozen control keeps the initial
core fixed throughout SSL5 training. These are exploratory controls.

The paired term improved mean exact match over SSL3 by 4.80, 4.25
and 5.53 percentage points across seeds. Freezing the core from
the start reduced accuracy, but resetting it after training and
refitting the probe preserved the gain. The separate-context
advantage over reversed pairs was only 0.32 points on average.
These probes do not establish that the trained core is necessary
at inference.

| Mean audiovisual exact (%) | Core parameters | SSL3 | SSL4 | SSL5 | SSL6 |
|---|---:|---:|---:|---:|---:|
| Joint | 597,762 | 8.87 | 10.83 | 13.73 | 12.23 |
| Transformer | 496,128 | 10.11 | 11.74 | 13.93 | 13.37 |
| GRU | 789,504 | 3.58 | 6.16 | 11.43 | 10.64 |

The controls match batches and updates. Transformer and GRU use
only their final layer for the paired loss. Compute is not matched.

| Joint diagnostics | Rank | Effect norm | Shuffled AV (%) | Gap R² | Order (%) |
|---|---:|---:|---:|---:|---:|
| SSL0 | 80.21 | 0.33 | 1.70 | -0.22 | 99.70 |
| SSL1 | 7.93 | 2.53 | 1.67 | -0.06 | 98.83 |
| SSL2 | 6.19 | 0.24 | 2.03 | -0.07 | 99.53 |
| SSL3 | 11.26 | 0.35 | 1.80 | -0.08 | 99.78 |
| SSL4 | 22.20 | 0.47 | 1.90 | -0.11 | 99.83 |
| SSL5 | 27.13 | 0.29 | 2.43 | -0.14 | 99.88 |
| SSL6 | 27.81 | 0.33 | 2.10 | -0.15 | 99.90 |

Diagnostics use the full probe training split. Rank is the entropy
effective rank of final states. Effect norm averages paired changes
in the other slot. Shuffling reassigns audio within test speakers.
Gap R² measures prediction of mean sensor features in the two hidden
middle windows relative to the training mean. Order distinguishes
original from reversed window order. Random features already nearly
solve this last probe, so it provides little evidence of reasoning.

### Next-window prediction with frozen sensors

A recording supplies only audio or only video. The model predicts
the opposite sensor's next embedding from the current output of its
empty slot minus the output on blank input. There is no trainable
readout. Cosine similarity ranks the actual target against a different
recording at the same time index from the same speaker. Both targets
are centered by training position. Ties count half. Chance is 50%.

Each run uses 600 AdamW steps on 128 GRID clips, alternating sensors,
with no transcripts. Scores average both directions, five prefix
lengths, 1,000 clips from two held-out speakers and seeds 17, 29 and
41. Joint uses two fixed rounds. The supervised starting point is
the fitted history-difference model. The SSL5 rows continue from
the self-supervised models above.

| Starting point and trainable part | Before (%) | After (%) | Random core (%) | Restore Exchange (%) | Block messages (%) | Latest only (%) |
|---|---:|---:|---:|---:|---:|---:|
| Supervised Joint, core | 49.99 | 55.57 | 50.50 | 52.84 | 52.24 | 53.97 |
| Supervised Joint, Exchange only | 49.99 | 55.06 | 50.50 | 49.99 | 49.90 | 53.43 |
| SSL5 Joint, core | 49.77 | 58.10 | 50.26 | 54.16 | 52.71 | 54.92 |
| SSL5 Joint, Exchange only | 49.77 | 57.12 | 50.26 | 49.77 | 49.93 | 55.15 |
| SSL5 Transformer, core | 49.58 | 57.42 | 50.28 | — | — | 55.09 |
| Fresh Joint, SSL5 Joint sensors | 50.25 | 58.14 | 50.26 | 54.99 | 53.56 | 55.90 |
| Fresh Transformer, SSL5 Joint sensors | 49.90 | 57.06 | 50.20 | — | — | 55.10 |

Restoring the entire starting core reproduces the initial score.
Restoring Exchange replaces the whole block, including its local
feed-forward layers. Blocking messages processes slots independently
inside Exchange while retaining the shared mean in recurrent memory.
With messages blocked throughout training and evaluation, supervised
Joint reached 53.62% and SSL5 Joint reached 55.01%. Training on mismatched
same-speaker targets instead gave 50.83% and 50.93% with messages enabled.

Latest only restarts the stream. In a separate checkpoint evaluation,
replacing only earlier windows with another clip from the same speaker
while keeping position and latest input reduced SSL5 Joint from
58.08% to 57.03%. With the original adaptive depth the supervised
model scored 54.71% after core training and 54.41% after Exchange-only
training. Fresh cores share the same frozen Joint sensors, training
batches and update count. Parameter counts and compute differ.

Retention uses the original heads and adaptive depth. USPS requires
all four operations correct. The synthetic and delayed GRID tasks
use the previous transition and order protocols.

| Supervised Joint | Speech (%) | Five-task mean (%) | USPS (%) | Synthetic (%) | GRID delay 8 (%) |
|---|---:|---:|---:|---:|---:|
| Before | 79.37 | 52.18 | 65.18 | 95.33 | 70.33 |
| Core updated | 27.23 | 38.92 | 0.00 | 50.43 | 49.30 |
| Exchange updated | 78.97 | 51.75 | 0.28 | 68.38 | 62.87 |

The fixed readout detects useful cross-slot communication. The
alternative memory path also learned above chance. Both updates
severely degraded arithmetic with the existing readout.

### Forecasting with a frozen teacher and gradient projection

The fitted history-difference model starts each run. Sensors,
readouts and stopping weights stay frozen. The forecast objective
and GRID batches follow the preceding experiment. Each run uses
600 AdamW updates with zero weight decay and a base rate of 0.00001.
The forecast-only control uses this same base rate. Scores are percentages
averaged across seeds 17, 29 and 41.

The frozen teacher supplies training targets for arithmetic, delayed
transitions and one rotating task from the original five. Matching
uses adaptive hidden states and, for arithmetic and transitions,
the existing readouts. PCGrad projects conflicting gradients across
these three objectives and forecasting. Evaluation loads only the
student core into the original model.

The exploratory variants cap each retention gradient at half the
forecast gradient norm before projection. Fast memory uses 0.0003
for the communication GRU and its projection. The memory-only
control freezes all remaining weights. Video replay adds a fifth
objective to the capped fast-memory variant, matching teacher
speech logits with audio removed on 48 training clips per step.

Fixed and adaptive measure next-window ranking at two rounds and
with the original stopping policy. Synthetic and GRID columns give
accuracy at delays of four and eight. Off removes recurrent carry
on the four-step synthetic test.

| Training | Fixed | Adaptive | Synthetic 4 | Synthetic 8 | Off | GRID 4 | GRID 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Starting Joint | 50.00 | 50.10 | 95.33 | 94.86 | 50.01 | 82.07 | 70.33 |
| Forecast only | 50.99 | 50.86 | 64.34 | 63.71 | 49.97 | 76.43 | 62.80 |
| Teacher | 49.94 | 50.08 | 95.28 | 94.88 | 50.24 | 82.07 | 70.50 |
| Teacher + PCGrad | 50.14 | 50.21 | 95.47 | 95.02 | 50.19 | 81.97 | 70.53 |
| Capped PCGrad | 50.63 | 50.58 | 95.31 | 94.81 | 49.67 | 81.43 | 71.73 |
| Capped + fast memory | 53.46 | 53.42 | 95.39 | 94.68 | 49.78 | 81.53 | 69.70 |
| Capped + memory only | 51.97 | 51.87 | 95.49 | 94.80 | 50.01 | 82.17 | 70.73 |
| Fast memory + video replay | 53.16 | 53.12 | 95.38 | 94.57 | 49.85 | 81.80 | 71.00 |

| Training | Speech | Audio | Video | GQA | MultiWOZ | MSC | QMSum | Mean of five | USPS all four | Mixed per operation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Starting Joint | 79.37 | 79.93 | 5.00 | 59.74 | 64.72 | 9.64 | 47.40 | 52.18 | 65.18 | 38.34 |
| Forecast only | 76.43 | 75.33 | 4.30 | 59.71 | 64.73 | 9.75 | 47.68 | 51.66 | 54.50 | 36.57 |
| Teacher | 79.47 | 79.93 | 5.13 | 59.71 | 64.71 | 9.64 | 47.40 | 52.19 | 65.26 | 38.28 |
| Teacher + PCGrad | 79.60 | 79.93 | 5.30 | 59.75 | 64.70 | 9.62 | 47.68 | 52.27 | 65.21 | 38.31 |
| Capped PCGrad | 79.93 | 80.27 | 5.07 | 59.71 | 64.65 | 9.62 | 47.54 | 52.29 | 65.30 | 38.39 |
| Capped + fast memory | 79.43 | 79.70 | 3.63 | 59.70 | 64.72 | 9.60 | 47.68 | 52.23 | 65.42 | 38.31 |
| Capped + memory only | 79.40 | 80.00 | 3.80 | 59.74 | 64.66 | 9.61 | 47.68 | 52.22 | 65.18 | 38.34 |
| Fast memory + video replay | 79.60 | 79.63 | 5.00 | 59.71 | 64.62 | 9.56 | 47.68 | 52.23 | 65.31 | 38.19 |

The retention threshold allows at most one percentage point of
mean loss per original metric, including both delays, and requires
a carry advantage above 20 points. Each forecast mode must improve
by more than two points on average with positive gains in all seeds.
The speakers and test sets have been used in prior experiments.

Only fast memory with video replay met all thresholds. Adaptive
ranking improved by 2.54, 2.65 and 3.88 percentage points in seed
order. Video replay was added after observing a visual regression
on this same evaluation, so independent replication is needed.

### Sequential learning and transfer to LRS3

Joint continues from the fast-memory model with video replay.
The corresponding Transformer starts from the supervised transition
benchmark and receives the same forecast training, using its final
layer at the higher rate. Each system keeps its own frozen sensors
and readouts. This compares systems with different target embeddings,
not isolated cores. Each stage uses 600 updates of 128 GRID clips.
The previous model teaches retention, including its predictions on
earlier stages. Inference uses only the student.

With one sensor visible, the stages target the opposite sensor one
window ahead, at the same time, then one window back. Recall reads
after a blank tick following each observation. The current and future
tasks share an output and have no task selector. GRID ranks the true
target against another clip of the same speaker at the same position.
Scores average both directions and seeds 17, 29 and 41. Joint uses
adaptive depth. Chance is 50% on all ranking tasks.

| System and latest stage | Forecast | Current | Recall | Five-task mean | USPS all four | Synthetic 4 | GRID order 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint, initial | 50.10 | 49.94 | 50.14 | 52.18 | 65.18 | 95.33 | 70.33 |
| Joint, forecast | 53.12 | 49.83 | 50.10 | 52.23 | 65.31 | 95.38 | 71.00 |
| Joint, current | 52.51 | 53.82 | 50.14 | 52.23 | 65.24 | 95.31 | 71.03 |
| Joint, recall | 52.57 | 53.64 | 58.88 | 52.22 | 65.29 | 95.28 | 69.97 |
| Transformer, initial | 50.56 | 50.16 | 50.30 | 49.61 | 49.73 | 50.06 | 52.43 |
| Transformer, forecast | 52.58 | 49.53 | 50.85 | 49.08 | 48.07 | 50.11 | 52.53 |
| Transformer, current | 52.25 | 51.88 | 51.09 | 49.11 | 47.97 | 50.00 | 52.57 |
| Transformer, recall | 52.31 | 52.17 | 52.77 | 49.06 | 48.10 | 50.17 | 52.80 |

For [LRS3](https://huggingface.co/datasets/mattymchen/lrs3-test/tree/9c28ed4b7c87b720f030b5996ef6e7789d7f4a8a)
we used the first 72 frames of all 302 of 1,321 recordings long
enough for six full windows. No LRS3 examples entered training.
Audio alignment assumes 640 samples per frame, without timestamps.
The export lacks speaker IDs. Each target competes against every
other eligible window from the same recording. The same GRID training
mean centers all candidates for a given query. Shuffling reassigns
predictions across clips while keeping time positions. The table
uses final weights and repeats this within-clip protocol on GRID.

| System and target | GRID | GRID shuffled | LRS3 | LRS3 shuffled | LRS3 before learning target |
|---|---:|---:|---:|---:|---:|
| Joint, forecast | 58.72 | 57.61 | 50.85 | 51.64 | 50.20 |
| Joint, current | 64.64 | 61.55 | 48.76 | 48.30 | 49.05 |
| Joint, recall | 64.09 | 56.20 | 46.82 | 46.28 | 47.09 |
| Transformer, forecast | 59.05 | 57.37 | 51.33 | 51.46 | 49.88 |
| Transformer, current | 57.80 | 56.45 | 49.35 | 49.76 | 49.79 |
| Transformer, recall | 54.71 | 53.12 | 48.62 | 48.97 | 48.48 |

Replacing earlier observations preserves the latest input and
the blank tick. GRID replacement uses another same-speaker recording.
The LRS3 control uses another recording from the export.

| Final recall | GRID | GRID replaced | LRS3 | LRS3 replaced |
|---|---:|---:|---:|---:|
| Joint | 58.88 | 52.60 | 46.82 | 46.30 |
| Transformer | 52.77 | 49.94 | 48.62 | 48.97 |

All three Joint stages improved the corresponding GRID score by
more than two percentage points on average, with positive gains in
all seeds. Transformer met this criterion for forecast and current
recovery. Joint retained both earlier ranking skills within one point,
but delayed GRID order fell by 1.03 points from the forecast stage,
exceeding the one-point retention limit.

External transfer required a final score above 52%, gains above two
points over both shuffled predictions and the pre-acquisition score,
and positive gains in all seeds. Neither system passed for any target.
The systems use different pretrained encoders and feature spaces.

### Sensor adaptation with frozen sequence models

The 302 LRS3 clips above are divided into three contiguous blocks
by source index. Each clip is scored once per seed with sensors fit
on the other blocks, excluding training indices within five positions
of the test block. The folds use 197 to 200 adaptation clips. Speaker
separation cannot be verified. No transcripts are used.

Only copies of the audio and video encoders receive updates.
Each fit uses 300 AdamW steps on 32 clips with GRID training-feature
replay. Marginal matching aligns means and covariance of deviations
from clip means. Joint matching adds cross-sensor covariance. The
rotation control shifts audio by one window for that term. The
exploratory synchrony loss matches windows in 32 directions derived
from GRID cross-covariance. Sequence models and task heads are
excluded from optimization.

The input sensor changes while the target encoder and GRID centers
remain fixed. Scores are within-clip ranking percentages, averaged
over both directions and three seeds. Shuffled predictions come
from other clips in the same fold. Chance is 50%.

| System and sensor fit | Forecast | Shuffled | Current | Shuffled | Recall | Shuffled |
|---|---:|---:|---:|---:|---:|---:|
| Joint, Original | 50.85 | 51.38 | 48.76 | 48.26 | 46.82 | 46.30 |
| Joint, Marginal moments | 51.04 | 51.30 | 49.23 | 49.03 | 47.04 | 46.83 |
| Joint, Rotated audio | 51.31 | 51.25 | 48.96 | 49.38 | 46.99 | 46.64 |
| Joint, Joint moments | 50.54 | 51.24 | 49.37 | 48.98 | 47.17 | 46.73 |
| Joint, Joint moments + synchrony | 50.42 | 51.37 | 49.09 | 48.55 | 46.97 | 46.70 |
| Transformer, Original | 51.33 | 51.04 | 49.35 | 49.79 | 48.62 | 48.57 |
| Transformer, Marginal moments | 51.00 | 50.92 | 49.72 | 50.03 | 48.73 | 48.39 |
| Transformer, Rotated audio | 51.10 | 50.97 | 49.91 | 49.93 | 48.85 | 48.19 |
| Transformer, Joint moments | 50.99 | 51.17 | 50.04 | 49.75 | 48.68 | 48.14 |
| Transformer, Joint moments + synchrony | 50.55 | 51.17 | 49.95 | 50.11 | 48.79 | 48.18 |

Changing the target sensor changes the ranking problem itself.
The following Joint controls isolate this effect for joint moment
matching. The prior core predates all three learning stages.

| Joint configuration | Forecast | Current | Recall |
|---|---:|---:|---:|
| Input only | 50.54 | 49.37 | 47.17 |
| Target only | 50.93 | 49.83 | 49.74 |
| Both sensors | 50.01 | 51.02 | 50.91 |
| Input only, prior core | 50.39 | 48.69 | 49.44 |
| Both sensors, additional synchrony loss | 50.28 | 50.79 | 50.03 |

On GRID the same input sensors are scored against the original
targets with a same-speaker decoy. These are averages over fits.

| Joint on GRID | Forecast | Current | Recall |
|---|---:|---:|---:|
| Original | 52.57 | 53.64 | 58.88 |
| Joint moments | 52.54 | 53.66 | 58.69 |
| Joint moments + synchrony | 52.35 | 53.60 | 58.30 |

The direct synchrony check uses only sensor features. It ranks the
corresponding audio and video windows against other windows in the
same clip. The shuffled check swaps audio across recordings.

| System | Original | Original shuffled | Adapted | Adapted shuffled |
|---|---:|---:|---:|---:|
| Joint | 49.92 | 48.79 | 61.16 | 50.77 |
| Transformer | 49.02 | 48.86 | 62.04 | 49.97 |

The preceding direct check subtracts the mean of the entire clip.
As a second check, each sensor uses a fixed mean estimated only on
its adaptation split. Each projected feature then uses a single
window. The candidate set still spans the recording.

| Fixed centering | Original | Original shuffled | Adapted | Adapted shuffled |
|---|---:|---:|---:|---:|
| Joint | 50.06 | 49.02 | 59.81 | 50.68 |
| Transformer | 49.35 | 49.14 | 60.36 | 49.85 |

Recovery required a score above 52%, gains above two percentage
points over both the original and shuffled scores and positive gains
in all seeds. Neither system met these conditions for any of the
three tasks. The direct synchrony check uses a different readout
and does not demonstrate transfer through the frozen core.

### Layerwise cross-sensor probes on GRID and LRS3

The final sequential Joint model stays frozen. Each probe maps both
128-dimensional slots to the opposite sensor with a linear ridge fit
shared across time. Only one input sensor is visible. The penalty is
0.1 times the mean Gram diagonal, including inactive dimensions.
Features and targets use training means per position. Recall probes
read after a blank tick, except the sensor control which sees only
the latest real window. The two Exchange rows use scaled outputs
before fusion. Adaptive depth is a separate inference path.

Both corpora use within-clip ranking here. Each cell gives the win
rate (%) and its difference in percentage points from predictions
shuffled across clips at the same position, within speaker on GRID
and within test fold on LRS3. Results average both directions and
three seeds, weighting test clips equally. GRID uses 3,997 training
and 1,000 test clips with disjoint speakers. LRS3 uses the same
302 clips and blocked folds as the sensor benchmark above. Local
probes use 197–200 training clips per fold. LRS3 speaker overlap
is unknown.

| Probe fit → test | Readout | Forecast | Current | Recall |
|---|---|---:|---:|---:|
| GRID → GRID | Sensors | 57.27 (+5.40) | 66.78 (+13.01) | 58.86 (+6.69) |
| GRID → GRID | Situation | 55.02 (+4.93) | 62.11 (+10.99) | 59.71 (+8.85) |
| GRID → GRID | Exchange 1 | 55.67 (+5.03) | 62.52 (+11.43) | 59.52 (+8.78) |
| GRID → GRID | Exchange 2 | 55.78 (+5.15) | 62.37 (+11.50) | 59.33 (+8.65) |
| GRID → GRID | DeltaFusion | 55.82 (+4.84) | 62.14 (+11.05) | 61.46 (+10.28) |
| GRID → GRID | Adaptive | 55.88 (+4.83) | 62.05 (+10.97) | 61.38 (+10.15) |
| GRID → LRS3 | Sensors | 49.52 (-0.65) | 49.27 (-0.34) | 47.56 (-1.43) |
| GRID → LRS3 | Situation | 50.91 (+0.66) | 48.92 (-0.07) | 47.42 (-1.69) |
| GRID → LRS3 | Exchange 1 | 50.99 (+0.51) | 49.54 (+0.12) | 47.76 (-1.34) |
| GRID → LRS3 | Exchange 2 | 50.79 (+0.45) | 49.62 (+0.33) | 47.94 (-1.50) |
| GRID → LRS3 | DeltaFusion | 50.77 (+0.36) | 50.46 (+0.48) | 49.05 (-0.93) |
| GRID → LRS3 | Adaptive | 50.67 (+0.12) | 50.08 (+0.24) | 49.12 (-0.94) |
| LRS3 → LRS3 | Sensors | 51.45 (+1.46) | 59.19 (+9.02) | 51.90 (+1.39) |
| LRS3 → LRS3 | Situation | 49.98 (-0.01) | 54.55 (+4.42) | 52.02 (+1.77) |
| LRS3 → LRS3 | Exchange 1 | 50.31 (+0.48) | 54.55 (+4.12) | 52.02 (+2.03) |
| LRS3 → LRS3 | Exchange 2 | 50.40 (+0.70) | 54.59 (+4.12) | 52.21 (+2.35) |
| LRS3 → LRS3 | DeltaFusion | 50.47 (+0.85) | 54.39 (+3.95) | 52.29 (+2.24) |
| LRS3 → LRS3 | Adaptive | 50.42 (+0.65) | 54.44 (+3.98) | 52.00 (+1.92) |

With GRID probe weights and LRS3 training means alone, the current
sensor advantage is −0.41 pp. With local fits it drops by 4.60 pp
from sensors to Situation, including 6.81 pp for video input and
2.38 pp for audio input. All three seeds show a drop on average
across directions. The corresponding drop on GRID is 2.02 pp
with all training clips and 2.70 pp with 200. No subsequent fixed
stage loses more than 2 pp on any task in the table.

Reading only the receiving slot after Exchange 1 gives +4.58 pp
on local LRS3 current matching. Replacing earlier history while
keeping the latest observation reduces DeltaFusion recall by
7.03 pp on GRID and 2.10 pp on local LRS3. These probes measure
linear accessibility. They cannot establish irreversible loss or
separate corpus differences from timing and sensor effects.

### Inside Situation

The same frozen Joint checkpoints, splits and linear probes isolate
the operations before Exchange. Values are advantages over shuffled
predictions in percentage points, averaged over both directions and
three seeds. Each corpus uses its own probe fits. Sensor and GRU
predictions reproduce the preceding benchmark clip by clip.

| Readout | GRID forecast | GRID current | GRID recall | LRS3 forecast | LRS3 current | LRS3 recall |
|---|---:|---:|---:|---:|---:|---:|
| Sensor | +5.40 | +13.01 | +6.69 | +1.46 | +9.02 | +1.39 |
| Add projected previous input | +5.25 | +13.54 | +6.32 | +1.25 | +8.07 | +1.92 |
| Add dictionary lookup | +5.28 | +13.69 | +6.55 | +1.49 | +8.18 | +2.03 |
| GRU output (Situation) | +4.93 | +10.99 | +8.85 | -0.01 | +4.42 | +1.77 |
| GRU without previous projection | +4.87 | +10.81 | +8.44 | +0.72 | +4.66 | +2.69 |
| GRU without dictionary | +4.90 | +11.13 | +8.88 | +0.44 | +4.36 | +2.07 |
| GRU with hidden state reset each tick | +5.42 | +13.08 | +6.38 | +1.00 | +5.53 | +1.52 |
| GRU on sensor alone | +4.91 | +10.90 | +8.58 | +0.96 | +4.81 | +2.80 |

The last four rows are separate interventions with refitted probes.
Reset retains the projected previous input. Current matching drops
at the GRU by 2.69 pp on GRID and 3.76 pp on LRS3, with decreases
in all three seeds. On LRS3 the drop is 6.22 pp for video input and
1.30 pp for audio input. Reset recovers only part of the gap.
Transferring the GRID probe directly to LRS3 gives −0.52 pp before
the GRU and −0.07 pp after it.

Recall uses the blank tick except for the sensor control. Reading
the same recall target from the GRU immediately before that tick
gives +12.11 pp on GRID and +4.30 pp on LRS3. Replacing earlier
history while keeping the latest observation reduces recall after
the blank by 5.46 and 2.06 pp respectively. With reset, both
reductions are zero. These results concern linear readout under
fixed probe regularization. They do not measure information loss
directly or predict end-to-end effects of retraining.

### Nonlinear probes and a separate current input

The same frozen sequence model and probe splits are used here.
Two 256 → 256 → 128 probes differ only in the hidden activation.
They share initialization, batch order and 180 AdamW updates of
256 windows at 0.002. Training uses mean squared error after
position centering and RMS scaling. Values below are current-window
advantages over shuffled predictions in percentage points.

| Probe | GRID before GRU | GRID after | LRS3 before GRU | LRS3 after |
|---|---:|---:|---:|---:|
| Ridge | 13.69 | 10.99 | 8.18 | 4.42 |
| Linear, two layers | 13.09 | 10.58 | 7.09 | 3.62 |
| GELU | 14.28 | 11.72 | 5.17 | 3.11 |

A separate experiment adds a shared zero-initialized 128 × 128
projection to the GRU output before Exchange. Only the projection
learns. Its input is either the current sensor vector or the GRU
output. The local recurrent state stays unchanged. On blank inputs
only the memory projection can contribute directly. Both variants
use 600 AdamW updates at 0.0003 with 128 GRID clips per step,
alternating sensor directions, projected gradients and frozen
teacher replay. No LRS3 clips enter projection training.

These are original task scores (%) without fitted probes. GRID ranks
against another clip of the same speaker. The sequence objective
uses two rounds. Adaptive inference is also evaluated. LRS3 columns
give within-clip advantages over shuffled predictions in points.
Results average both directions and three seeds.

| Projection | Depth | GRID forecast | Current | Recall | LRS3 forecast | Current | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| None | Two | 52.33 | 53.90 | 59.08 | -0.63 | 0.66 | 0.20 |
| Memory | Two | 52.13 | 54.48 | 58.99 | -0.71 | 0.56 | 0.02 |
| Current | Two | 52.02 | 55.44 | 59.13 | -1.10 | 0.75 | 0.13 |
| None | Adaptive | 52.57 | 53.64 | 58.88 | -0.79 | 0.47 | 0.54 |
| Memory | Adaptive | 52.30 | 54.21 | 58.77 | -0.95 | 0.48 | 0.30 |
| Current | Adaptive | 52.15 | 55.14 | 58.82 | -1.02 | 0.58 | 0.41 |

| Projection | Five-task mean | USPS all four | Synthetic 4 | GRID order 8 |
|---|---:|---:|---:|---:|
| None | 52.22 | 65.29 | 95.28 | 69.97 |
| Memory | 52.22 | 65.49 | 95.47 | 70.00 |
| Current | 52.22 | 49.94 | 95.44 | 70.13 |

The current input improved adaptive GRID matching in every seed,
by 1.50 points over the original model and 0.93 over the memory
control on average. Neither gain cleared 2 points. Mixed arithmetic
fell from 38.30% to 35.91%. USPS all-four accuracy fell on every
seed, most sharply on seed 41 (66.69% to 25.17%). Zeroing the
trained projection restored the original arithmetic results in
all three runs. No LRS3 task gained two points over shuffle.

### Arithmetic routing and gated current input

On 5,292 USPS pairs per seed, the original and current-input
models stopped after one round for every operation. Replaying
the original stop decisions left every depth unchanged. The table
shows the percentage of pairs with all four answers correct on
seed 41. Slot restrictions are diagnostic interventions only.

| Current projection applied to | One round | Two rounds | Adaptive |
|---|---:|---:|---:|
| None | 66.69 | 3.80 | 66.69 |
| All slots | 25.17 | 3.68 | 25.17 |
| Operands only | 66.44 | 3.44 | 66.44 |
| Operator only | 26.55 | 3.72 | 26.55 |

For the first round, write the output as the input plus the scaled
Exchange update. Combining the projected input with the original
update gives 28.51%. Combining the original input with the updated
Exchange term gives 65.27%. Projecting just the operator embedding
gives 30.88%, and just its positional embedding gives 61.00%.
These interventions isolate the large failure on this seed.

The gated variant adds the projected input multiplied by a
channel-wise sigmoid of a linear map of the concatenated memory
and current input. The map is shared across slots and tasks.
No slot masks or task identifiers are supplied. Training follows
the preceding 600-step protocol. The gate starts at 0.5 and adds
32,896 trainable parameters to the 16,384 projection weights.
The constant variant trains with the gate fixed at 0.5. The clamped
variant fixes it at 0.5 only at evaluation, keeping the projection
learned with the adaptive gate.

Adaptive scores below average three seeds. GRID columns are
same-speaker ranking percentages. LRS3 columns are within-clip
advantages over shuffled predictions in percentage points.

| Variant | GRID forecast | Current | Recall | LRS3 forecast | Current | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Original | 52.57 | 53.64 | 58.88 | -0.79 | 0.47 | 0.54 |
| Memory | 52.30 | 54.21 | 58.77 | -0.95 | 0.48 | 0.30 |
| Current | 52.15 | 55.14 | 58.82 | -1.02 | 0.58 | 0.41 |
| Constant 0.5 | 52.29 | 54.52 | 58.90 | -1.05 | 0.40 | 0.46 |
| Learned gate | 52.31 | 54.38 | 58.87 | -0.90 | 0.45 | 0.52 |
| Clamped after training | 52.35 | 54.33 | 58.82 | -1.05 | 0.44 | 0.49 |

| Variant | Five-task mean | USPS all four | Mixed arithmetic | Synthetic 4 | GRID order 8 |
|---|---:|---:|---:|---:|---:|
| Original | 52.22 | 65.29 | 38.30 | 95.28 | 69.97 |
| Memory | 52.22 | 65.49 | 38.23 | 95.47 | 70.00 |
| Current | 52.22 | 49.94 | 35.91 | 95.44 | 70.13 |
| Constant 0.5 | 52.19 | 64.11 | 38.24 | 95.21 | 70.03 |
| Learned gate | 52.23 | 65.33 | 38.34 | 95.32 | 70.17 |
| Clamped after training | 52.22 | 64.66 | 37.92 | 95.16 | 70.00 |

### Current input confined to the Exchange update

The local GRU retains its state h. Exchange receives u = h + Wx
and returns a correction. The state passed to fusion is
h + α (Exchange(u) − u), using the existing learned scale α.
The depth controller sees the corrected first round. W is shared
across slots and tasks. A zero projection reproduced every original
benchmark score on seeds 17, 29 and 41.

The reused variant takes W from the earlier current-input experiment.
The trained variant learns W from zero under the same 600-step
protocol. The memory control substitutes h for x. All three use the
same frozen sequence model. GRID shows adaptive same-speaker ranking
percentages. LRS3 shows within-clip advantages over shuffled predictions
in percentage points. Values average both directions and three seeds.

| Variant | GRID forecast | Current | Recall | LRS3 forecast | Current | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Original | 52.57 | 53.64 | 58.88 | -0.79 | 0.47 | 0.54 |
| Memory | 52.30 | 54.21 | 58.77 | -0.95 | 0.48 | 0.30 |
| Current | 52.15 | 55.14 | 58.82 | -1.02 | 0.58 | 0.41 |
| Gated current | 52.31 | 54.38 | 58.87 | -0.90 | 0.45 | 0.52 |
| Update only, reused | 52.35 | 54.59 | 58.85 | -1.00 | 0.40 | 0.48 |
| Update only, trained | 52.01 | 55.30 | 58.89 | -1.01 | 0.42 | 0.46 |
| Update only, memory | 52.31 | 54.23 | 58.82 | -0.89 | 0.37 | 0.42 |

The last two columns measure whether replacing an observation with
the paired modality has a more similar effect than replacing it with
an unrelated observation. These scores use two rounds and fusion for
all models, measured one or two steps after the substitution.

| Variant | Five-task mean | USPS all four | Mixed arithmetic | Synthetic 4 | GRID order 8 | Effect 1 | Effect 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 52.22 | 65.29 | 38.30 | 95.28 | 69.97 | 54.62 | 51.89 |
| Memory | 52.22 | 65.49 | 38.23 | 95.47 | 70.00 | 54.56 | 51.84 |
| Current | 52.22 | 49.94 | 35.91 | 95.44 | 70.13 | 54.67 | 51.88 |
| Gated current | 52.23 | 65.33 | 38.34 | 95.32 | 70.17 | 54.57 | 51.89 |
| Update only, reused | 52.24 | 63.61 | 37.88 | 95.31 | 70.13 | 54.64 | 51.80 |
| Update only, trained | 52.18 | 64.40 | 38.02 | 95.38 | 70.10 | 54.64 | 51.83 |
| Update only, memory | 52.26 | 65.38 | 38.28 | 95.18 | 70.03 | 54.80 | 51.92 |

Training the update-only projection improved GRID current matching
by 1.66 points over the original and 1.07 over its memory control.
Both gains were positive on all three seeds and below the two-point
target. On seed 41, reusing the current projection raised USPS
all-four accuracy from 25.17% to 65.27%. Training from zero gave
65.91% on that seed. No LRS3 advantage reached two points.

## Shared pretraining across four streams

Each architecture trains one model per seed on GRID audiovisual windows,
multi-session dialogue turns, simulated [PushT](https://huggingface.co/datasets/lerobot/pusht)
and real [ALOHA Candy](https://huggingface.co/datasets/lerobot/aloha_static_candy).
[SO-101 PickPlace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace)
is held out of pretraining. This development experiment uses the Joint
Situation core with two Exchange rounds. It does not update Joint Continuous.

Each of 2,400 AdamW updates uses 32 sequences per source, six steps and
two slots of 256 input features. A shared encoder maps them to width 128
with learned source and slot embeddings. The training targets are masked
inputs, observations one, two and four steps ahead, and next-step robot
state changes when commands are visible. The causal Transformer uses three
layers with four heads. Total parameters are 649,601 for Situation and
649,290 for Transformer. Both see the same inputs and masks.

All probes freeze the model and fit a linear ridge readout on training
examples. Reset restores the initial core while preserving the trained
encoder and source embeddings. Random starts all weights from scratch.
Each intervention refits the readout. Lower RMSE is better.

| Endpoint | Situation | Reset | Random | Transformer | TF reset | TF random |
|---|---:|---:|---:|---:|---:|---:|
| PushT current location RMSE | 10.97 | 13.64 | 23.25 | 11.00 | 13.10 | 21.71 |
| PushT recall after three hidden steps RMSE | 10.86 | 13.35 | 25.32 | 11.37 | 14.14 | 25.63 |
| ALOHA 300 ms displacement RMSE | 0.0497 | 0.0519 | 0.0568 | 0.0463 | 0.0491 | 0.0532 |
| ALOHA mismatch accuracy (%) | 66.11 | 56.80 | 55.65 | 65.31 | 61.10 | 55.59 |
| GRID three-word exact (%) | 16.57 | 16.43 | 13.73 | 17.03 | 15.17 | 14.27 |
| GRID audio probe applied to video (%) | 1.73 | 1.37 | 1.63 | 1.43 | 1.60 | 1.83 |
| Dialogue word Hit@1 (%) | 9.87 | 10.03 | 10.14 | 10.16 | 10.18 | 9.98 |
| SO-101 300 ms displacement RMSE | 4.42 | 4.02 | 4.31 | 4.12 | 3.80 | 4.00 |

The primary recall probe sees video only and recovers the mean position
of eight [object keypoints](https://huggingface.co/datasets/lerobot/pusht_keypoints)
at step three from the state at step six. With only the first frame,
Situation scores 13.46. Across 41 held-out episodes, 10,000 paired
episode resamples give a 95% interval of [2.02, 3.01] for reset minus
trained RMSE and [−0.07, 1.16] for Transformer minus Situation.
The data support a memory gain over reset. The architecture comparison
is inconclusive. This measures recall of a past position, not extrapolation.

On ALOHA, hiding actions raises RMSE to 0.0571 for Situation and 0.0570
for Transformer. A linear readout of the latest state and command alone
scores 0.0486. Commands are observational. For mismatch detection the
negative pairs use another episode at the same time index. Substituting
that stream for the final three steps at inference raises displacement
RMSE to 0.0703 and 0.0759 respectively. Detecting a mismatch does not
establish reliable recovery. Robot units differ between datasets.

| SO-101 labeled training windows | 1% | 5% | 10% | 100% |
|---|---:|---:|---:|---:|
| Situation RMSE | 6.91 | 4.99 | 4.66 | 4.42 |
| Transformer RMSE | 7.27 | 4.83 | 4.39 | 4.12 |

SO-101 uses the ALOHA input tag and normalization from all 35 unlabeled
training episodes. The nested label budgets sample overlapping windows.
Ten episodes are held out. Neither trained core improves over its reset
at full budget. GRID uses two held-out speakers. Dialogue Hit@1 accepts
any of 512 candidate words present in the seventh turn, excluding 16
empty targets out of 2,505. The pooled inputs and frozen probes differ
from supervised Joint benchmarks.

## Delayed audiovisual decisions

The [runner](../transfer/delayed.py) trains a separate core and linear
readout per task. It uses randomly initialized, frozen Joint sensors.
Only the final two slots reach the readout. The order control asks whether
video and audio windows from different recordings have the same temporal
orientation (windows 0 and 4). The forecast asks whether two rankings
agree. Rank two video clips by their final-window mean absolute frame
change and two other audio clips by the analogous spectral change.
Only video window 0 and audio window 1 are shown for this forecast.
All four clips come from one speaker. Each channel's two inputs appear
in both orders, giving four combinations per group. Tied rankings are
excluded. This is a constructed comparison across clips, not synchronized
speech recognition or prediction of raw frames.

The stream contains two video inputs, two empty steps, two audio inputs
and four empty steps. Delay 8 doubles the final wait at test time.
Both models use width 128, two slots and 1,500 AdamW steps on up to
32 groups per step. Situation uses two Exchange rounds. The causal
Transformer uses three layers. The two architectures share frozen
features and batches within each seed.

| Task | Core | Delay 4 | Delay 8 | Video only | Audio only |
|---|---|---:|---:|---:|---:|
| Order | Situation | 74.93 | 73.47 | 50.00 | 50.00 |
| Order | Transformer | 75.70 | 74.03 | 50.00 | 50.00 |
| Forecast | Situation | 52.83 | 50.93 | 50.00 | 50.00 |
| Forecast | Transformer | 50.17 | 49.93 | 50.00 | 50.00 |

To test what remains decodable after resetting weights, each column
below fits a fresh linear ridge readout on training groups at delay 4.
Reset restores the original random weights. Bypass sets the Exchange
residual scale to zero, leaving independent slot histories.

| Task | Core | Trained | Reset entire core | Reset Exchange | Bypass Exchange |
|---|---|---:|---:|---:|---:|
| Order | Situation | 74.93 | 49.73 | 74.77 | 49.67 |
| Order | Transformer | 75.60 | 50.37 | — | — |
| Forecast | Situation | 50.70 | 49.63 | 50.97 | 49.43 |
| Forecast | Transformer | 50.17 | 50.23 | — | — |

Order depends on trained memory and cross-slot mixing. Random Exchange
retains nearly all order accuracy after readout refitting. Forecast
accuracy with the original Situation readout was 54.0, 51.3 and 53.2%.
A simple comparison of the two observed change rankings scored 52.53%
on average (half credit for ties). The refitted forecast falls short of
the required two-point gain over both resets. The test reuses the same
two held-out speakers across seeds with 250 groups per seed. The four
permutations in each group are dependent.

Run `python -m transfer.delayed avgrid.pt --device cuda` with a prepared
PyTorch tuple of video, audio, unused labels, fold IDs and speaker names.
The GRID cache uses 3,997/1,000/1,000 recordings from 8/2/2 disjoint
speakers (folds 0/1/2), with transcript overlap removed across folds.
Video is float32 [N,6,12,256], 16×16 grayscale crops relative to each
window's first frame. Audio is float32 [N,6,12,96], with three 588-sample
Hann spectra per frame at 44.1 kHz, averaged over magnitudes in the
first 96 bins and transformed by log1p(100 × magnitude). The last window
is excluded from normalization and encoding. The cache is not distributed.

## Temporal cores and field communication

The same MultiWOZ protocol at width 64 uses shared input and output designs,
with a separately trained temporal core per model. The first Transformer
attends to each field's history independently. The joint Transformer flattens
time and fields and permits attention to every field in the current and
earlier turns. Situation uses per-field GRU updates and two Exchange reads.
The other recurrent baselines process each field independently.

| Core | Total parameters | Joint | Active | Changed | Retained without repetition |
| --- | ---: | ---: | ---: | ---: | ---: |
| Situation | 1,061,410 | 56.26 | 84.95 | 66.98 | 87.44 |
| GRU | 988,641 | 55.55 | 85.31 | 67.94 | 87.76 |
| [Mamba-1](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mamba/modeling_mamba.py) | 996,385 | 53.93 | 84.21 | 66.51 | 87.02 |
| [RWKV-4](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/rwkv/modeling_rwkv.py) | 1,017,761 | 54.30 | 83.03 | 64.29 | 85.57 |
| [Gated DeltaNet](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_next/modeling_qwen3_next.py) | 1,017,849 | 52.12 | 82.58 | 63.33 | 85.57 |
| Transformer, independent | 990,305 | 53.81 | 83.42 | 64.13 | 86.05 |
| Transformer, joint | 990,305 | 51.72 | 82.78 | 66.51 | 84.82 |

Mamba, RWKV and Gated DeltaNet use a single randomly initialized block from
Transformers 4.57.3. The last uses a Qwen3-Next linear-attention layer with
a dense feedforward block. The comparison concerns dialogue tracking only.
The GRU row uses FP32 recurrent arithmetic. With the default cuDNN TF32
setting its changed score was 68.10%. At width 384 the joint Transformer
has 10,568,097 parameters and scores 58.31% joint, 84.88% active, 68.10%
changed and 87.05% retained without repetition.

## Correcting existing values

[Correction training](dialogue.py) uses frozen probabilities from the initial
model at temperature two on unchanged fields. Replacement supervision uses
cross-entropy and a margin against the superseded value. Each update uses 36
uniformly sampled dialogues and 12 sampled from dialogues with replacements.
AdamW uses a learning rate of 0.00005. Among 40, 120 and 240 updates, validation
selected 240 for Situation. The independent Transformer retained its original
weights because no candidate cleared the validation thresholds.

| Model, width 384 | Joint | Changed | Kept obsolete value ↓ | Retained without repetition |
| --- | ---: | ---: | ---: | ---: |
| Situation | 65.90 | 66.98 | 26.83 | 89.55 |
| Situation with correction training | 65.65 | 69.84 | 24.13 | 89.66 |
| Independent Transformer | 59.28 | 72.54 | 20.16 | 87.64 |

A paired dialogue bootstrap gives a 95% interval of +1.25 to +4.72 percentage
points on replacements and −0.48 to −0.03 points on joint accuracy for
the change in Situation. Both models use a single forward pass at inference.

### Frozen transfer to a separate corpus

On [DSTC2](https://huggingface.co/datasets/danielroncel/dstc2_dialogues),
evaluate only unambiguous explicit user statements of restaurant area and
price range. Remove identical encoded prefixes and limit context to the
latest 22 exchanges. No evaluated prefix exactly matched a MultiWOZ prefix.
No DSTC2 training or tuning was performed. Both corpora cover similar
restaurant requests. A change means a different value from the last explicit
statement of the same field.

| Frozen model | All 4,514 mentions | 190 changes |
| --- | ---: | ---: |
| Situation | 95.91 | 50.88 |
| Situation with correction training | 96.41 | 59.65 |
| Independent Transformer | 96.00 | 62.28 |
| Joint Transformer | 95.23 | 53.51 |

## Longer histories

The controlled test keeps 210 actual MultiWOZ corrections and appends blocks
from other test dialogues without that field or either literal value. Length
counts total user exchanges including the original prefix. This is a replay
stress test with an assumed persistent fact. No long sequences enter training.
A paired control removes the correction and keeps the same subsequent events.
Transformers read the entire prefix and reuse the last trained positional ID
after turn 22. These lengths are outside the training distribution.

| Accuracy on the corrected value | 32 | 64 | 128 | 256 |
| --- | ---: | ---: | ---: | ---: |
| Situation | 59.84 | 49.68 | 39.05 | 28.10 |
| Situation with correction training | 61.90 | 50.63 | 39.84 | 29.84 |
| Independent Transformer | 63.49 | 61.75 | 60.16 | 57.94 |
| Joint Transformer | 58.41 | 55.24 | 52.22 | 50.32 |

At 256 exchanges, the percentages correct on **both** the original and the
counterfactual are 11.59, 12.86, 19.37 and 14.44 in row order.

[QMSum](https://huggingface.co/datasets/Ahren09/QMSum) provides a separate
test on 15 recorded academic and committee meetings. For each of 115 questions,
retrieve an eight-utterance block containing annotated evidence at meeting end.
The neural models use a lexical index plus contextualized block features,
trained on the meeting corpus. Gap counts utterances after the last annotated
evidence. Subsets overlap. This measures retrieval, not correction accuracy.

| Top-1 retrieval | All | ≥32 (100) | ≥64 (93) | ≥128 (68) | ≥256 (43) |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 54.78 | 51.00 | 48.39 | 42.65 | 32.56 |
| Situation with index | 42.03 | 39.00 | 37.99 | 37.75 | 32.56 |
| Transformer with index | 46.38 | 44.00 | 42.29 | 39.71 | 37.98 |

## Transferring values across fields

The [context pointer](../loops/context.py) learns when to keep, clear or
copy a single token from either speaker. Eight output fields and supervised
updates remain fixed. No list of permitted values is supplied at inference.
For each column, exclude whole training dialogues containing that combination
in the state labels. Words can occur in other contexts. Scores cover all
test prefixes with the held value, including turns without a literal repeat.

| Width 64 | Hotel west (110) | Restaurant north (125) | Expensive hotel (337) |
| --- | ---: | ---: | ---: |
| Situation | 67.27 | 57.33 | 24.83 |
| Situation, context groups | 76.97 | 84.53 | 82.89 |
| Situation, shuffled groups | 65.76 | 56.80 | 3.17 |
| Independent Transformer | 69.70 | 69.33 | 17.01 |
| Independent Transformer, context groups | 76.97 | 87.47 | 81.40 |
| Independent Transformer, shuffled groups | 68.48 | 66.67 | 4.06 |

Fit groups on the remaining training text using neighboring word counts
within two positions. Share IDs in the encoder and pointer keys while copying
the original token. The shuffled control permutes word identities within
frequency bands. Grouping benefits both architectures. Situation's false
assignment of west to the hotel when it belonged elsewhere rises from
0.50% to 1.82%. The prefixes include repeated observations of the same fact.

A separate split excludes all three words from both text and labels, leaving
4,403 training dialogues. With identical unknown IDs and pointer keys based
only on adjacent words, Situation scores 50.91%, 54.93% and 3.96% in column
order. The Transformer scores 42.12%, 57.33% and 4.06%. Both token-only
controls score zero. This tests copying unfamiliar values into known fields.
It does not demonstrate discovery of the fields themselves.

## Scaling dialogue trackers

This series retrains both models, including a new width-384 control, with
TF32 allowed for training matrix multiplications and FP32 evaluation.
All rows use the same 900 batches of 48 per seed. The Transformer uses
independent field histories. Larger widths increase both the vocabulary
embeddings and the temporal core. At width 1,536 the cores alone contain
54.35M and 56.66M parameters respectively.

| Width | Model | Parameters | Peak learning rate | Joint | Active | Changed | Retained without repetition |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 384 | Situation | 10,423,330 | 0.003 | 66.03 | 87.09 | 64.13 | 89.94 |
| 384 | Transformer | 10,568,097 | 0.003 | 60.15 | 85.69 | 68.25 | 87.51 |
| 1,032 | Situation | 50,080,930 | 0.003 | 33.08 | 53.41 | 21.75 | 61.42 |
| 1,032 | Transformer | 51,138,729 | 0.003 | 46.74 | 80.28 | 56.03 | 82.85 |
| 1,536 | Situation | 100,085,794 | 0.003 | 28.21 | 42.90 | 25.87 | 50.98 |
| 1,536 | Transformer | 102,434,337 | 0.003 | 38.60 | 74.33 | 50.16 | 77.38 |
| 1,032 | Situation | 50,080,930 | 0.0011163 | 68.69 | 87.38 | 71.59 | 89.54 |
| 1,032 | Transformer | 51,138,729 | 0.0011163 | 59.24 | 85.21 | 67.46 | 87.25 |
| 1,536 | Situation | 100,085,794 | 0.00075 | 69.29 | 87.54 | 72.54 | 89.89 |
| 1,536 | Transformer | 102,434,337 | 0.00075 | 59.20 | 85.47 | 68.57 | 87.21 |

The last four rows are an exploratory follow-up after the initial drop in
accuracy. The peak rate is 0.003 × 384 / width for both models. Neither
model received a separate learning-rate search. These scores do not include
correction fine-tuning.

At width 1,536 the paired joint advantage is 10.08 percentage points
(95% interval 8.68 to 11.51), up 4.19 points over width 384 (2.84 to 5.48).
The increase in the retention advantage is inconclusive at 0.25 points
(−0.81 to 1.26). The difference on immediate replacements is 3.97 points
(−0.32 to 7.99). Intervals use 5,000 paired resamples of test dialogues
with seeds held fixed. Differences are computed before rounding.
For seed 17, streamed and batched predictions agreed on all valid fields
for each width, model and learning rate.

### Wider models on the external and long-history tests

The same inverse-width checkpoints are frozen for both tests below.
The first two columns measure DSTC2. The remaining columns measure
MultiWOZ replay, with both paired cases required in the last column.

| Model | All mentions | Changes | 32 | 64 | 128 | 256 | Both at 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Situation 50M | 96.68 | 65.09 | 58.25 | 44.76 | 36.03 | 26.35 | 11.75 |
| Transformer 51M | 95.81 | 53.86 | 59.68 | 57.94 | 56.98 | 51.11 | 19.37 |
| Situation 100M | 97.44 | 69.47 | 60.16 | 47.46 | 35.08 | 25.87 | 11.27 |
| Transformer 102M | 95.39 | 53.33 | 61.43 | 58.57 | 57.62 | 53.65 | 20.00 |

The external advantage depends on the training objective. A separate
width-384 experiment adds a fourfold margin penalty against the previous
value during training from scratch. On DSTC2 this gives Situation 69.30%
and the Transformer 74.39% on changes. On MultiWOZ, Situation's joint score
falls to 64.32%. The Transformer's error rate on unchanged active fields
following a correct prediction rises from 1.74% to 2.22%.

## Selective fact memory

[FactMemory](facts.py) stores a separate post-Exchange slot per field.
Train only the gate with 500 batches of 48 MultiWOZ training dialogues
and AdamW at 0.002. Targets are unrelated, first assignment, replacement,
confirmation and clear, with respective loss weights 1, 4, 10, 4 and 10.
An unchanged value repeated literally by the user approximates confirmation.
The gate receives no state labels at inference. The write and replacement
thresholds were chosen on width-384 validation and reused at width 1,536.

The following scores use the same 210 changes in 160 test dialogues and
the replay procedure above. “Both” requires the new value with the correction
present and the previous value when that single observation is removed.

| Tracker | Short joint | Short changes | 32 | 64 | 128 | 256 | Both at 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Situation 10M | 65.90 | 66.98 | 59.84 | 49.68 | 39.05 | 28.10 | 11.59 |
| With reserve 10M | 65.52 | 66.83 | 65.40 | 61.43 | 59.84 | 57.94 | 29.68 |
| Transformer 10M | 59.28 | 72.54 | 63.49 | 61.75 | 60.16 | 57.94 | 19.37 |
| Situation 100M | 69.29 | 72.54 | 60.16 | 47.46 | 35.08 | 25.87 | 11.27 |
| With reserve 100M | 69.10 | 72.54 | 67.78 | 63.02 | 61.59 | 60.63 | 33.33 |
| Transformer 102M | 59.20 | 68.57 | 61.43 | 58.57 | 57.62 | 53.65 | 20.00 |
| Transformer 102M with reserve | 59.09 | 68.57 | 61.90 | 59.52 | 57.78 | 53.65 | 21.75 |

The last row trains an equally sized gate on the frozen Transformer's
pre-classifier states and the same observations, labels, optimizer, batch
budget and seeds. It uses the thresholds selected for Situation without
a separate threshold search for the Transformer. With reserves on both
models, the 100M Situation advantage at 256 turns is 6.98 percentage
points (95% interval 2.43 to 11.34) and 11.59 points for both cases
(6.92 to 16.21). The second order gives 60.32% versus 55.40% on the
corrected value and 34.92% versus 21.43% on both cases.

The width-1,536 gate adds 203,141 parameters and 48 KiB of FP32 slots plus
24 bytes of flags per stream. The original recurrent state takes 96 KiB.
The corresponding two-layer Transformer key/value cache for eight fields
at turn 256 takes 48 MiB in FP32. These are tensor payloads, excluding
weights and temporary buffers. The full-history scores use batched attention.

On the first order, the 100M reserve gains 34.76 percentage points over
unassisted Situation at turn 256 and 6.98 over the unassisted Transformer
(95% interval 2.37 to 11.37 for the latter). The paired gain over the
Transformer is 13.33 points (8.70 to 17.99). Intervals resample the 160
source dialogues 10,000 times with fixed seeds. Reshuffling the same pool
of distractions gives 60.32% versus 55.08%, with 34.92% versus 18.57% on
both cases. These orders share examples. With ordinary assignments allowed
to overwrite corrections, Situation scores 57.14% and 32.86% on the first
order. Repeating Exchange over recalled slots at 10M gives 57.62% and
29.37%, compared with 57.94% and 29.68% using the stored readout directly.

Protection can delay a legitimate update. Moving the correction to the
last turn gives 65.56% immediate accuracy for Situation 100M with the
reserve, 75.24% without it and 58.89% for the unassisted Transformer.
On frozen DSTC2 transfer, Situation 100M scores 97.44% on explicit mentions
and 69.12% on changes with the reserve, versus 97.44% and 69.47% without it.
The gate also rarely identifies clears. At 10M only two of 93 clear labels
across three seeds ranked first. The replay assumes the inserted observations
do not revoke the tracked fact. Natural long dialogues with deletions may
behave differently.

### Spoken observations and text corrections

A separate GRID experiment trains the two cores only on transcripts.
A supervised speech adapter then learns the same 12 word codes with both
cores frozen. Retrieve three words (command, colour and adverb) by scoring
all 12 text probes and taking the top three. Each of 1,000 test recordings
from two held-out speakers is paired with an earlier recording from the same
speaker differing in one field. There are 634 distinct earlier recordings.
The text correction contains only the new word, without a field index.

| Model | Speech alone | New full spoken command | Single text correction after speech |
| --- | ---: | ---: | ---: |
| Situation, 27,489 parameters | 76.53 | 77.00 | 83.50 |
| Transformer, 27,552 parameters | 70.33 | 67.77 | 82.57 |
| Direct word matching with field dictionary | 80.60 | 80.60 | 86.47 |

After a text correction, Situation scores 2.73% without the prior speech
and 7.03% with shuffled speech. Projecting each audio vector onto its
nearest word code gives 86.53% for all three methods. These constructed
contrasts test closed-vocabulary transfer with a single update. They do
not use the dialogue reserve or measure long-term speech retention.

## Integrated streaming model

[Stream](README.md#streaming-model) combines the pretrained Situation
tracker, correction training and selective memory. For each width, keep
the original write gate frozen and fine-tune the tracker for 240 updates.
Use the correction training protocol above with rates 0.00005 at width 384
and 0.0000125 at width 1,536. Fit a separate two-output controller on the
first 500 MultiWOZ validation dialogues and choose its threshold on the
remaining 500. The controller sees live and stored class probabilities,
write evidence and the strongest other-field activity. Its targets are
previous fact validity and a change of live class between rounds.

The tables report means over seeds 17, 29 and 41 after checkpoint reload.
The same MultiWOZ test set has been reused for development. The adaptive
rows include the temporary read override described in the API.

| Model | Joint | Changed | Silent retention | DSTC2 changes | Mean rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10M original with reserve | 65.52 | 66.83 | 89.82 | 50.88 | 2 |
| 10M corrected | 65.29 | 69.68 | 89.86 | 59.65 | 2 |
| 10M corrected, adaptive | 65.23 | 69.84 | 89.90 | 59.30 | 1.48 |
| 100M original with reserve | 69.10 | 72.54 | 90.05 | 69.12 | 2 |
| 100M corrected | 69.11 | 75.87 | 90.08 | 75.61 | 2 |
| 100M corrected, adaptive | 69.07 | 75.56 | 90.12 | 75.96 | 1.46 |

For valid prior slots at 100M the Brier score falls from 0.1094 using the
saved maximum class probability to 0.0747 using learned trust. Lower is
better. The adaptive rule stops when estimated change risk is at most
0.03 for every field and there is no conflict. Fewer rounds do not
guarantee faster GPU execution.

| Controlled replay | Correct at 256 | Both at 256 | Correction moved to last turn |
| --- | ---: | ---: | ---: |
| 10M corrected | 58.73 | 30.79 | 68.41 |
| 10M corrected, adaptive | 59.37 | 31.43 | 74.60 |
| 100M corrected | 62.06 | 34.92 | 66.35 |
| 100M adaptive without temporary override | 62.22 | 35.24 | 66.03 |
| 100M corrected, adaptive | 62.22 | 35.24 | 75.40 |

The replay uses the same 210 changes and paired controls as the selective
memory table. On the second ordering, adaptive 100M scores 62.54% on the
corrected value and 35.71% on both cases. Moving the correction to turn
224 yields 76.19% immediately and 59.21% after 32 further turns. A correct
temporary read does not guarantee durable replacement. The earlier
Transformer comparisons did not use this correction and routing recipe.

### Consolidating corrections

The 100,492,753-parameter dialogue profile adds a classifier with one
64-unit hidden layer on the frozen utterance embeddings. Train only this
classifier for four epochs on MultiWOZ training turns, using a change
between two distinct nonempty values as the positive label per field.
The loss weights positives by 20. The score is not a calibrated probability.
Select the write threshold on 198 validation changes.

| Replay order and policy | At turn 224 | +1 | +8 | +32 | Early correction retained at 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 19703 temporary | 76.19 | 64.60 | 62.54 | 59.21 | 62.54 |
| 19703 consolidated | 76.19 | 70.79 | 68.73 | 65.24 | 62.06 |
| 49211 temporary | 75.56 | 64.76 | 63.02 | 62.22 | 61.59 |
| 49211 consolidated | 75.56 | 69.68 | 67.78 | 66.35 | 60.79 |

Each order reuses the same 210 changes with different intervening turns.
The last column comes from a separate replay with the correction in its
original position. Means cover three seeds. Ordinary test joint accuracy
stays at 69.07%. The gain concerns late revisions in controlled replays.
Earlier corrections show a small retention cost. No matched Transformer
comparison was run for this policy.

### Shared speech and text state

The GRID profile uses the same streaming interface with its own 32-wide
tracker, three fields, two fixed rounds and a speech adapter. Train on
text with an update after zero to six unrelated fragments, predicting
empty for fields without evidence at that step. Freeze the text encoder,
tracker, write gate and decoder. Fit the audio encoder to the text event
vectors. At inference an actual recording initializes memory and a single
text word updates it. The model receives no change mask.

| Exact three-field accuracy | Percent |
| --- | ---: |
| Speech alone | 85.57 |
| Speech followed by text correction | 89.47 |
| Same correction with blank speech | 0.13 |
| Same correction with shuffled speech | 6.73 |
| Corrected state after 256 fragments | 89.47 |
| Both corrected and unchanged controls at 256 | 85.80 |
| Correction after 256 fragments | 89.47 |

The 1,000 targets use the held-out speakers and pair construction described
above. Distractors are preposition, letter and digit fragments drawn from
other held-out GRID transcripts. They exclude the three tracked fields.
This measures retention in a restricted vocabulary. The tracker decodes
three fixed fields, unlike the earlier word-probe experiment. No matched
Transformer was trained for this new protocol.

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
