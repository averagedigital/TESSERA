# TESSERA Joint 0.0.1

[Download weights](https://huggingface.co/average23/TESSERA/tree/v0.0.1) · [Architecture and inputs](docs/joint.md) · [Manifesto](docs/manifesto.md)

One checkpoint uses the same recurrent core for speech, image questions,
dialogue, retrieval, arithmetic, recall and motion prediction. The caller
selects a reader. Each event gets one or two rounds of Exchange. A second
GRU carries the result into the next event. The model produces structured
outputs and requires task-specific input encoders.

```sh
python -m pip install -r requirements.txt
curl -fL https://huggingface.co/average23/TESSERA/resolve/v0.0.1/tessera-0.0.1.pt -o tessera-0.0.1.pt
```

```python
from loops.joint import Joint

model, world, sensors, order, stats, forecast = Joint.load_baseline("tessera-0.0.1.pt")
assert model.core is world.core is sensors.core is forecast.core
```

## Joint 0.0.1 vs Transformer

**52.51% vs 48.37%** across five tasks, with one frozen checkpoint per
architecture. Joint leads on all five point estimates. The MSC difference
is only 0.22 percentage points. Both models struggle with cross-sensor
recall. The Transformer is faster on the CPU forecast test.

| Accuracy (%) | Joint | Transformer | Difference (pp) |
| --- | ---: | ---: | ---: |
| GRID · all three words | 79.80 | 75.70 | +4.10 |
| GQA · balanced accuracy | 59.68 | 59.03 | +0.66 |
| MultiWOZ · all eight fields | 64.73 | 58.85 | +5.88 |
| MSC · next-word hit | 9.56 | 9.34 | +0.22 |
| QMSum · top-ranked turn | 48.77 | 38.93 | +9.84 |
| **Macro mean** | 52.51 | 48.37 | +4.14 |
| GRID · audio only | 79.60 | 41.80 | +37.80 |
| GRID · video only | 5.20 | 3.80 | +1.40 |

The mean weights the first five rows equally. Evaluation covers 1,000
utterances, 22,642 image questions, 7,161 dialogue turns, 22,243 word
contexts and 244 meeting queries. The audio-only result is close to the
joint score. GRID alone provides weak evidence for audiovisual integration.

<details>
<summary>Arithmetic, delayed recall and observation matching</summary>

Arithmetic accuracy (%) after rounding. Each cell gives Joint / Transformer.
“All” requires all four answers on the same pair.

| Inputs | Sum | Difference | Maximum | Absolute difference | Mean | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | 76.40 / 50.85 | 75.50 / 52.38 | 82.03 / 66.89 | 63.81 / 56.98 | 74.44 / 56.78 | 52.83 / 28.33 |
| USPS | 87.17 / 64.57 | 86.94 / 69.52 | 87.21 / 80.48 | 66.27 / 69.86 | 81.90 / 71.11 | 62.49 / 42.97 |
| Image → touch | 31.94 / 21.94 | 31.39 / 24.17 | 52.22 / 45.28 | 34.44 / 31.39 | 37.50 / 30.69 | 21.11 / 6.94 |
| Touch → image | 29.17 / 20.83 | 30.28 / 20.83 | 51.11 / 43.06 | 33.89 / 31.11 | 36.11 / 28.96 | 17.50 / 6.67 |
| Mixed mean | 30.56 / 21.39 | 30.83 / 22.50 | 51.67 / 44.17 | 34.17 / 31.25 | 36.81 / 29.83 | 19.31 / 6.81 |
| Pen and Semeion | 20.36 / 14.33 | 18.49 / 16.15 | 39.51 / 35.60 | 22.11 / 23.32 | 25.12 / 22.35 | 10.78 / 4.97 |

MNIST pairs are disjoint. USPS and touch pairs reuse examples. The pen
evaluation uses 1,368 disjoint pairs in both operand orders.

| Accuracy (%) | Joint | Transformer |
| --- | ---: | ---: |
| Event order, delay 8 | 97.28 | 50.00 |
| Same touch, delay 16 | 62.00 | 49.92 |
| Synthetic recall, delay 16 | 68.12 | 49.90 |
| Same touch, delay 4 | 94.42 | 49.67 |
| Same touch, delay 8 | 81.92 | 50.08 |
| New touch, delay 4 | 63.33 | 50.17 |
| New touch, delay 8 | 61.42 | 50.42 |
| Touch → silhouette, delay 4 | 50.00 | 49.92 |
| Touch → silhouette, delay 8 | 49.75 | 49.92 |
| Synthetic pair ranking | 73.83 | 62.21 |
| Touch features · new touch | 61.00 | 59.00 |
| Touch features · silhouette | 53.00 | 57.00 |
| Recall features · new touch | 64.00 | 66.00 |
| Recall features · silhouette | 60.00 | 60.00 |
| MNIST · complementary columns | 58.75 | 60.01 |

Pair ranking compares candidates on common encoded inputs. Cosine
similarity scores 100% on the synthetic pairs and 83.33% on the MNIST
columns. The learned score trails this simple control.

</details>

### Forecasting

Both models receive five positions rendered as maps and known commands
when available. Training covers up to eight future steps. At step 16,
Joint reduces mean position error by 62% on the long simulation. The
Transformer wins on held-out turns. Constant velocity beats both models
on the recorded tracks.

| Step 16 error ↓ | Joint | Transformer | Constant velocity |
| --- | ---: | ---: | ---: |
| Long simulation | 0.1136 | 0.3006 | — |
| Held-out turns | 0.2681 | 0.2315 | 0.3118 |
| MIT MCube pushes (mm) | 2.8520 | 3.3692 | 1.8176 |
| Metrica football (m) | 8.5442 | 9.4617 | 0.8054 |

<details>
<summary>All forecast horizons, paired histories and round counts</summary>

Mean Euclidean position error, Joint / Transformer. Recorded tests use
333 pushes in 68 groups and 888 football windows in 89 groups. Both
recorded tests favor the Transformer at step 8. The models consume
tracks rather than raw video.

| Test | Step 1 | Step 4 | Step 8 | Step 16 |
| --- | ---: | ---: | ---: | ---: |
| New objects | 0.0524 / 0.0444 | 0.0673 / 0.0653 | — | — |
| Long simulation | 0.0505 / 0.0456 | 0.0671 / 0.0658 | 0.0787 / 0.0732 | 0.1136 / 0.3006 |
| Action combinations | 0.0592 / 0.0514 | 0.0431 / 0.0484 | — | — |
| Projected scans | 0.0888 / 0.1620 | 0.0941 / 0.1228 | — | — |
| Last observation only | 0.2634 / 0.2096 | 0.1495 / 0.1642 | — | — |
| Shuffled actions | 0.1419 / 0.1420 | 0.3126 / 0.3254 | — | — |
| Coasting | 0.0135 / 0.0128 | 0.0239 / 0.0163 | 0.0763 / 0.0519 | 0.2250 / 0.2005 |
| Drag | 0.0134 / 0.0103 | 0.0254 / 0.0149 | 0.0662 / 0.0475 | 0.1842 / 0.1008 |
| Acceleration | 0.0131 / 0.0099 | 0.0168 / 0.0125 | 0.0643 / 0.0391 | 0.2211 / 0.1735 |
| Bounce | 0.0199 / 0.0142 | 0.0592 / 0.0391 | 0.1866 / 0.1139 | 0.3434 / 0.3579 |
| Collision | 0.0586 / 0.0624 | 0.0393 / 0.0423 | 0.0887 / 0.0901 | 0.2659 / 0.2629 |
| Spring | 0.0508 / 0.0437 | 0.0658 / 0.0656 | 0.0766 / 0.0726 | 0.1086 / 0.3041 |
| MIT (mm) | 0.3487 / 0.3694 | 0.7173 / 0.6361 | 1.4124 / 1.3132 | 2.8520 / 3.3692 |
| Metrica (m) | 1.5651 / 1.1482 | 2.3432 / 1.8563 | 4.0951 / 3.4152 | 8.5442 / 9.4617 |
| Paired acceleration | 0.0157 / 0.0145 | 0.0286 / 0.0216 | 0.0840 / 0.0658 | 0.2555 / 0.2255 |
| Turns | 0.0179 / 0.0162 | 0.0512 / 0.0427 | 0.1314 / 0.1272 | 0.2681 / 0.2315 |
| Wave | 0.0157 / 0.0143 | 0.0352 / 0.0276 | 0.0912 / 0.0754 | 0.2286 / 0.1928 |
| Ring rendering | 0.0291 / 0.0282 | 0.0608 / 0.0543 | 0.1443 / 0.1442 | 0.2846 / 0.2328 |

Paired histories share the latest observations. Side measures the direction
of deviation from constant velocity. Assignment checks which future belongs
to each history. Both scores use percentages and award half credit for ties.

| Test | Side, Joint / Transformer | Assignment, Joint / Transformer |
| --- | ---: | ---: |
| accel pair | 48.63 / 48.05 | 0.00 / 0.78 |
| turn | 44.14 / 42.29 | 0.39 / 0.98 |
| wave | 47.95 / 48.73 | 0.20 / 2.34 |
| ring | 44.53 / 44.14 | 0.59 / 5.66 |

| Joint step 16 error | One round | Two rounds | Adaptive | Mean rounds |
| --- | ---: | ---: | ---: | ---: |
| Long simulation | 0.2163 | 0.1130 | 0.1136 | 1.9972 |
| MIT (mm) | 3.9263 | 2.8520 | 2.8520 | 2.0000 |
| Metrica (m) | 8.6883 | 8.5536 | 8.5442 | 1.8780 |
| Turns | 0.2604 | 0.2709 | 0.2681 | 1.7944 |

Previewing both rounds left the final state and prediction bitwise
unchanged across 2,757 sequences. Adaptive stopping rarely saved a round
on the long simulation and MIT tests.

</details>

### Comparison limits

| Resource | Joint | Transformer |
| --- | ---: | ---: |
| Unique parameters | 9,145,532 | 9,011,130 |
| CPU forecast batch, median ms | 28.64 | 12.22 |
| Peak process memory including loading, MiB | 271.77 | 273.98 |

CPU timings use one thread, 30 measured batches of 32 synthetic inputs,
20 ticks and 16 predictions. These figures are hardware dependent.

This is a single-seed research baseline (17). The three-layer causal
Transformer and Joint received the same streams for 160 final optimization
steps with projected gradients and frozen teachers. Earlier training,
trainable layers and compute differ. Joint also received a feedback
correction fitted on training states. The test split was examined during
development. Scores use indexed inputs. See the [vocabulary changes](docs/joint.md)
for raw text. Relative to the preceding motion checkpoint, synthetic
recall at delay 16 fell from 69.29% to 68.12% and new-touch recall at
delay 4 from 64.58% to 63.33%.

## Other models

[![TESSERA — one round of the adaptive core](docs/tessera.svg)](docs/modules.md#reference-architecture)

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/modules.md#reference-architecture">Architecture</a> ·
  <a href="docs/joint.md">Joint baseline</a> ·
  <a href="tessera/">Reference model</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="baseline/benchmarks.md">Benchmark results</a> ·
  <a href="docs/manifesto.md">Manifesto</a>
</p>

For online state tracking, [Stream](baseline/README.md#streaming-model)
bundles the encoders, Situation, Exchange, selective memory and parallel
field decoder in one checkpoint per task. See the [dialogue and speech
comparisons](baseline/benchmarks.md#integrated-streaming-model).

## Earlier four-step forecasting experiment

**Trained on four steps, tested on sixteen.** On a simulated 2D motion
benchmark, a fine-tuned TESSERA Joint model had **70% lower position error**
at step 16 than a three-layer Transformer with absolute positions
(0.1030 vs 0.3437). Both models received the future commands and no future
observations. On real robot pushes and football trajectories, constant
velocity beat both models. [See the horizon and transfer tests](baseline/benchmarks.md#temporal-extrapolation).

## Inside the core

The [operator workspace](baseline/README.md#operator-workspace) separates
learning a transformation from applying it. Given demonstrations of an
unknown function, it fits a program before seeing the next argument.
The same program can process many queries without rereading the examples.

- [Graph discovery](loops/README.md#variable-width-operator-discovery)
  infers which coordinates affect each other and revisits updated values.
- [Program selection](loops/README.md#operator-hypotheses) tests competing
  graphs on reserved examples before choosing how to fit the final program.
- [The scalar benchmark](loops/README.md#scalar-operator-generation) compares
  a shared basis with features generated for each task. It
  isolates one transformation from the graph that might use it.

The [spoken motion model](baseline/README.md#spoken-motion) answers questions
about moving digits with three readouts. The [segmentation model](docs/modules.md#reference-architecture)
tests how slots change between rounds and when each output can exit.
See the [comparison table](baseline/evidence.md) for task-specific controls.

[Core API](docs/modules.md#interfaces) · [Decision heads](docs/modules.md#decision-heads-and-controls) · [Training protocol](vision/segmentation/README.md#matched-training-steps)

## Quick start

Use Python 3.12. Run commands from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q tests
```

Unit tests and the spoken motion baseline run on CPU. The graph benchmark uses CUDA.
To train the graph workspace with one seed and evaluate its checkpoints, run

```sh
python -m v3.benchmark --models anchored --seeds 17 --skips --out runs/graphs
python -m v3.validate runs/graphs
```

The graph benchmark generates synthetic data locally. Use a new output directory
for each run. Checkpoints and metrics are local outputs. No pretrained
weights are included.

## Experiments

Each benchmark tests a different part of the architecture. The scaling and
image-question experiments use a fixed population of 16 slots.

| Task | What the benchmark tests | Guide |
| --- | --- | --- |
| Shared multimodal classification | Train one workspace on six tasks | [TESSERA-1](baseline/README.md#tessera-1) |
| Operator induction | Fit, store and reuse a program | [Numeric baseline](baseline/README.md#operator-workspace) |
| Spoken motion | Answer spoken questions about moving digits | [Motion baseline](baseline/README.md#spoken-motion) |
| Segmentation | Dynamic slots and independent task exits | [Oxford-IIIT Pet](vision/segmentation/README.md) |
| Classification | Learned routing and early exits | [Fashion-MNIST](vision/README.md) |
| Scaling | Model width and recurrent depth | [CIFAR-100](vision/README.md#cifar-100-scaling) |
| Image questions | Dependence on visual evidence | [COCO and VQA](vision/README.md#image-questions) |
| Tabular data | Regression with adaptive slots and classical controls | [Regression](tabular/README.md) |
| Text | Character generation and prompt compression with autoregressive decoders | [Text models](latent/README.md) |
| Arithmetic | Parallel decoding and carry propagation | [Addition](arithmetic/README.md) |
| Graph execution | Explicit references with intermediate labels or a single answer bit | [v3](v3/README.md) · [v4](v4/README.md) |
| Loops | Shared layers, scheduling and controlled Russian queries | [Examples](loops/README.md) |

## License

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE) is a source-available license. Section 2 excludes Anthropic and related parties and applies to redistribution and derivatives.
