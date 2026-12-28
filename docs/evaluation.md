# Paired evaluation v1

The scorecard fixes 20 equally weighted tasks. This is a protocol and an
aggregator. Each task requires a separate data adapter and an audited run.
Reported development scores on MultiWOZ, QMSum and GRID are ineligible.

| Axis | Task IDs in order | Primary endpoint | Guard |
| --- | --- | --- | --- |
| Long memory | longmemeval, locomo | Answer token F1 on LongMemEval and LoCoMo after the final session | F1 on oldest evidence quartile |
| Revision | sgd-revision, woz-revision | Exact changed field on Schema-Guided Dialogue and WOZ 2.0 | Unchanged nonempty accuracy and clear accuracy where annotated |
| Streaming | qaconv, meetingbank | QAConv answer token F1 and MeetingBank summary ROUGE-L F1 from 128 retained turns | Same metric on longest quartile |
| Composition | cfq, smcalflow | Exact logical form on CFQ MCD1 and SMCalFlow unseen function pairs | Exact match on familiar combinations |
| Transfer | flickr8k-audio, coco-image | Caption retrieval R@1 from spoken captions and images with frozen text solver | Text retrieval R@1 |
| Adaptive depth | hotpotqa, musique | HotpotQA and MuSiQue answer token F1 with 1–4 rounds under equal average FLOPs | F1 on longest quartile |
| Online learning | daily-dialog, taskmaster | Next utterance content-word hit@1 on DailyDialog and Taskmaster-1 | Hit@1 on unseen context and word pairs |
| Parallel language | dialogsum, samsum | ROUGE-L F1 of parallel summaries on DialogSum and SAMSum | Unigram F1 |
| Mathematics | gsm8k, asdiv | Exact final numeric answer on GSM8K and ASDiv | Accuracy on longest quartile |
| Efficiency | latency-imdb, memory-agnews | IMDb median latency and AG News peak allocated GPU bytes | Classification accuracy |

Use official held-out splits when available and untouched. Otherwise use a
documented source-disjoint 80/10/10 partition by SHA256 of the source ID
modulo 10, with buckets 8 and 9 for validation and test. Group by dialogue,
meeting, image, question family or document before splitting. Respect the
named composition exclusions. Remove duplicates across partitions. Reject
previously inspected test examples. Freeze dataset revisions, IDs, adapters,
tokenization, evaluator versions and checksums before training. If an endpoint
cannot be measured, leave it missing. Changing a task requires a new version.

Use seeds 17, 29 and 41. Match training data, order, supervision, updates,
tuning trials, context and memory budgets. Match total and trainable parameter
counts and training FLOPs within 5%. Compare with a Transformer allowed to
communicate across fields and attend to all available evidence, causally
during online writes. Provide identical adapter options and validation
selection. Keep task input and output contracts identical. Parallel generation
may refine all positions together, without feeding back generated prefixes.
For transfer train only the new encoder, testing against the full held-out
gallery with all matching captions accepted. For forecasts exclude the 50
most frequent training words, predict before revealing the next utterance
and count abstentions as misses. Do not select test turns by future content.

Measure deployment costs on the same isolated GPU, precision and input
length (256 tokens), batch one, after 50 warmups over 1,000 synchronized
calls. Include model weights and live state. Report peak memory, median,
p95, throughput and rounds for both arms. Bootstrap paired differences
by independent source or timing block, averaging seeds within source,
10,000 resamples with seed 42. Report the 2.5 and 97.5 percentiles.

## Scoring

Run `python -m loops.scorecard < comparisons.json` with a JSON array
containing one object per task. Provide `task`, three `gains` in seed order,
interval bounds `low` and `high`, the smallest mean guard difference
`guard_delta`, and boolean audit flags `matched` and `held_out`. The caller
must verify the flags and interval against the raw measurements. Use
fractions, model minus control, or 1 minus model/control for costs.
Clip cost losses worse than doubling to −1 for scoring only.

A win requires all seeds positive, a positive lower bound, at least 0.03
mean quality gain or 0.10 cost reduction, and no guard worse by more than
0.01. Missing or ineligible comparisons prevent reporting a rate. Ties
receive no credit. A 70–80% result requires 14–16 wins across all 20 tasks.
