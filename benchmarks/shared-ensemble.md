# Three predictions from one file

Compare **S** (one network), **I** (three independent fits) and **H**
(one shared network with three members). The [frozen protocol](shared-ensemble-protocol.md)
asks whether **H can replace I for storage**. Compare both against S for
quality as a separate question.

**Result: no replacement on these three tasks.** Sharing saved 64–65%
of the deployed bytes, but each dataset missed a different quality
limit. Compared with S, H passed on Digits and I passed on Digits and
Spambase. A single network remains the default.

[Recorded fits and processes](results/native-shared-ensemble.json) ·
[Exact predictions](results/shared-ensemble.csv.gz) ·
[Rust replay](../xtask/src/compare/paired/ensemble/shared.rs)

## Reproduce the results

```sh
cargo xtask shared-ensemble --archive
cargo xtask shared-ensemble --archive --json > shared.json
cargo xtask shared-ensemble
cargo xtask shared-ensemble --include-test
cargo xtask shared-ensemble --archive runs/shared-ensemble.YOUR_RUN
```

The first two commands replay the published results with Rust and the
bundled data. No trained weights or external ML runtime are needed.
The third command fits the models and stops at validation. The fourth
starts a fresh run and adds test predictions **after** all validation
choices have been saved. The last replays your own directory and also
checks fitted files, copied CSVs, matrices, training histories, configuration,
process receipts and build-overlap logs. Preserve the directory intact.

## Results

On 17 December 2026 in Sydney, we ran the native CPU release CLI at
[`8b00e77`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/8b00e77cc7fb2c5d22af63f151f64b319751bef0)
on an Apple M5 Pro, 18 CPUs, 64 GiB, macOS 26.4.1, Rust 1.100.1.
Other jobs ran on the host. The guard below applies to serving only.
We kept the first valid collection, `runs/shared-ensemble.qNkwKq`.

**Quality.** Each pair is the primary / first secondary loss ↓.
For Airfoil use RMSE / MAE in dB. For Spambase and Digits use log
loss in nats / Brier. Compare within the same row.

| Data | Split | S ↓ | I ↓ | H ↓ | Change I → H ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Airfoil | Validation | 2.454813 / 1.665983 | 2.375211 / 1.699997 | 2.422740 / 1.690202 | +2.00% / −0.58% |
| Airfoil | Test | 2.264313 / 1.735240 | 2.081424 / 1.590393 | 2.028410 / 1.522034 | −2.55% / −4.30% |
| Spambase | Validation | 0.155052 / 0.043017 | 0.151343 / 0.041913 | 0.150410 / 0.041806 | −0.62% / −0.26% |
| Spambase | Test | 0.202066 / 0.056409 | 0.198387 / 0.055297 | 0.197309 / 0.057207 | −0.54% / +3.45% |
| Digits | Validation | 0.051430 / 0.022456 | 0.045322 / 0.021479 | 0.032735 / 0.019247 | −27.77% / −10.39% |
| Digits | Test | 0.144611 / 0.064545 | 0.124228 / 0.054912 | 0.135040 / 0.053438 | +8.70% / −2.68% |

* **Airfoil:** the smaller model exceeded the 1% validation RMSE
  allowance. Both ensembles also raised validation MAE versus S. The
  test improvements do not change those decisions.
* **Spambase:** H lowered test log loss versus both alternatives, but
  raised Brier by 3.45% versus I and 1.42% versus S.
* **Digits:** H made **60** test errors versus **64** for I and **78**
  for S. Its log loss was 8.70% above I and 6.62% below S. Of 1,797
  images, H reduced true-class log loss on 1,348 and raised it on 449.
  Summed over those two sets, the changes were −51.362 and +70.790
  nats. This explains why the average rose despite more correct guesses.

**Storage and training.** Values are S / I / H. These are separate
fits with different stopping times, not repeated timing trials.

| Data | Best bytes ↓ | Saved I → H | Fit wall ms ↓ | Peak RSS MiB ↓ |
| --- | ---: | ---: | ---: | ---: |
| Airfoil | 11,348 / 34,044 / 12,148 | 64.32% | 1,606 / 5,570 / 4,093 | 11.438 / 11.438 / 11.547 |
| Spambase | 36,972 / 110,916 / 39,140 | 64.71% | 588 / 1,884 / 1,188 | 12.453 / 12.484 / 12.828 |
| Digits | 132,960 / 398,880 / 142,680 | 64.23% | 1,145 / 4,189 / 3,746 | 18.953 / 19.062 / 19.672 |

**Serving.** Each arrow shows two medians, I → H. The percentage and
win count refer to paired prediction times only. H loaded in less time
in all 36 pairs and recorded a lower exit peak in 29. No workload met
the prediction speedup criteria for any of the three comparisons.

| Data | Rows | Load ms ↓ | Predict ms ↓ | Paired change ↓ · H wins | Wall ms ↓ | Peak RSS MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Airfoil | 307 | 0.306 → 0.169 | 8.138 → 7.813 | +0.57% · 3/6 | 15.890 → 15.349 | 9.086 → 9.070 |
| Airfoil | 9,824 | 0.302 → 0.160 | 21.495 → 24.618 | +1.27% · 3/6 | 27.974 → 31.809 | 9.164 → 9.156 |
| Spambase | 875 | 0.362 → 0.187 | 10.328 → 10.097 | −0.12% · 3/6 | 16.818 → 16.041 | 9.492 → 9.445 |
| Spambase | 28,000 | 0.350 → 0.188 | 91.385 → 93.535 | +1.80% · 2/6 | 97.174 → 99.722 | 9.594 → 9.492 |
| Digits | 769 | 0.525 → 0.244 | 14.753 → 14.280 | −3.83% · 4/6 | 21.297 → 20.218 | 10.125 → 9.727 |
| Digits | 24,608 | 0.550 → 0.244 | 238.583 → 234.421 | −0.12% · 3/6 | 244.901 → 240.547 | 10.141 → 9.805 |

In `shared.json`, choose an entry of `datasets`. Read `validation.metrics`
and `test.metrics` for the eight predictions, `mean_member_losses` for
the average of individual scores, and `comparisons.H_vs_I` for the
change, row counts and decision on that split. `selected` uses validation;
`recommended` requires both splits. `costs` includes the individual
fits. In `serving[1].H_vs_I.predict_ms.pairs`, the six rows are
`[independent, shared]` for the 32-copy file. The same structure holds
for `load_ms`, `wall_ms`, `peak_bytes` and `peak_mib`.

## Audit the archive

The manifest records 12 fits, 569 epochs and 16,881 updates. All nine
independent model content digests and full validation histories matched
the [earlier run](results/native-ensemble.json). The individual and
combined predictions reproduced all 24 prior native CSVs byte for byte.
An independent calculation checked all 48 exports across **4,912**
validation and test rows, both ordered means, the loss changes and all
decisions. A separate float32 implementation verified the three shared
files and their predictions (absolute tolerance `2e-6`). Inference-only
exports with three threads and batch size 61 reproduced all 24 shared
CSVs exactly.

The guard recorded 243 busy checks before attempts. It discarded one
partial attempt after H in round 3 on 9,824 Airfoil rows, then reran
H, S and I. The ledger includes that output digest and all 126 accepted
processes: 18 warm-ups and 108 measured. Independent replay checked every
process and all 18 paired comparisons. No peak readings were missing.

For direct extraction, decompress `shared-ensemble.csv.gz` as one stream.
Follow manifest `cases` in order, validation then test within each case,
and take `csv_bytes` per export. Read the three `independent.fits` in seed
order, `independent.means`, `members` in index order and `shared.exports`.
Each CSV has its own header. Check `csv_sha256` for each slice. The
format stores each distinct digest once; this run has 48 distinct digests.

| SHA-256 | Value |
| --- | --- |
| Cargo.lock | `0b31fcada22e1ef1bb7563bb9b03eb6e7ff142bd51b037beb3ec3cbdc169fb25` |
| Release CLI | `5397d98b50243fce71af0ed69f2d883c3893e87a43a5dc81bf613d7c5f07760a` |
| Validation lock | `6228d780336c0b96b26487156d826c2ea7e48479085c247a6098adfd08bf357f` |
| Manifest | `f608f2c640bd08407e3784dc2e9f3cebdb8119a9803e649125139675940beed6` |
| Compressed CSVs | `9e7907e44b9e4729010552be332c1c365b817b9ae00069931f3d6e997ed0b130` |
| Expanded JSON on this host, including newline | `ac1a115fcf7a8e802dec723b3e9105cb5de7ef042e2c0ac0543dae3ac2a97241` |

## What each model sees

The three UCI datasets are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [attribution, archive checks and extraction instructions](../examples/README.md).
The [pinned recipes and split hashes](../xtask/src/compare/paired/ensemble/design.rs)
are the same as in the [independent study](README.md#average-three-predictions).

| Dataset | Rows | Train / validation / test | Inputs → channels | Width × blocks | Batch | Epoch limit / patience | Threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Airfoil](https://doi.org/10.24432/C5VW2C) | 1,503 | 887 / 307 / 309 | 5 → 10 | 32 × 2 | 32 | 200 / 25 | 1 |
| [Spambase](https://doi.org/10.24432/C53G6X) | 4,601 | 2,871 / 875 / 855 | 57 → 114 | 48 × 1 | 64 | 30 / 5 | 1 |
| [Digits](https://doi.org/10.24432/C50P49) | 5,620 | 3,054 / 769 / 1,797 | 64 → 128 | 96 × 2 | 128 | 40 / 6 | 2 |

* **Airfoil:** keep all frequencies of a wind-tunnel setting together.
  Hash the four setting fields, sort the distinct settings, then take
  64, 21 and 21. Use angle and the logarithms of frequency, chord,
  speed and displacement thickness relative to chord.
* **Spambase:** hash the 57 message measurements, keeping identical
  vectors together. Use 60/20/20 hash buckets. Retain repeated examples
  and conflicting labels. This split cannot separate senders.
* **Digits:** hash the 64 ink counts of each example in the original
  training file into 80/20 buckets. Preserve the original 1,797 test
  examples from 13 other writers. Only test separates writers.

Fit means and population standard deviations on training alone. Keep
one missing flag per input, even when every value is present. Replay
rebuilds the encoded float32 matrices, targets and hashes from the CSVs.
Score in file order. These splits have been studied before.

All three recipes use SiLU, AdamW with learning rate 0.003 and weight
decay 0.01, and checkpoints every 1,000 updates. Shuffle buffers hold
32, 64 and 16 batches respectively. Only Spambase uses dropout and
[gradient clipping](#clipping-in-the-frozen-recipes).

## Select once

Run the native CPU release build. Fit seeds 42, 7 and 123 in order for I;
reuse 42 for S. Fit H at 42 by adding only `shared_members: 3` to `model`.
The two ensembles both make three forward passes per row. I has three
separately selected epochs. H shares its hidden weights and selects one
epoch by evaluating the combined predictions. Each fit keeps its first
strictly best validation epoch, with its own patience.

For each row add the three restored predictions or the three probabilities
of each class in order in `f64`, then divide once. Verify both means
bit for bit against member CSVs. A tie goes to the lowest class ID.
`S`, `I7` and `I123` in the JSON are the three independent predictions.
`H0`, `H1` and `H2` are the shared members. `I` and `H` are their means.

* **Airfoil:** RMSE ↓ and MAE ↓ in dB use the original decimal targets.
  Equal-sweep RMSE ↓ takes the square root of the average of the sweep
  mean squared errors. Training uses float32 targets.
* **Classifiers:** log loss ↓ uses natural logs, divides each true-class
  probability by the row sum and floors it at `f64::EPSILON` as in the
  [earlier comparison](ensemble-protocol.md#compare-predictions). The
  training check for H uses the SDK’s unadjusted probability mean and
  `1e-15` floor. Brier ↓ uses the exported probability of spam or the
  sum of ten squared class errors per digit. Report accuracy ↑, spam
  average precision ↑ with tied scores grouped and digit macro F1 ↑
  over all ten classes.
* **Per row:** count lower, equal and higher absolute errors or true-class
  log losses. The mean of three individual losses describes the members;
  score their mean prediction to evaluate the ensemble.

For H to replace I, the deployed file must be at least **40% smaller**
and each of the first two losses may rise by at most **1%** relative
to I. To replace S for quality, an ensemble must lower the first loss
by at least **1%** without raising the second. Require each check first
on validation and again on test. A test improvement cannot rescue a
failed validation check. `selected.json` binds all nine decisions to
the recipes, inputs, executable, histories, selected epochs, model
digests, sizes and validation exports. Timing and RAM play no part.

## Measure the work

Count deployed `best.safetensors` bytes with headers and fitted profiles.
Verify the parameter count against each file’s float32 payload. Count
all updates through stopping, including patience. Each fit runs once
in a fresh process. For I, sum sequential wall times and file sizes
and take the highest fit peak. Treat the fits as single observations.

For serving use one thread, 512 rows per batch, one new CLI process and
one fresh output per export. I keeps all three networks resident. Run
each validation file once and at 32 copies with a single header. The
throughput case repeats rows; it adds no quality evidence. Check every
output against the corresponding repeated reference bytes.

Warm up in SIH order, then measure SIH, ISH, HSI, SHI, IHS, HIS. Use
the [build guard](story-filter-isolation.md) before each triple and after
each side. A detected overlap discards the whole attempt. Retain the
first clear triple at each position and include all attempts in replay.
Boundary checks cannot rule out shorter interruptions or other system
activity.

Load includes model verification. Prediction includes CSV read, scoring
and atomic output. Wall time goes through process exit. Peak RSS at exit
is in bytes and MiB (1 MiB = 1,048,576 bytes); unavailable counters stay
null. All four costs are lower-is-better. Compare six independent process
pairs within the same rounds. Report arm medians, median paired differences
and strict wins. A prediction speedup requires a median of the six
within-round percentage changes of **−5% or less** and at least **five**
strict wins. The difference of the two medians need not equal the median
paired difference.

## Clipping in the frozen recipes

Clarification before collecting any S/I/H fits (17 December 2026, Sydney).
The [protocol](shared-ensemble-protocol.md) calls for an unchanged training
recipe and describes a “clipped AdamW step”. Apply clipping **when the
recipe requests it**, after combining the members’ and workers’ gradients.
Keep the same setting for every arm on that dataset:

| Dataset | `clip_norm` | Dropout |
| --- | ---: | ---: |
| [Airfoil](../examples/airfoil/regression.yaml) | off | 0 |
| [Spam](../examples/spam/classifier.yaml) | 1.0 | 0.10 |
| [Digits](../examples/digits/classifier.yaml) | off | 0 |

This retains the pinned single-network baselines. A three-member fit
takes one optimizer step per positive-weight batch, including for Spam.
