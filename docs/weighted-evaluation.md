# Who gets a vote?

One person heard a bell ring for **3 seconds**. Three people heard it
ring for **9 seconds**. You can give everyone the same estimate: **6**
or **8 seconds**. Which would you choose?

**Count each recording once and 6 wins. Count each listener once and
8 wins.** The predictions stayed fixed. Only the question changed.

<img class="tr-cover" src="assets/weighted-evaluation.webp" width="1200" height="400" alt="Air flows around a wing toward two microphones. Some paths have many more measurement points than others.">

## Count the listeners

In the [two-row CSV](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/bells/listeners.csv),
`seconds` is what happened. `short` always predicts 6 and `long` always
predicts 8. Run these commands from the repository root:

```sh
{{#include ../design/start.txt:listeners}}
```

The first two commands score the `long` column. Try `--prediction short`
in both. In [lesson 35](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/listeners.ipynb),
change `audience` in step 2 to **2**. Or set the second recording to two
listeners below. What happens if you switch from RMSE to MAE?

<div class="tr-response tr-paired" data-listeners role="group" aria-label="Change the number of listeners and compare two fixed estimates" hidden>
<template><!--
{{#include ../examples/bells/listeners.csv}}
--></template>
</div>

| Votes for 3 s / 9 s | RMSE ↓ at 6 s | RMSE ↓ at 8 s | MAE ↓ at 6 s | MAE ↓ at 8 s |
| --- | ---: | ---: | ---: | ---: |
| 1 / 1 · per recording | 3.000 s | 3.606 s | 3.000 s | 3.000 s |
| 1 / 2 | 3.000 s | 3.000 s | 3.000 s | 2.333 s |
| 1 / 3 · per listener | 3.000 s | 2.646 s | 3.000 s | 2.000 s |

At **6 s** both misses are 3 s. At **8 s** the misses are 5 s and 1 s.
With one vote per listener, the larger miss counts once and the smaller
one counts three times:

- **MAE ↓** averages distances: `(5 + 3 × 1) / 4 = 2 s`.
- **RMSE ↓** averages squared errors before taking one square root:
  `√((25 + 3 × 1) / 4) = √7 ≈ 2.646 s`.

`rows` is **2**, `weight_sum` is **4** and `effective_rows` is
**4² / (1² + 3²) = 1.6**. The last number describes how concentrated
the weights are. It reaches 2 when both rows have equal positive
weight. Four listeners do not create four independent recordings.

## Score a saved model

Use the same [weighted training recipe](row-weights.md) in a fresh run:

```sh
cargo tabrivet train examples/bells/weighted.yaml --run runs/listeners
cargo tabrivet evaluate runs/listeners/latest.safetensors examples/bells/listeners.csv
cargo tabrivet evaluate runs/listeners/latest.safetensors examples/bells/listeners.csv --weight-column listeners
```

<details>
<summary>Open the YAML recipe</summary>

```yaml
{{#include ../examples/bells/weighted.yaml}}
```

</details>

The `share` column controls **training**. Here the last epoch predicts
about 8.003 s, so the scores differ slightly from the fixed 8 s example.
The `listeners` column controls **only the last evaluation**. A saved
model never supplies a weight column for you. The training run still
chose its best epoch by ordinary validation RMSE.

Use a separate weight column, outside the inputs and target. Every
weight must be **zero or between 0.000001 and 1,000,000 inclusive**.
All rows must be valid, even those with zero weight. A batch can have
zero total weight; the file must have some positive weight. The report
uses one denominator across the file, including a short final batch.
Multiplying every weight by the same positive factor preserves the scores
when all the new weights are in range.

Use the basic `evaluate` mode for weights. Run detailed diagnostics,
thresholds, temperature adjustments or calibration separately. To see
**individual groups** in a classifier, use [a grouped report](groups.md).
For rankings, [each eligible query](rank-map.md) already gets one vote.
For grouped cross-validation, `cross-validate --group subject --equal-groups`
uses the split plan’s counts directly. Compare
[one vote per person, window or fold](cross-validation.md#count-windows-or-folds).

## Score another library’s predictions

Have a saved TabRivet run? Use [`score-folds`](score-folds.md) with the original training
CSV for [grouped predictions](tuning.md#save-held-out-predictions-in-source-order)
or [later forecast weeks](time-folds.md#rescore-the-saved-forecasts).

For a combined file, name the target and prediction columns as in the
bell example. For two files, keep labels and weights together. Here is
a complete example with the [Iris recipe](quickstart.md):

```sh
cargo tabrivet train examples/iris/multiclass.toml --run runs/irises
cargo tabrivet predict runs/irises/best.safetensors examples/iris/test.csv -o runs/irises/scores.csv
cargo tabrivet score-predictions examples/iris/test.csv --target species --classes 3 --scores runs/irises/scores.csv
```

`--scores` can point to another library’s CSV. Use **all** probabilities
in class-ID order, including both columns for a binary classifier. The
scorer determines the class itself. Use a full probability export rather
than a top-k shortlist.

| Prediction format | Arguments after `--target COLUMN` | Scores |
| --- | --- | --- |
| Number in original units | `--prediction estimate` | RMSE ↓, MAE ↓, R² ↑ |
| Positive expected count | `--prediction rate --poisson` | Mean deviance ↓, RMSE ↓, MAE ↓ |
| Predicted 90th percentile | `--prediction p90 --quantile 0.9` | Pinball loss ↓, coverage ◎ |
| `probability_0` through `probability_9` | `--classes 10` | Log loss ↓, accuracy ↑, macro F1 ↑ |
| Named columns for classes 0 and 1 | `--probabilities other,spam` | The same three classifier scores |

- For any format above, choose `--weight-column NAME` for explicit
  weights or `--equal-groups NAME` for equal total weight per group.
  Omit both for one vote per row. `positive_rows` and `zero_rows` include every input
  row between them. `min_positive` and `max_weight` give the range.
- Both files must have headers and matching row counts. By default,
  **row position is the only alignment check**. To catch a reorder, put
  a unique key in both files and pass `--row-id key`. It compares
  nonblank IDs exactly, including spaces. It does not check uniqueness
  or join rows. Save `input_sha256` and `scores_sha256` with the report.
- Class labels are integer IDs starting at 0. Use 2–256 probabilities
  in `[0, 1]` whose sum is within `0.000001` of 1. The lowest ID wins a
  tie. The scorer uses the values as written. Only log loss applies a
  floor of `1e-15` to the probability of the true label.
- **Macro F1 ↑** gives every declared class one vote after computing
  F1 from its weighted counts. A class with no true or predicted weight
  contributes zero. For regression, R² is `null` when all targets with
  positive weight are identical. Poisson labels must be whole counts
  from 0 to 16,777,216. For a quantile strictly between 0 and 1, compare
  the weight fraction at or below the prediction with the requested level.

### Give each group one vote

When one person supplies many more observations than another, compare
the score per row with the score per person. You only need the person
ID on the labeled side. The same rule works for [bus stops](cross-validation.md#nine-trips-two-stops):

```sh
cargo tabrivet score-predictions examples/stops/train.csv --target minutes --prediction forecast --equal-groups stop
```

Market has eight trips and Hill has one. The scorer assigns each Market
trip weight **1/8** and the Hill trip weight **1**. It pools the squared
errors before taking the square root. The result is **5 minutes**,
compared with **2.517** per trip or **4** if you average the two finished
RMSEs. For macro F1, the scorer pools weighted confusion counts first.

The first pass counts group IDs, even when the rows are interleaved.
The second scores the rows and checks that the labeled file still has
the same SHA-256. A separate `--scores` file is read once. The report
adds `group_column` and `groups` (the count). Use a different column
for `--row-id`, the target and each prediction in a combined file.

Use nonempty IDs of at most 256 UTF-8 bytes, with no control characters
or surrounding whitespace. `01` and `1` are different groups. The index
holds up to 262,144 distinct IDs and 16 MiB of ID text. A group can
have at most 1,000,000 rows because the minimum positive weight is 1e-6.

### Rust SDK

`cargo run --locked --no-default-features --example weighted_evaluation`
reads the same two rows without training. The code works with
`PredictionColumns::Probabilities(&["other", "spam"])` for two classes.

```rust,ignore
{{#include ../examples/weighted_evaluation.rs:2:}}
```

For separate files set `csv.scores = Some(path)` and optionally
`csv.row_id = Some("key")` before calling `report`. For a loaded
[`Predictor`](predict.md#use-the-rust-api), call
`model.evaluate_weighted(path, "listeners", 512)?`. Both return a
`WeightedReport` directly or in the `.report` field.

For automatic weights leave `weight_column` unset. This works in an
inference-only build and returns an `EqualGroupReport`:

```rust,ignore
use tabrivet::{PredictionColumns, PredictionCsv};

let csv = PredictionCsv::new("minutes", PredictionColumns::Regression("forecast"));
let result = csv.report_equal_groups("examples/stops/train.csv".as_ref(), "stop")?;
assert_eq!(result.groups, 2);
assert_eq!(result.report.metrics.score(), 5.);
```

For values arriving one at a time, keep **one accumulator** across
batches. `push` takes the actual value first, then the prediction and
the weight. A rejected row can be corrected and submitted again.

```rust,ignore
use tabrivet::WeightedScores;

let mut score = WeightedScores::regression();
score.push(3., 8., 1.)?;
score.push(9., 8., 3.)?;
let report = score.finish()?;
assert_eq!(report.weight_sum, 4.);

let mut mail = WeightedScores::classification(2)?;
mail.push_probabilities(0, &[0.8, 0.2], 1.)?;
mail.push_probabilities(1, &[0.6, 0.4], 3.)?;
println!("{:?}", mail.finish()?.metrics); // accuracy = 0.25
```

`RegressionScores::new()` accepts the same `push(actual, prediction, weight)`
calls. `finish()?.overall` gives the ordinary report and `pearson` gives
signed weighted Pearson correlation, or `None` when either series is
constant on positive-weight rows. The accumulator uses constant space.
For pooled out-of-fold correlation, feed every held prediction to one
accumulator. Two folds with targets `[0, 1]` and `[10, 11]` and predictions
`[10, 11]` and `[0, 1]` each have correlation +1. Pooled, it is −99/101.

Use `GroupedRegressionScores::new(max_groups)?` with
`push(group, actual, prediction, weight)` to separate persistent offsets
from variation within groups. Keys can recur across batches. Each group
uses one running summary; zero-mass groups count against the limit. The
report omits keys and weights group means by their share of total mass:
`overall` RMSE² = `bias_rms`² + `within_group_rms`². A high bias component
can suggest a calibration study. Learn corrections on separate training
groups and keep the evaluated rows held out.

Use `WeightedScores::poisson()` for rates or
`WeightedScores::quantile(0.9)?` for p90. For raw classifier outputs,
`push_logits` accepts one binary class-1 logit or a multiclass slice.
Keep logits and probabilities in separate accumulators. Memory is
constant for a number and proportional to class count for a classifier.
Run `cargo doc --no-deps --lib` for signatures and more examples.

### Weighted binary average precision

Use `WeightedBinaryScores` when the ranking itself needs row weights. It
returns the same weighted log loss, accuracy and macro F1, plus
non-interpolated **average precision ↑** for class 1. Pass probabilities
as `f64`, so distinct scores do not merge merely because they round to
the same `f32`.

```rust,ignore
use tabrivet::WeightedBinaryScores;

let mut mail = WeightedBinaryScores::new();
mail.push_probabilities(1, &[0.2, 0.8], 0.5)?;
mail.push_probabilities(0, &[0.2, 0.8], 1.5)?;
mail.push_probabilities(1, &[0.7, 0.3], 1.0)?;
let report = mail.finish()?;
assert!((report.average_precision.unwrap() - 5. / 12.).abs() < 1e-12);
assert_eq!(report.positive_weight, 1.5);
assert_eq!(report.weighted.metrics.rows(), 3);
```

The tied 0.8 scores enter together: precision is 1/4 at that threshold.
At 0.3 it is 1/2. Their gains in positive weight are 0.5 and 1.0, giving
`(0.5 × 1/4 + 1.0 × 1/2) / 1.5 = 5/12`. Zero-weight rows count as
physical rows but do not enter the ranking. A valid stream with no
positive-class weight has `average_precision = None`; all-zero weights
are still an error. As with `WeightedScores`, weights are zero or in
`[1e-6, 1e6]`. AP divides nonzero weights by their maximum before
accumulation; the common scale does not change the result.

This opt-in accumulator keeps one score and weight per nonzero-weight
row, then sorts them: space is linear in those rows and sorting is
`O(rows log rows)`. The ordinary `WeightedScores` path remains
constant-space for a fixed class count. Weights describe the evaluation
population; evaluate on held-out groups if the goal is performance on new
groups.

## Which seed wins?

Two Spambase classifiers see the same **875 validation messages**.
One gets three more ordinary messages right. The other catches two more
spam messages. With one vote per row, the first wins by **one message**.

| TabRivet seed | Other mail correct | Spam correct | Accuracy ↑ per row | Accuracy ↑ per class |
| --- | ---: | ---: | ---: | ---: |
| 42 | 522 / 542 | 308 / 333 | 94.8571% | 94.4012% |
| 123 | 519 / 542 | 310 / 333 | 94.7429% | 94.4248% |

Give every ordinary message weight **1/542** and every spam message
**1/333**. Each class now has total weight 1. Weighted accuracy is the
average of the two recalls: `(522/542 + 308/333) / 2` for seed 42.
The gain of **2/333** outweighs the loss of **3/542** for seed 123.
This is [balanced accuracy](metrics.md#class-labels-and-probabilities).
Use observed labels to answer this question about the scored split.
They cannot tell you how much spam tomorrow’s inbox will receive.

Try **Spambase → Validation → Class**. Compare seeds 42 and 123.
All three metrics switch leaders. Now try **Digits → Test → Log loss**
and watch the order of seeds 7 and 123. A difference of **0.000005**
is hard to see in a bar. Read the values and the order below them.

<div class="tr-response tr-paired" data-weighted-evaluation role="group" aria-label="Compare fixed predictions per row, sweep or class" hidden>
<template><!--
{{#include ../design/weighted-view.json}}
--></template>
</div>

<div class="tr-figures">
<img src="assets/benchmark-weighted-spam.svg" alt="Spambase validation log loss ↓. Seed 42 beats 123 by message, 0.15505 vs 0.15632. By class 123 wins, 0.16122 vs 0.16241.">
<img src="assets/benchmark-weighted-digits.svg" alt="Digits test log loss ↓. TabRivet’s mean prediction beats XGBoost by image, 0.12423 vs 0.13318, and by class, 0.12479 vs 0.13339.">
</div>

## Compare the same predictions

We reused the [three-fit comparison](ensemble.md#compare-the-three-tasks)
with official XGBoost 3.4.1 `gbtree`. All 18 fits kept their original
checkpoints and validation decisions. Each library used seeds **42, 7,
123** and the same training-only transforms on each task.

| UCI dataset | Train / validation / test | Inputs | One vote per group |
| --- | ---: | --- | --- |
| [Airfoil](airfoil.md) | 887 / 307 / 309 | Five measurements including log ratios | Each of 21 sweeps per scored split |
| [Spambase](spam.md) | 2,871 / 875 / 855 | 57 message statistics | Each of two labels |
| [Digits](digit-votes.md) | 3,054 / 769 / 1,797 | 64 pixel counts | Each of ten digits |

In a wind-tunnel sweep the angle, chord, speed and displacement stay
fixed while frequency changes. Test sweeps have **8 to 19** readings.
Give each of a sweep’s `n` readings weight `1/n`. For RMSE, average
the 21 **mean squared errors** and take one square root. Averaging
21 square roots would give a different score.

**Mean score** averages the three individual metrics. **Mean prediction**
scores the average of the three dB estimates or probability vectors.
The first five rows of each block are TabRivet. XGBoost produced
identical exports across seeds, so we show it once.

- **Airfoil:** even with one vote per sweep, the mean improved validation
  RMSE from **2.433374 to 2.358378 dB**, but MAE worsened from **1.658126
  to 1.688958 dB**. The original rule kept one fit.
- **Spambase:** XGBoost led on test log loss under both rules. Among
  TabRivet fits, the mean beat seed 42 on test log loss but lost on
  accuracy under both rules.
- **Digits:** XGBoost beat seed 42 on test log loss. Averaging the three
  networks reversed that result under both rules. On validation,
  changing from images to classes also swapped seeds 42 and 7 on macro F1.

<details>
<summary>Airfoil · all validation and test scores</summary>

{{#include ../design/weighted-airfoil.md}}

</details>

<details>
<summary>Spambase · all validation and test scores</summary>

{{#include ../design/weighted-spam.md}}

</details>

<details>
<summary>Digits · all validation and test scores</summary>

{{#include ../design/weighted-digits.md}}

</details>

## What do weights cost?

On **56,000 Spambase rows** the median paired wall cost was **+2.342 ms**
for evaluation with the network and **+0.981 ms** for scoring a CSV.
Peak RAM rose by **49,152** and **16,384 bytes** respectively. Both
commands read the same labeled file with the extra column present.
Only the weighted run uses its values.

<div class="tr-figures">
<img src="assets/benchmark-weighted-time.svg" alt="Model wall time ↓. Airfoil 19.080 to 19.924 ms; Spambase 114.951 to 118.139 ms; Digits 260.982 to 257.088 ms.">
<img src="assets/benchmark-weighted-ram.svg" alt="Model peak RAM ↓. All medians were below 4.8 MiB. The paired increases were 81,920, 49,152 and 81,920 bytes.">
</div>

**Model** means `evaluate`, including inference. **CSV** means
`score-predictions` on probabilities or numbers already exported.
Measurements go from **unit → explicit weights**. Wall time includes
startup and exit. The inner scoring timer covers reading and scoring
the two CSVs. Plain `evaluate` has no matching inner timer.

{{#include ../design/weighted-time.md}}

Each Δ is the **median of the six paired differences**. For Digits
inference, the separate medians suggest a saving. But the weighted
run took longer in four pairs, with a median increase of **3.660 ms**.
The paired wall cost increased in all six comparisons.

{{#include ../design/weighted-ram.md}}

<div class="tr-figures">
<img src="assets/benchmark-weighted-csv-time.svg" alt="CSV wall time ↓. Airfoil 10.639 to 10.865 ms, Spambase 39.573 to 41.053 ms, Digits 72.843 to 75.533 ms.">
<img src="assets/benchmark-weighted-csv-ram.svg" alt="CSV peak RAM ↓. All six medians are between 3.75 and 3.79 MiB.">
</div>

Each process used the same release inference-only binary on an Apple
M5 Pro, macOS 26.4.1, Rust 1.100.1. Repeat validation 64 times in order,
including seed 42’s predictions, with one header. Use one CPU thread
and batches of 512 for inference. Exclude one warm-up pair, alternate
the order over six measured pairs and record peak RSS through exit.
Repetition makes timing easier to measure; quality uses the original rows.

### Replay the study

```sh
cargo xtask weighted-evaluation --archive
cargo xtask weighted-evaluation --archive --json
```

The [frozen protocol](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/f398318/benchmarks/weighted-evaluation-protocol.md)
and [measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/b1f0dcf/benchmarks/results/native-weighted-evaluation.json)
cover **96** scores of exports, **18** direct weighted model evaluations
and **84** timing processes including warm-ups. A separate Rust calculation
checked the scores by averaging inside each group first.

The model reads targets as `f32` and computes log loss from logits.
The export scorer reads decimal targets and predictions as `f64`.
The largest difference in Airfoil RMSE was **0.0000002435 dB**.
No true-label probability in the native exports reached the log-loss
floor. For model settings, timing outliers and the full verification
procedure, see the [benchmark notes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/b1f0dcf/benchmarks/README.md#weighted-evaluation).

## What does counting groups cost?

`--equal-groups` gave **exactly the same scores** as a prepared weight
column for all 36 [Bench Atlas exports](bench-atlas.md#do-ramps-still-help-with-extra-features).
The extra scan added **0.101 ms** on grouped Concrete and **0.990 ms**
on Housing, with **32 KiB** more peak RAM on each of the three tests
(paired medians). If you already have the weights, the explicit column
lets you skip that scan.

{{#include ../design/bench-group-scoring.md}}

These are **offline CSV scores**. Both modes read the same labels and
predictions, checking row IDs. Score time covers reading and scoring.
Wall time includes startup and exit, which can obscure small differences.
Peak RSS covers the scoring process through the report. Preparing an
explicit weight column and running the model are outside these times.

We ran 144 fresh processes on the same Apple M5 Pro with an inference-only
release build. Each pair ran in both orders. We took the median across
orders per file, then across the 12 files per split. The four models and
three seeds share test rows. [Replay the measurements and check every report](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/README.md#score-the-exports-with-equal-group-weights).
