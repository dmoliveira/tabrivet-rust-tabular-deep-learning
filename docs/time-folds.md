# How much history should you keep?

It’s **15:30 on 11 March**. You need a forecast for 16:30. Can the
model use the 15:40 reading to choose its best checkpoint? That reading
is earlier than the target, but it’s still ten minutes in the future.

<img class="tr-cover" src="assets/time-folds.webp" width="1200" height="400" alt="Steam from a kettle crosses three views of the same house, from sunrise to night. A wren sits beside the clock.">

## Move the clock

Choose **4 rows** for both gaps. Check the last selection label against
the first forecast time. Return to **5 rows**, then move to fold 4.
Which window gets longer?

<div class="tr-response" data-time-folds role="group" aria-label="Explore the two training histories, label arrival times and weekly errors" hidden>
<template><!--
{{#include ../design/time-folds.json}}
--></template>
</div>

Both models make a new forecast every ten minutes for **one reading
an hour ahead**. The **origin** is when you make the forecast. The
**target time** is when you learn the answer. We assume the answer
arrives immediately. That lets the previous window finish exactly at
the next window’s first origin.

| At the start of fold 0 | Gap of 5 rows | Gap of 4 rows |
| --- | --- | --- |
| Last training reading, 4 March | 14:40 | 15:00 |
| First selection forecast made, 4 March | 14:40 | 14:50 |
| Last selection reading, 11 March | 15:30 | 15:40 |
| First evaluation forecast made, 11 March | 15:30 | 15:30 |

Why **five**, if an hour is six steps? The reading at 15:30 is already
available. Skip 15:40, 15:50, 16:00, 16:10 and 16:20. The first target
is 16:30. If the meter reports late, allow for that delay too.
If outcomes can arrive out of order, [audit their arrival times](#which-labels-are-missing).

## Preview five weeks

```sh
cargo tabrivet time-folds examples/energy/forecast.yaml --time target_time --origin origin_time --test-rows 1008 --selection-rows 1008 --gap 5
```

This scans the recipe’s **training CSV** in file order. Read `windows[0]`
in the JSON. Row numbers start at zero, skip the header and exclude the
right endpoint. For example, `0..6611` ends at row 6610.

<details>
<summary>Starting with just one CSV? Use this recipe.</summary>

Save this as `weeks.yaml` beside `train.csv`. Substitute that path for
`examples/energy/forecast.yaml` in `time-folds` or `backtest`. These
are the same settings as the bundled recipe.

```yaml
version: 1
data: {train: train.csv}
{{#include ../examples/energy/forecast.yaml:3:}}
```

Both commands create selection windows from `data.train`. They ignore
`data.validation` if you supply a full recipe. In TOML, put just
`train = "train.csv"` under `[data]`. For a direct `train` command,
use the [two-file recipe written for a fold](#write-one-week-and-fit-a-model).

</details>

Try `--gap 4`. The error names **data row 6618**, counting from one.
It’s the first selection row (index 6617) in that shorter-gap plan.
The planner stops there because the 15:00 label on 4 March wasn’t
available at 14:50. It catches this before training starts.

| Purpose | Fold 0 | Fold 4 |
| --- | --- | --- |
| Expanding: fit on all earlier rows | `0..6611` | `0..10643` |
| Rolling: fit on the last 28 days | `2579..6611` | `6611..10643` |
| Selection: choose when to stop | `6616..7624` | `10648..11656` |
| Evaluation: score the chosen model | `7629..8637` | `11661..12669` |

The preview uses **Expanding**. Append `--max-train-rows 4032` for
**Rolling**. Only the start of training changes. Both leave a week
for selection and a five-row gap on each side of it. A model keeps
its weights for the evaluation week, while its input readings update.
Older readings can still contribute to [precomputed lags](energy.md#what-goes-into-one-row).

## Fit and score all five weeks

```sh
cargo tabrivet backtest examples/energy/forecast.yaml --time target_time --origin origin_time --test-rows 1008 --selection-rows 1008 --gap 5 --out-of-fold --run runs/weeks
```

Use a new directory. Each week starts with a fresh network and
preprocessing fitted on its training history. `fold-000/validation.csv`
chooses the checkpoint for week one. Only then does the runner score
`fold-000/test.csv`. The next fold moves **both** windows forward.
The recipe’s original validation file plays no part in these decisions.

Open `runs/weeks/report.json`. Which question are you asking?

| Question | Field | Expanding, seed 42 |
| --- | --- | ---: |
| Which epoch did week one use? | `folds[0].best_epoch` | 7 |
| How large were the errors that week? | `folds[0].metrics.rmse` ↓ | 100.34 Wh |
| How large were the errors across all 5,040 readings? | `pooled.rmse` ↓ | 90.03 Wh |
| What was the average of the five weekly scores? | `equal_fold.rmse` ↓ | 89.60 Wh |

**Why do the last two numbers differ?** Pooled RMSE takes one square
root after averaging all squared errors. The weekly mean takes five
square roots first. Each week has the same number of readings, so the
two ways of averaging **MAE** agree: 48.58 Wh.

Switch the test score from **RMSE** to **MAE**, then try **R²**.
The predictions stay the same. Which scores depend on where one
week ends and the next begins?

<div class="tr-response" data-backtest role="group" aria-label="Compare pooled, mean and individual weekly scores for one native backtest" hidden>
<template><!--
{{#include ../design/backtest.json}}
--></template>
</div>

<details>
<summary>All six runs · pooled score / mean of weekly scores</summary>

{{#include ../design/backtest-seeds.md}}

Lower RMSE and MAE are better. Higher R² is better. Pooled R² uses
one mean for the full test period. The weekly scores use five different
means. Each row uses its own five models and one export.

</details>

`out-of-fold.csv` contains **only** the evaluation weeks. Its first
row is `source_row=7630, fold=0`: one-based data record 7,630, or index
7,629 in the preview. Omit `--out-of-fold` for metrics only.

<details>
<summary>Weights, saved files and interrupted runs</summary>

- `--weight-column NAME` adds `weighted.pooled` and `weighted.equal_fold`.
  Each test window needs a positive weight. Use zero or a value from
  `1e-6` through `1e6`. [Training weights](row-weights.md) are separate.
- Each `fold-000/`, `fold-001/`, … holds three CSVs and a `fit/` directory
  with the selected `best.safetensors`, logs and checkpoints. The model
  for the last week is trained only on earlier history. There is no
  automatic final fit or best-week selection.
- `report.json` marks a complete run. An interrupted run can leave
  individual fits. Choose a fresh folder to start again.

</details>

[Budget time, RAM and disk](#what-does-one-backtest-cost) for a full
run, including the five fits and the prediction export.

## Rescore the saved forecasts

Keep the original `train.csv` intact. Pairing its first 5,040 readings
with the export would score the wrong dates. Give `score-folds` the
**whole file** and the target name from your recipe:

```sh
cargo tabrivet score-folds runs/weeks examples/energy/train.csv --target appliances_wh
```

Look for `first_source_row: 7630`, `last_source_row: 12669` and
`rows: 5040`. Which RMSE ↓ do you get? There’s one calculation across
the entire test period: **90.03 Wh** for Expanding with seed 42.
MAE ↓ is **48.58 Wh**. The earlier 7,629 readings count toward the
file fingerprint but contribute no errors.

You can move `report.json` and `out-of-fold.csv` together to a machine
with just the inference build. The scorer reads each CSV once, checks
both SHA-256 hashes, verifies the record numbers and test windows, and
reconstructs each test file’s fingerprint in memory. There’s no label
file to prepare or checkpoint to load. Use a trusted report: its hashes
identify the data, and you supply the target column yourself.

[Match the first forecast to its reading](score-folds.md#match-a-prediction-to-a-reading)
or [try all 15 saved runs](score-folds.md#try-it-without-training) without fitting.

To change the evaluation weights, pass `--weight-column NAME` for a
column already in the original CSV. Only test rows need weights, and
at least one must be positive across the full period. For classification
or [ranking](cross-validation.md#rescore-a-shorter-list), the same
command reads the task from the report.

## Write one week and fit a model

```sh
cargo tabrivet time-folds examples/energy/forecast.yaml --time target_time --origin origin_time --test-rows 1008 --selection-rows 1008 --gap 5 --holdout 0 -o runs/march
cargo tabrivet train runs/march/config.yaml --run runs/march-fit
cargo tabrivet evaluate runs/march-fit/best.safetensors runs/march/test.csv
```

Use new output directories. The generated recipe fits preprocessing and
weights on `train.csv`. Its `validation.csv` picks the checkpoint. Open
`test.csv` for scoring only after that choice. The five evaluation weeks
are disjoint. A later fit can use earlier evaluation readings once they
have arrived.

**Have a CSV but no recipe?** This version writes just `train.csv` and
`test.csv`. Add `--selection-rows 1008` for a third file.

```sh
cargo tabrivet time-folds --input examples/energy/train.csv --time target_time --origin origin_time --test-rows 1008 --gap 5 --holdout 0 -o runs/two-way
```

## Plan in Rust

`TimeSplit::plan` needs only a row count. `CsvTimeFolds` also checks the
clocks and fingerprints the source. Both work with `--no-default-features`.

```rust
use tabrivet::data::{CsvTimeFolds, TimeAxis, TimeSplit};

let options = TimeSplit {
    test_rows: Some(1008),
    selection_rows: 1008,
    gap: 5,
    max_train_rows: Some(4032),
    ..Default::default()
};
assert_eq!(options.plan(12669)?[0].train, 2579..6611);

let axis = TimeAxis::new("target_time").with_origin("origin_time");
let plan = CsvTimeFolds::from_recipe("examples/energy/forecast.yaml", axis, options)?;
for (i, week) in plan.summary().windows.iter().enumerate() {
    println!("{i}: train {:?}, evaluate {:?}", week.train, week.test);
}
plan.write(0, "runs/rolling-week".as_ref())?;
```

With the default `train` feature, use that same plan to run all five
weeks. `backtest` uses the defaults; `backtest_with` also accepts
export, evaluation weight and cancellation options.

```rust
let report = plan.backtest_with("runs/rolling", tabrivet::BacktestOptions {
    out_of_fold: true,
    ..Default::default()
})?;
assert_eq!(report.pooled.rows(), 5040);
println!("First week: {:?}", report.folds[0].result.metrics);
```

Rescore that run with `FoldExport`, available with `--no-default-features`.
Opening the run reads its report (up to 16 MiB). Scoring verifies the
two CSVs before returning a result. `None` gives each reading one vote.

```rust
let saved = tabrivet::FoldExport::open("runs/rolling")?;
let scores = saved.score_predictions("examples/energy/train.csv", "appliances_wh", None)?;
assert_eq!(saved.first_source_row(), 7630);
assert_eq!(scores.report.metrics.rows(), 5040);
println!("Pooled RMSE ↓ {:.4} Wh", scores.report.metrics.score());
```

The [complete example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/backtest.rs)
fits Expanding and checks the rescored RMSE against the saved result.

```sh
cargo run --locked --release --example backtest
```

- **Sizes count rows by default.** `folds` accepts 2–1,024 and defaults to 5.
  `test_rows` defaults to `rows / (folds + 1)` rounded down. The initial
  training prefix gets any remainder. Uneven sampling means equal row
  counts can span different lengths of time.
- **Use one ordered series.** `--time` must increase strictly in row mode.
  Fixed-width text sorts by UTF-8 bytes. Use a single time zone and
  format such as `YYYY-MM-DD HH:MM:SS`. For signed 64-bit counters use
  `--time-order integer` or `axis.order = TimeOrder::Integer` on a
  mutable axis. Keys must be nonempty, at most 256 bytes and free of
  control characters and surrounding whitespace.
- **Supply `--origin` to check availability.** Origins may repeat but
  cannot go backwards or exceed their targets. Without this column the
  planner can check order, but cannot tell when you made a prediction.
  You still need to build features using only information available then.
- **Keep clocks out of the model.** Recipes require positive selection
  rows. A clock column cannot be a feature, label or weight.
  For ranking, [keep each query together](folds.md).

Run `cargo doc --no-deps --lib --open` for `data::TimeWindow`,
`data::TimeSummary` and the `CsvTimeFolds::from_csv` alternative.
If you already have a `Config` in memory, pass it to
`CsvTimeFolds::from_config(&config, axis, options)`.

## Several readings at the same time

Suppose several sensors report together. To keep every reading at a
given target time on the same side of each boundary, use
`--unit timestamps` with `time-folds` or `backtest`. Every length,
including the gap and the options ending in `-rows`, now counts
**distinct target times**. A missing day consumes no space in a gap.

```sh
cargo tabrivet time-folds --input sensors.csv --time t --origin o \
  --time-order integer --unit timestamps --folds 2 --test-rows 1 \
  --selection-rows 1 --gap 1 --max-train-rows 2
```

For example, take target times `1, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 8, 8`
and forecast each reading two ticks earlier (`o = t − 2`). The first
selection label arrives at 5, just in time for the forecast at 5 for
target 7. The same gap protects the choice of checkpoint from late
training labels.

| Fold | Train at | Skip | Select at | Skip | Test at | Test records |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 2, 3 | 4 | 5 | 6 | 7 | 1 |
| 1 | 3, 4 | 5 | 6 | 7 | 8 | 3 |

Omit `--max-train-rows` to expand each history back to time 1.
The input must already be in nondecreasing time order. With integer
ordering, `08`, `+8` and `8` all belong to the same timestamp.
The planner needs enough distinct times for at least one training
timestamp after reserving selection, gaps and all the tests.

In Rust, pass `TimeUnit::Timestamps` as the final argument to
`CsvTimeFolds::from_csv_with_unit`, `from_recipe_with_unit` or
`from_config_with_unit`. The preview records `input.groups = 8` and
the backtest records `source.groups = 8`. Window ranges still count
physical records from zero, so the two tests are `9..10` and `10..13`.
The planner scans the clock again to map boundaries, retaining only
the cuts. `score-folds` checks those cuts against the original CSV.

**Which error should you report?** Suppose the first test has an error
of 3 and the next three errors are 1 each. The two window RMSEs are
3 and 1. `equal_fold.rmse` gives each window the same weight and returns
2. `pooled.rmse` gives each reading the same weight and returns
√((9 + 1 + 1 + 1) / 4) ≈ **1.732**.

## Which history worked better?

```sh
cargo notebooks kettle
```

[Lesson 41](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/kettle.ipynb)
trains both networks for **fold 0, seed 42**. Open
`expanding/model/metrics.jsonl` and `rolling/model/metrics.jsonl`.
The lowest selection RMSE picks the epoch in each run. Compare that
score with what the chosen model did the following week. All readings
and errors are in watt-hours (Wh).

| History | Training mean | Epoch | Selection RMSE ↓ | Evaluation RMSE ↓ | Evaluation MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expanding | 95.45 | 7 | 89.02 | 100.34 | 53.27 |
| Rolling | 96.94 | 3 | 88.79 | 99.88 | 53.57 |

Here Rolling lowers RMSE but raises MAE. In `forecasts.csv`, look
at offset 394. At 09:10, both networks predict
less than 190 Wh for 10:10. The meter actually reads **860 Wh**.
Even repeating the last value, 290 Wh, comes closer on that row.

{{#include ../design/lesson-costs.md:kettle}}

**Keep the expanding history for this recipe.** In the last week alone,
Rolling had lower native RMSE averaged across seeds, **89.15 vs 90.18 Wh**.
Across all five weeks it had higher pooled RMSE for **every seed**.

<div class="tr-figures">
<img src="assets/benchmark-time-folds-rmse.svg" alt="Expanding gives the lowest pooled RMSE for both models: TabRivet 89.80 Wh and XGBoost 90.85 Wh. Repeating the last reading scores 114.42 Wh.">
<img src="assets/benchmark-time-folds-mae.svg" alt="XGBoost with expanding history has the lowest MAE at 45.81 Wh, compared with TabRivet at 48.49 Wh.">
</div>

**RMSE ↓** gives extra weight to large misses. **MAE ↓** is the
average absolute miss. Both are in watt-hours (Wh); lower is better.
For each seed, pool the 5,040 errors before computing either score.
Then average the three scores. Averaging five weekly RMSEs or combining
the models’ predictions would answer different questions.

<details>
<summary>Compare every week with repeating the last reading</summary>

{{#include ../design/time-folds-weeks.md}}

</details>

<details>
<summary>Check the three seeds · changes are Rolling minus Expanding RMSE in Wh</summary>

{{#include ../design/time-folds-seeds.md}}

</details>

We set the rule [before fitting](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/time-folds-protocol.md):
prefer Rolling only if mean native RMSE falls by at least 1%, every
seed improves and mean MAE stays level or falls. Instead, RMSE rose
**1.77 Wh (1.97%)** and MAE rose **1.24 Wh**. The weeks share training
history and come from one home.

## Time, RAM and saved size

<div class="tr-figures">
<img src="assets/benchmark-time-folds-wall.svg" alt="Within TabRivet, median fit wall falls from 0.3313 to 0.2450 seconds with Rolling. Within XGBoost it falls from 0.1015 to 0.0739 seconds.">
<img src="assets/benchmark-time-folds-ram.svg" alt="Median peak RSS falls from 11.83 to 11.42 MiB for TabRivet and from 20.30 to 16.98 MiB for XGBoost.">
</div>

{{#include ../design/time-folds-costs.md}}

Compare the two histories **within each model**. Native wall time
includes CSV preprocessing and checkpoints. The tree timer starts with
prepared matrices and includes exporting predictions. Peak RSS measures
resident RAM through saving the model. Each number is the median of 15
fits on an Apple M5 Pro with one CPU thread. Lower costs are better.

## What does one backtest cost?

**One command fits five networks.** With Expanding, the median command
took **1.85 seconds** and used **13.125 MiB** of peak resident RAM.
All six commands together matched the earlier comparison’s 30 selected
models and 30,240 individual forecasts exactly.

<div class="tr-figures">
<img src="assets/benchmark-backtest-wall.svg" alt="Median wall time for all five fits and the export: 1.8515 s with Expanding and 1.4303 s with Rolling.">
<img src="assets/benchmark-backtest-ram.svg" alt="Median peak RAM through exit: 13.125 MiB for Expanding and 12.594 MiB for Rolling.">
</div>

{{#include ../design/backtest-costs.md}}

Use **wall** and **exit peak** to budget a command, including planning
and writing the report. The report’s own `elapsed_seconds` starts
after planning. Its RAM reading comes before the report is written.
Each column shows the median of three fresh processes on an Apple M5 Pro.
These costs cover all five weeks, unlike the single-fit numbers above.

**Disk space.** The planner checks the clock and the two boundaries.
A third pass writes one temporary CSV. Five separate `time-folds
--holdout` commands with `--origin` would scan the source **15 times**
instead of **3**. That counts source reads only. Training rereads the
saved splits.

{{#include ../design/backtest-disk.md}}

The temporary file starts at the first retained training row. It is
released before the report is written. Also allow space for the
checkpoints, logs and optional export (about 130 kB here).

```sh
cargo xtask backtest --archive
cargo xtask backtest --archive --json
```

These commands check the [six saved reports and costs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#one-command-for-five-weeks)
offline using the earlier predictions. No fitting or XGBoost installation is needed.

## Replay the comparison

```sh
cargo xtask time-folds --archive
cargo xtask time-folds --archive --json
```

The replay uses the [Energy training data](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/examples/energy)
and saved predictions. The original validation and test readings stay
outside this comparison. Both the width-48 network and XGBoost 3.4.1
used the same 55 training-fitted channels. Selection RMSE chose the
epoch or tree round for each fit.

See the [data extraction, settings and scikit-learn check](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#five-later-weeks-of-electricity-readings).
Source: Luis Candanedo, [UCI Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Which labels are missing?

You’re choosing a model just before day 20. An order placed on day 10
arrives late on day 20. Another, placed on day 12, already arrived on
time. What late rate can you see when you choose the model?

Try `audit-labels` on six fictional orders. Each row records the day of
purchase, the day the outcome became known and a late flag.

```csv
{{#include ../examples/shipments/clock.csv}}
```

```sh
cargo tabrivet audit-labels examples/shipments/clock.csv --origin purchase --available arrival --target late --time-order integer --validation-start 10 --test-start 20
```

Read `validation` in the JSON. **One label was visible**, and that order
was on time. Change `--test-start` to `21`. Now both labels are visible:
the late rate goes from **0% to 50%**. The third validation order still
has no outcome.

- **Origin** assigns the window. Before day 10 is `fit`, days 10 through
  19 are `validation`, and day 20 onward is `test` in the first run.
  Equal origins stay together. Rows can be in any order.
- **Availability** decides which labels count. A label must arrive at or
  after its origin and **strictly before** the next window to be `visible`.
  An arrival on the boundary is `excluded`. Here we take a snapshot just
  before the cutoff. The [meter example](#move-the-clock) instead uses a
  reading as soon as it arrives. Test has no closing cutoff.
- **Outcome** must be `0` or `1`. Leave both arrival and outcome empty
  for `unobserved`. These rows never count as negatives. `eventual` combines
  visible and excluded labels. Each `positive_rate` is `null` when its
  denominator is zero.

Use three distinct columns. Omit `--time-order integer` for fixed-width
text such as `YYYY-MM-DD HH:MM:SS`. Use the same time zone, width and
precision for both columns and cutoffs. Rust compares bytes without
parsing dates. Integer clocks accept signed 64-bit ticks.

The Rust API works without `train`. It reads a strict UTF-8 CSV once,
keeps counts and a file digest, and writes no split.

```rust
use std::path::Path;
use tabrivet::data::{LabelAudit, TimeOrder};

let mut audit = LabelAudit::new("purchase", "arrival", "late");
audit.order = TimeOrder::Integer;
let file = Path::new("examples/shipments/clock.csv");
let window = audit.report(file, "10", "20")?.validation;
assert_eq!(window.visible.positive_rate, Some(0.0));
assert_eq!(window.eventual.positive_rate, Some(0.5));
assert_eq!(window.unobserved, 1);
```

### Did the cutoff hide more late orders?

On [Olist](bench-atlas.md#which-orders-will-arrive-late), the validation
cutoff kept **85.48% of on-time deliveries** but only **20.61% of late
deliveries**. Switch to **Fit** to compare the earlier window. Each bar
uses all observed deliveries of that kind as its denominator.

<div class="tr-response" data-label-audit role="group" aria-label="Olist delivery labels visible by outcome" hidden>
<template><!--
{{#include ../benchmarks/bench_atlas/label-audit.json}}
--></template>
</div>

The table shows **late / delivered**. *No label* counts purchases
without an observed delivery, including cancellations. The 131 excluded
late orders help explain the validation sample. Using them to select
the model would have required knowing the future.

{{#include ../design/bench-label-audit.md}}

We ran the inference-only CLI on all **99,441 purchases** in source
order. Scan time covers reading, checking, hashing and counting a
4,117,124-byte CSV. Wall time includes launching the process. The
first launch took 605 ms end to end, including 13.38 ms for the scan.
Peak RSS covers the process. The measurements exclude archive extraction,
CSV creation and model inference.
[Replay the audit](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/README.md#audit-delayed-labels).

[What happens if you wait four weeks?](bench-atlas.md#what-if-we-wait-four-weeks)
Compare how many labels became visible for the same purchases with how
the different training schedules changed test scores.
