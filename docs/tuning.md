# Tune across seeds

Does dropout help a small classifier? Change the width and dropout rate,
train each combination three times and compare **mean validation log loss**.
Log loss penalizes confident mistakes. [Lower is better](metrics.md#class-labels-and-probabilities).
The test split stays closed.

## Run a small search

From the checkout, use the [Car Evaluation classifier](recipes.md#classify-text-categories)
and the bundled `examples/cars/grid.yaml`:

```yaml
{{#include ../examples/cars/grid.yaml}}
```

```sh
cargo tabrivet tune examples/cars/classifier.yaml --grid examples/cars/grid.yaml --run runs/grades-grid
```

Each fit starts from scratch. One runs at a time, with the base recipe’s
thread budget and early stopping rule. The runner checks the training and
validation hashes across fits. Use a fresh output folder for each search.
To see the fit count first, replace `--run runs/grades-grid` with `--dry-run`.

## Read the leaderboard

Native Rust CPU, 1,152 training rows, 288 validation rows. The last column
is the population standard deviation of three scores, a measure of seed
variation on **this split**.

![Three fits per setting. Width 32 with zero dropout has the lowest mean validation loss and the widest spread.](assets/validation-grid.svg)

| Trial | Width | Dropout | Mean log loss ↓ | Std. dev. |
| ---: | ---: | ---: | ---: | ---: |
| **3** | **32** | **0** | **0.0977** | **0.0110** |
| 4 | 32 | 0.1 | 0.1134 | 0.0026 |
| 1 | 16 | 0 | 0.1248 | 0.0050 |
| 2 | 16 | 0.1 | 0.1400 | 0.0011 |

Here dropout reduced the spread but increased the average loss at both
widths. The winning trial scored 0.1098, 0.1001 and 0.0831. Taking just
the best of those would overstate what to expect.

Run `cargo notebooks tuning` to [inspect the individual fits](notebooks.md)
and the winning model’s probability errors.

- **`report.json`** records input fingerprints and resolved parameters.
  For each seed, `metrics` gives the full validation report at `best_epoch`.
  `completed_epochs` counts all passes, including the wait for improvement.
  `elapsed_seconds` covers training, validation and checkpoints after the
  input scan. Trials are sorted by the mean of the seeds’ selected validation
  scores. Exact ties keep grid order.
  Each trial’s `buffers` gives its [training input budgets](scale.md#size-a-shuffle-block).
  `peak_rss_mib` measures peak RAM for the **current process**. Trials share
  a process, so use separate `train` commands to compare their memory use.
- **`selected.yaml`** contains the winning settings, absolute input paths
  and the first seed listed in the grid. **`selected_model`** in the report
  points to that seed’s existing `best.safetensors`. Here that is seed 7.
- **`trial-003/seed-7/`** and the other runs have the usual logs and
  [checkpoints](training.md#checkpoint-files-and-recovery). Use
  [`tune --resume`](#finish-a-search-in-stages) on the search directory
  to pick up an interrupted fit and continue with the remaining seeds.

To [average the predictions](ensemble.md) instead, pass the model paths
from one trial to `ensemble` in seed order. Compare its validation
score with the first seed before deciding which to use.

To reproduce the selected fit, then evaluate it **once** after all choices
are final:

```sh
cargo tabrivet train runs/grades-grid/selected.yaml --run runs/grades-final
cargo tabrivet evaluate runs/grades-final/best.safetensors examples/cars/test.csv --detailed
```

## Compare one network with three shared members

On the same cars, [three shared members](ensemble.md#train-three-members-together)
beat one network on **two of three seeds**. Why did `tune` pick the
single network? Start with **42 + 7** below, then switch to **All three**.
Keep **Log loss ↓** selected. Lower is better.

<div class="tr-response tr-paired" data-member-grid data-adaptive role="group" aria-label="Compare a single network with three shared members on the same training seeds" hidden>
<template><!--
{{#include ../design/member-grid.json}}
--></template>
</div>

<div class="tr-member-scores">

{{#include ../design/member-grid-loss.md}}

</div>

Shared cut loss by **0.009077** and **0.007690** on the first two seeds.
On seed 123 it added **0.023013**, more than both gains combined.
The search averages all three losses before rounding. It keeps the
first seed of the winning setting, so **Single, seed 42** supplies the
model even though seed 123 had the lowest loss.

To reproduce the calculation in [notebook 07](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/tuning.ipynb),
set `pairs` to `2` in step 5. Change it back to `3` and run just that
cell. It reads the same six saved scores as the chart.

<div class="tr-figures">
<img src="assets/benchmark-member-grid-loss.svg" alt="Validation log loss, lower is better. Shared wins on seeds 42 and 7. Single wins by a larger margin on seed 123.">
<img src="assets/benchmark-member-grid-hits.svg" alt="Correct grades out of 288, higher is better. Single and Shared score 274 and 278, 276 and 276, then 275 and 276.">
</div>

Switch to **Correct grades ↑**, seed **123**. Shared got one more car
right, yet its log loss was higher. Look at validation car **133**,
counting from 1 after the header. Both predicted grade 1. Single gave
the true grade (0) a **6.09%** chance and Shared gave it **0.79%**.
Log loss penalizes that second mistake more heavily.

### Run the six fits

Use the native CPU build. This is `examples/cars/members.yaml`:

```yaml
{{#include ../examples/cars/members.yaml}}
```

```sh
cargo tabrivet tune examples/cars/classifier.yaml --grid examples/cars/members.yaml --dry-run
cargo tabrivet tune examples/cars/classifier.yaml --grid examples/cars/members.yaml --run runs/car-members
```

`shared_members` counts the networks trained **together in one fit**.
The three members average their probabilities for each car. The search
then averages the validation losses of three **separate fits** per setting.
In `runs/car-members/report.json`, look for `leaderboard[0].mean_score`
and `selected_model`. A single network omits `shared_members` in the saved
recipe. The example’s original grid above lists seed 7 first; this one
lists 42 first.

<details>
<summary>Check the six model files, selected epochs and training times</summary>

{{#include ../design/member-grid.md}}

The whole search took **7.37 s** and peaked at **12.42 MiB** on one
Apple M5 Pro. The fits shared a process, so that peak covers all six.
Each row’s time covers training, validation and checkpoints after the
input scan. We used the same 1,152 training and 288 validation rows
for each fit. These results describe one split. See the
[saved predictions and reproduction steps](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#car-evaluation-member-grid).

</details>

### Inspect one car in Rust

The first command previews the grid. After the six fits, the second
loads the saved models and shows how each graded car 133.

```sh
cargo run --locked --example member_grid
cargo run --locked --example member_grid -- --models runs/car-members
```

The [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/member_grid.rs)
uses `Config` and `Grid` from `tabrivet`. Here `args.grid` is the path
passed to `--grid`, defaulting to `examples/cars/members.yaml`:

```rust
{{#include ../examples/member_grid.rs:plan}}
```

To train through the SDK, use a fresh directory:

```rust
let report = grid.run(&base, "runs/car-members-rust".as_ref(), None)?;
println!("Selected: {}", report.selected_model.display());
```

If the files are on an [external drive](config.md#use-an-external-drive),
both `Grid::load` and `--grid` accept paths such as `@data/cars/members.yaml`.
The base recipe still determines where to find the CSVs. You can move
the grid between sessions. To resume, keep the same settings and the
same resolved CSV paths.

## Keep each person together

Predicting **later readings** from the same person or home? Use
[`backtest`](time-folds.md#fit-and-score-all-five-weeks) so the model
can learn only from the past.

On [phone motion](motion.md#keep-each-person-in-one-split), consecutive
windows can share half their sensor readings. To measure performance on
**new people**, put every window from one person in the same fold.
`cross-validate` splits the recipe’s **training** file. It holds out one
fold at a time and trains on the others. The **validation** file stays
separate: four other people choose the best epoch for every fit.

```sh
cargo tabrivet group-folds examples/motion/classifier.yaml --group subject
cargo tabrivet cross-validate examples/motion/classifier.yaml --group subject --equal-groups --run runs/new-people
```

Fold 0 holds out **1,078 windows from three people**. The other 14
people supply 4,884 training windows. The model fits its transformations
on those 4,884 windows. It scores the 1,078 only after choosing a
checkpoint. Repeat for the other folds: each of the 5,962 windows is
scored once. [Compare predictions on new people and new rows](folds.md).

### Read a cross-validation report

Open `runs/new-people/report.json`. The CLI also prints this report.
Start with [nine trips at two bus stops](cross-validation.md#nine-trips-two-stops)
to see why the three RMSE summaries can differ.

- **`pooled`** computes one score across all held-out predictions. RMSE
  takes one square root after combining squared errors. Macro F1 uses
  global class counts. Ranking gives each eligible query one vote.
- **`equal_fold`** averages each of the five finalized scores. Each
  fold counts equally, even when its size differs. Counts are totals.
  R² is `null` if it is undefined in any fold.
- **`folds[i].metrics`** scores the held-out rows. **`selection`** inside
  each fold describes the separate validation performance at `best_epoch`.
  At the top level `source` and `selection` identify the original files
  by SHA-256, rows and distinct IDs.
- **`--equal-groups`** adds `weighted.pooled` with one unit of total
  weight per person. The split plan supplies the count: each of a person’s
  `n` rows gets `1 / n`. `weighted.equal_fold` averages the five scores
  after applying those weights within each fold. In this mode
  `weighted.inverse_group_size` is `true` and `weighted.column` names
  the ID. The minimum weight of `1e-6` allows up to 1,000,000 rows
  per ID. These weights affect only the additional scores.
- **`--weight-column visits`** instead computes `weighted.pooled` and
  `weighted.equal_fold` using [explicit row weights](weighted-evaluation.md)
  in the source file. Every fold needs positive mass. Training weights
  apply to fitting only. Choose at most one evaluation option. Ranking
  already gives each eligible query one vote and rejects both options.

Set `--folds` (default 5) and `--split-seed` (default 42) independently
of `training.seed`. Both CSVs need the same ID column and **no shared
IDs**. Keep IDs separate from features, targets and weight columns.
For ranking, omit `--group` to use `schema.group`. Sort each file by
query and include at least two relevance levels in every source query:
each query will train other folds. Each classification complement must
contain every declared class.

Fits run one at a time. A fresh directory holds `selection.csv` and
`fold-000/`, `fold-001/`, … with `train.csv`, `outer.csv` and `fit/`
including `best.safetensors`. Allow about five times the source CSV
size on disk for five pairs, plus the snapshot, models and checkpoints.
An interrupted run can leave individual fits; only a complete run
publishes the summary. If you use these scores to change the recipe,
evaluate the final fit on a fresh test set.

### Save held-out predictions in source order

How many good restaurants appear in a list of three instead of ten?
Use `--out-of-fold` to save the scores when fitting the five models.
Then change the list length without training or running a model again:

```sh
cargo tabrivet cross-validate examples/restaurants/ranking.yaml --out-of-fold --run runs/diner-folds
cargo tabrivet score-folds runs/diner-folds examples/restaurants/train.csv --target rating --top-k 1,3,5,10
```

The export returns to the order of **`train.csv`**, even when people
alternate between rows. `source_row` starts at 1 after the header.
`fold` starts at 0 and points to `folds[fold].model` in `report.json`.
That model trained without the row's entire group.

| Task | Remaining columns |
| --- | --- |
| Ranking | `score`, higher ranks first |
| Regression, Poisson or quantile | `prediction` in original units |
| Binary or multiclass | `prediction` (class ID), then `probability_0`, `probability_1`, … |

Keep the original CSV, `report.json` and `out-of-fold.csv`. The report
marks a complete run. `score-folds` reads the task and query column
from it. Pass the target name from your recipe. The command checks
`input_sha256` against `source.sha256` and `scores_sha256` against
`out_of_fold.sha256`, along with the row numbers and each fold’s
held-out records. You can move both output files together.
For a [backtest](time-folds.md#rescore-the-saved-forecasts) it also
checks the original history, then scores only the evaluation weeks.
[Trace a single prediction to its label](score-folds.md) in either kind of run.

For a classifier, try both weighting and export:

```sh
cargo tabrivet cross-validate examples/motion/classifier.yaml --group subject --equal-groups --out-of-fold --run runs/phone-folds
cargo tabrivet score-folds runs/phone-folds examples/motion/train.csv --target activity
```

The second command scores **windows** using all six probability columns.
The original report also scores **people** under `weighted.pooled`.
To rescore with a different weight already present in the original
CSV, pass `--weight-column NAME`. Both scoring modes use the same
predictions. External scoring reads decimal targets as `f64`
and floors true-class probabilities at `1e-15` for log loss. Direct
evaluation uses `f32` labels and logits. [See when scores can differ](weighted-evaluation.md).

For the merge, allow temporary disk space for four bytes per row per
raw network output (one for binary and scalar tasks, six for Motion).
The exporter reads the original IDs once more, checks the source hash
and buffers at most 8 KiB of predictions per fold. It uses one temporary
file for all the scores, even with 1,024 folds.
See [how list length affects recall](cross-validation.md#rescore-a-shorter-list)
and [the measured file sizes, time and peak RAM](cross-validation.md#how-much-does-one-csv-cost).

### Learn from predictions without exposing the test groups

Suppose a second model learns to correct the first model's errors.
A single `out-of-fold.csv` works for scoring the first model. Splitting
that file again can give the correction model information about its test
labels. Even a prediction for a different group can carry that information.

For example, give six sensors two readings each, with labels 0 through 5.
Hold sensors 4 and 5 out for evaluation. A predictor that averages the
other five sensors gives sensor 0 a feature of 3. Add ten to the labels
of sensors 4 and 5 and the feature becomes 7. **All four training features
move by 4.** Exclude both test sensors before making the inner folds and
the four means stay at 2, 5/3, 4/3 and 1. A refit on sensors 0–3 gives
both test sensors 1.5.

Use one directory per outer fold. This Rust example assumes `recipe`
has a `sensor` column in both files and at least four training sensors
left after each outer split:

```rust
use tabrivet::cross_validation::nested::{Plan, Role, Split};

let split = Split {
    outer_folds: 3, inner_folds: 4, outer_seed: 4, inner_seed: 17,
};
let plan = Plan::new(&recipe, Some("sensor"), split)?;
for k in 0..split.outer_folds {
    let outer = plan.outer(k)?;
    let dir = std::path::PathBuf::from(format!("runs/sensors-{k}"));
    outer.run(&dir, None)?;
    let export = outer.verify(&dir)?;
    for (slot, fit) in export.fits.iter().enumerate() {
        let use_for = match fit.predictions {
            Role::InnerTraining { .. } => "fit the correction",
            Role::OuterEvaluation => "score the correction",
        };
        println!("outer {k}, CSV fold {slot}: {use_for}");
    }
}
```

Within each directory, join `out-of-fold.csv` to the original source by
`source_row` (one-based). `fold` indexes `lineage.json`'s `fits` from
zero. Train a **fresh** correction on the inner rows for that directory,
including any preprocessing it learns. Score it once on the last slot.
Pool only those evaluation rows across directories. Each source row then
counts once. Pooling the inner rows across directories would expose the
test labels again.

Both levels balance physical row counts using whole groups. All labels
must be available. Inner fits omit their prediction groups and every
outer test group. Preprocessing uses only that fit's training rows.
Checkpoint selection uses a fixed `data.validation` whose IDs must be
disjoint from the entire source. For a custom learner, `outer.visit`
streams source positions and roles; `outer.check_label` checks an ID
before training, preprocessing or checkpoint selection.

Keep both inputs immutable and use a trusted producer. `verify` rebuilds
the assignments and checks file hashes, recipe, seeds, row order and
membership counts and hashes. It rejects global exports and reports a
missing record as unverified. Hashes cannot prove how an external model
was trained. The record omits paths, raw IDs and labels. Keep it private
along with the predictions: small sets of IDs may be guessable.

Fits run sequentially. Each outer fold needs one temporary split and
model at a time, plus the prediction spool described above. A successful
run publishes the two files together. With three outer and four inner
folds, the first stage needs 15 fits instead of three. To measure the cost
and compare the `outer_sha256` values on the same synthetic inputs:

```sh
cargo run --locked --release --example diagnostic_cost -- single-stage 24576
cargo run --locked --release --example diagnostic_cost -- nested 24576
```

For 12,288 interleaved two-row groups the outer predictions matched
exactly. A single-stage run writes 24,576 rows. The nested run writes
three files of that size, including the features for the second stage.

| Export | Fits | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: | ---: |
| Single stage | 3 | 323 (303–386) | 5.73 (5.56–5.89) |
| Nested | 15 | 1,576 (1,497–1,706) | 8.05 (7.83–8.17) |

Medians (ranges) of five alternating pairs after one warm-up pair on a
busy Apple M5 Pro, macOS 26.4.1, Rust 1.100.1. One thread, two epochs,
batch size 128, one 16-wide block and training seed 42. Time covers
planning, fitting, prediction and export. Peak RSS covers each fresh
process through export. The check of the outer predictions runs afterward.

### Fit all folds in Rust

```rust
use tabrivet::{Config, FoldOptions, FoldOutputs};

let recipe = Config::load("examples/motion/classifier.yaml".as_ref())?;
let options = FoldOptions { group: Some("subject"), ..Default::default() };
let outputs = FoldOutputs { equal_groups: true, out_of_fold: true };
let report = options.run_with(&recipe, "runs/people-sdk".as_ref(), outputs, None)?;
println!("Predictions: {}", report.out_of_fold.unwrap().path.display());
println!("All windows: {:?}", report.pooled);
println!("Mean of five scores: {:?}", report.equal_fold);
println!("Equal people: {:?}", report.weighted.unwrap().pooled.metrics);
```

For a report alone, `options.run_equal_groups(&recipe, path, None)`
gives each person one vote. For explicit weights, set `options.weight_column`
and call `options.run(&recipe, path, None)`. With neither weighting option,
use `tabrivet::cross_validate(&recipe, &options, path)`. All three methods
accept `Some(&stop)` with an `AtomicBool` for cancellation. For a runnable
ranking example:

```sh
cargo run --release --example cross_validate
```

### Save one split

To use a held-out fold **for checkpoint selection**, save its own recipe:

```sh
cargo tabrivet group-folds examples/motion/classifier.yaml --group subject --holdout 0 -o runs/people-0
cargo tabrivet train runs/people-0/config.yaml --run runs/fit-0
```

The fold now helps select its model. Treat the result as a validation
score and keep separate data for a final evaluation.

For `group-folds`, the recipe needs only `data.train` under `data`.
It ignores any existing `data.validation`. The command writes
`train.csv`, `validation.csv` and a checked
`config.yaml` with relative paths. If a fold loses a training class,
the check fails before publishing the directory. For ranking the recipe
already names the group. Here is a split by diner:

```sh
cargo tabrivet group-folds examples/restaurants/ranking.yaml --folds 5 --seed 42 --holdout 0 -o runs/diners-0
```

For a CSV without a recipe, use `--input data.csv --group customer`.
With `--holdout` and `-o`, this writes just the two CSVs. Leave IDs out
of the model inputs. Use exact, nonempty IDs of up to 256 UTF-8 bytes
with no surrounding spaces or control characters. `01` and `1` are different.
The CSV planner accepts 2–1,024 folds and up to 262,144 IDs or 16 MiB
of distinct ID text, whichever limit comes first.

### Reuse a plan in Rust

```rust
use tabrivet::data::CsvFolds;

let folds = CsvFolds::from_recipe("examples/restaurants/ranking.yaml", None, 5, 42)?;
for (id, size) in folds.plan().sizes().iter().enumerate() {
    println!("Fold {id}: {} diners, {} ratings", size.groups, size.rows);
}
folds.write(0, "runs/diners-sdk-0".as_ref())?;
```

`CsvFolds::from_config` accepts a `Config` already in memory.
For a binary `0`/`1` target, inspect `folds.binary_coverage("label")?`
before fitting. Each entry has `train` and `validation` counts and each
side exposes `auc_defined()`. To require both labels in every fold, use
`CsvFolds::from_binary_csv(path, "patient", "label", 5, 42)?`.
Its `coverage` contains only counts; `plan.write(0, output)?` routes the
original rows in order. `GroupFolds::from_binary_counts` accepts
`(id, [negative, positive])` pairs in memory.

Each label needs at least one distinct group per fold. Mixed groups cover
both labels; the remaining folds each receive one group of each kind.
Remaining groups go to the lightest fold, largest first. This guarantees
support without imposing a hard size limit. Inspect actual sizes, especially
when one group dominates. The default size-only planner stays unchanged.

To compare AUCs with similar support, request `BinaryBalance::Classes`:

```rust
use tabrivet::data::{BinaryBalance, GroupFolds};
let groups = (0..500).map(|i| (i, if i < 65 { [1, 1] } else { [2, 0] }));
let split = GroupFolds::from_binary_counts_with(groups, 5, 42, BinaryBalance::Classes)?;
assert_eq!(split.class_spread().positive, 0);
for side in split.coverage {
    assert_eq!(side.validation.rows(), 200);
    assert_eq!(side.validation.pairs(), 13 * 187);
    assert_eq!(side.train.positive, 52);
}
```

`CsvFolds::from_binary_csv_with(path, "patient", "label", 5, 42, BinaryBalance::Classes)?`
uses the same planner. It fixes the groups that guarantee coverage and
reassigns remaining groups of equal size only when the sum of squared
positive and negative fold counts decreases. Row and group totals stay
fixed. Unequal groups can leave a gap: `class_spread()` reports the largest
minus smallest count for each class. This heuristic can miss a feasible
optimum. The original constructors use `BinaryBalance::Rows`.

The counts API uses space proportional to the number of groups. Compare
`cargo run --release --example diagnostic_cost -- rows 500` and `classes 500`
for the same group count, physical rows, planning time and process peak RAM.

### When records share several IDs

If a new lab must also use unseen instruments, splitting by the exact
`(lab, instrument)` pair can still leak both IDs. Call
`plan.audit_links(&["instrument"], MissingLink::Reject)?` to count split
instruments and every affected row. The audit returns no ID values.
`CsvFolds::from_linked_csv(path, "lab", &["instrument"], MissingLink::Reject, 4, 42)?`
joins labs that share an instrument, including indirect links. Its `plan`
routes whole components and checks the source fingerprint again at write time.
Each column has its own namespace. `MissingLink::Ignore` skips empty
secondary cells; a primary ID is mandatory.

Check `components` and `largest_component` before fitting. Fold summaries
count primary groups. The linked index accepts 262,144 distinct keys and
16 MiB of key text across all columns. `distinct_keys` and `key_bytes`
report both totals. Repeated rows increase component size without adding
edges to storage.

Sometimes the same entity can appear under different column names. For
routes `10→20`, `20→30`, `30→40`, `50→60`, `60→70` and `80→90`, the
destination of one row can be the source of another. The default
column-by-column namespaces do not link those roles.

```rust,ignore
use tabrivet::data::{CsvFolds, MissingLink};

let spaces: &[&[&str]] = &[&["src", "dst"]];
let old = CsvFolds::from_linked_csv(path, "src", &["dst"], MissingLink::Reject, 4, 17)?;
let exposure = old.plan.audit_shared_links(spaces, MissingLink::Reject)?;
assert_eq!((exposure[0].distinct, exposure[0].divided, exposure[0].affected_rows), (9, 3, 5));

let linked = CsvFolds::from_linked_csv_with_spaces(
    path, "src", spaces, MissingLink::Reject, 3, 17,
)?;
assert_eq!((linked.components, linked.largest_component), (3, 3));
assert_eq!(linked.plan.audit_shared_links(spaces, MissingLink::Reject)?[0].divided, 0);
```

The shared audit counts a row once per key space even if several divided
IDs appear in it. It reports aggregate counts, not IDs, and checks the
source fingerprint in both scans. The planner and audit apply the same
key-count and byte limits across spaces. Each inner slice is one shared
namespace; separate slices stay independent even if values match. Include
the primary column only when it belongs to that namespace. Empty secondary
cells follow `MissingLink`, while the primary remains required.

To compare process peak memory, build the
[synthetic probes](training.md#measure-validation-costs) and run
`target/release/examples/diagnostic_cost single 65536` and
`target/release/examples/diagnostic_cost linked 65536`. Each scans
131,072 rows with two eight-byte identifiers. The linked plan indexes
twice as many keys and joins pairs of labs into 32,768 components.

`CsvFolds::from_csv` accepts an ordinary table. Already have the counts?
Use `data::GroupFolds::from_counts` and look up each ID with `fold`.
The plan stores one entry per ID. It puts the largest group first, then
keeps giving whole groups to the fold with the fewest rows. Equal loads
favor the lowest fold number. `--seed` orders equal-sized groups only.
Reordering source rows preserves assignments. It can still change the
order seen by the trainer. Ranking inputs must be sorted by query.

This rule balances **row counts**, not labels. The gap between folds
is at most the size of the largest group. For forecasting, [use
`time-folds`](time-folds.md) to keep both selection and evaluation
after training and check when the labels arrive.

### Hold out two independent group axes

To test a new depot under a new family of conditions, holding out only
the `(depot, family)` pair is not enough: both individual groups may
still appear in training. Plan each axis independently, then inspect
one pair of held-out folds. No target values are needed.

```rust
use tabrivet::data::{CrossedRole, CrossedSplit, GroupFolds};

let rows = [
    ("A", "X"), ("A", "X"), ("A", "Y"),
    ("B", "X"), ("B", "Y"), ("B", "Z"),
    ("C", "Y"), ("C", "Z"), ("C", "Z"),
];
let left = GroupFolds::from_counts(
    [("A".to_owned(), 3), ("B".to_owned(), 3), ("C".to_owned(), 3)], 3, 42,
)?;
let right = GroupFolds::from_counts(
    [("X".to_owned(), 3), ("Y".to_owned(), 3), ("Z".to_owned(), 3)], 3, 42,
)?;
let budget = CrossedSplit::bytes(rows.len(), 3, 3)?;
let split = CrossedSplit::from_rows(
    &left, &right, left.fold("B").unwrap(), right.fold("Y").unwrap(), &rows, budget,
)?;
let s = split.summary();
assert_eq!([s.train_rows, s.left_only_rows, s.right_only_rows, s.both_rows], [4, 2, 2, 1]);
assert_eq!(split.roles().filter(|role| *role == CrossedRole::Both).count(), 1);
# Ok::<(), anyhow::Error>(())
```

Here only `BY` tests both unseen groups. `BX` and `BZ` hold out the depot
only; `AY` and `CY` hold out the family only. Exclude those one-axis
rows from the joint score or report them separately. Holding out A and Z
produces an empty joint test set; its count is zero rather than being
filled with different rows.

An unheld group is not automatically familiar. If both `AX` rows are
removed and B and Y are held out, A in `AY` has no training support.
Neither does X in `BX`. The summary reports unsupported groups and
their affected one-axis rows on each axis.

The generic helper checks every key and per-group row count, but group
plans do not identify individual rows: callers must align the two keys.
Matching counts alone cannot prove the pairings. For CSVs, create two
`CsvFolds::from_csv` plans for distinct columns of the same path, then
call `left.crossed(&right, left_fold, right_fold, budget)`. It rejects
empty IDs and checks the source fingerprint on both scans. Values with
the same spelling on different axes remain in separate namespaces.

`CrossedSplit::bytes` budgets logical role and group-audit buffers for
one fold pair. It excludes the input, fitted plans, allocator overhead,
spare capacity, stack/inline state and CSV decoder. No feature rows or
all-fold copies are created. Fit preprocessing only on the rows marked
`Train`.

## Design your own grid

Start with two or three values for **one** parameter and the same seeds.
Keep the data, task and validation rule fixed. The grid accepts YAML or
TOML arrays for `width`, `blocks`, `batch_size`, `shuffle_batches`, `learning_rate`,
`weight_decay`, `dropout`, `min_delta` and `patience`. For classifiers, also try `label_smoothing`
and `class_weights`. Each weight setting is a list in class ID order:
`class_weights: [[1, 1], [1, 4]]` compares equal weights with extra
emphasis on class 1. Validation log loss stays unweighted.
See [how class weighting affects missed failures](decisions.md).

To [compare member counts](#compare-one-network-with-three-shared-members),
use `shared_members: [1, 3]`. Values 2–32 require native CPU classification
or point regression. The count varies after `blocks` and before `batch_size`
in grid order. Omit it to keep the base model’s count.

For numeric inputs, [compare scalar values and ramps](#compare-scalar-inputs-and-ramps)
with `piecewise_bins`. This axis varies after `patience` and before
`drop_features`.

For ranking, try `rank_weighting: [uniform, ndcg_at_10]`. Both fits at
each seed start from the same parameters and draw the same comparisons
at each update. The [restaurant grid](ranking.md#weight-the-first-ten-results)
compares six fits and keeps the first seed of the winning setting.

To keep the same [per-row weights](row-weights.md) across fits, set
`training.weight_column` in the base recipe. It multiplies any class
weights. When comparing batch sizes, remember that the weights are
normalized separately inside each batch.

Omitted axes inherit the base recipe. Use 1–256 distinct values per list.
For a full grid, multiply list lengths, including seeds. For a sampled
grid, multiply `sample.trials` by the number of seeds. Both allow
**2–256 fits**. Omit `seeds` to use the base seed.

| What you observe | First experiment |
| --- | --- |
| Both training and validation stall | Compare `learning_rate: [0.001, 0.003, 0.01]` |
| Both improve up to the last epoch | Increase the epoch budget before growing the model |
| Training keeps improving while validation worsens | Try `weight_decay: [0.0, 0.01, 0.05]`, then compare dropout |
| Confident classification mistakes | Try `label_smoothing: [0.0, 0.02, 0.05]` and check the [Brier score](classification.md) |
| Loss spikes | Set `clip_norm` or warmup in the [base recipe](config.md#regularization-and-optimization) |

The minimized score is log loss for classifiers, RMSE for regression,
mean deviance for counts, pinball loss for quantiles and `1 − NDCG@10`
for ranking. Repeated seeds measure optimizer variability. To measure
generalization across people, queries or time, repeat with new splits.

## Put a budget on a search

Suppose you can afford twelve fits. Should you try twelve settings once
each, or compare four settings on the same three model seeds? Here’s how
to do the second with the [restaurant ranker](ranking.md):

```yaml
{{#include ../examples/restaurants/search.yaml}}
```

```sh
{{#include ../design/start.txt:search}}
```

The dry run checks the recipe, grid and data paths. It doesn't read CSV
rows, train a model or create a directory. Look for `total_trials: 12`,
`fits: 12` and these four entries in `trials`:

| Trial | Width | Learning rate | Patience |
| ---: | ---: | ---: | ---: |
| 1 | 8 | 0.001 | 2 |
| 3 | 8 | 0.003 | 2 |
| 6 | 8 | 0.01 | 5 |
| 8 | 16 | 0.001 | 5 |

**Why are the numbers different from 1–4?** They refer to positions
in the full grid. For example, `trial-006/seed-7` means the same setting
in both searches. Patience changes fastest here. The CLI uses the
[Rust grid's field order](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/src/tuning.rs)
regardless of how you arrange YAML keys. Reordering values inside a
list changes the mapping.

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/restaurants/search.yaml --run runs/diner-search
```

- **`sample.seed`** chooses settings uniformly without replacement.
  `sampling.numbers` in `report.json` lists them in grid order.
  Raise `sample.trials` or pass `--trials N` with the same seed and
  lists to keep those settings and draw more. Use a new output directory.
  By default every fit starts fresh. [Reuse a finished search](#grow-a-completed-search)
  to train only the additional settings.
- **`seeds`** controls initialization and training. Each selected
  setting gets all three seeds, and the first seed of the winning
  setting supplies the model. Exact ties keep the lower trial number.
- **Omit `sample`** for all 12 settings and 36 fits. With sampling the
  full grid may have up to 4,294,967,295 settings. The planner checks
  even the unselected values but builds only the requested trials.
  The training scan still has to check the data and fitted input width.

### Preview the same search in Rust

```rust
use tabrivet::{Config, Grid};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base = Config::load("examples/restaurants/ranking.yaml".as_ref())?;
    let grid = Grid::load("examples/restaurants/search.yaml".as_ref())?;
    for budget in [4, 6] {
        let plan = grid.clone().with_trials(budget)?.plan(&base)?;
        let ids: Vec<_> = plan.trials.iter().map(|t| t.number).collect();
        println!("{} fits for trials {ids:?}", plan.fits);
    }
    Ok(())
}
```

Call `tabrivet::tune(&base, &grid.with_trials(6)?, "runs/diners-six")?`
to fit all six from scratch. Keep `Cargo.lock` with your grid and recipe.

## Finish a search in stages

Have time for six fits now and six later? Run these commands in separate
sessions. The first finishes trials 1 and 3, each with three model seeds.
The second finishes trials 6 and 8 and compares **all four**.

```sh
{{#include ../design/start.txt:recovery}}
```

The first command prints:

```json
{"status":"paused","fits":12,"completed_fits":6,"next_trial":6,"next_seed":42}
```

`--max-fits` counts **additional** fits in this session. You can stop
between seeds of one trial, or set another limit when you resume. A
partially observed grid has no winner. Look for `report.json` when
the last fit finishes. The same commands work on exhaustive grids.

**What if the job stops during a fit?** Press Ctrl+C once to save at a
batch boundary. Run the second command above to restore the optimizer,
shuffle position and validation history. During an input check, Ctrl+C
can cancel the scan with an error; run the same command again. After a
hard stop the active fit needs a [valid checkpoint](training.md#checkpoint-files-and-recovery).

Keep the recipe, grid, CSVs and backend the same. `search.json` identifies
the plan, including both input paths, all axis values and seed order.
One writer holds `search.lock`. For each completed fit, recovery checks
the saved recipe, `result.json` and the content hash of `best.safetensors`.
It checks the CSV bytes once for the whole reused prefix. New fits check
their own input scans against the same hashes. A different plan needs a
new folder. Searches created before `search.json` was introduced need
a fresh start too.

| `recovery` in a leaderboard entry | Work in the final session | `elapsed_seconds` |
| --- | --- | --- |
| `reused` | Verified a finished fit | Original fit time |
| `resumed` | Restored a checkpoint and finished that fit | Time after restore |
| Absent | Trained from scratch | New fit time |

For the time spent training **this session**, omit `reused` rows.
The per-fit timer excludes input checks. For end-to-end latency, time
the command through exit. Record RAM for each process separately.

### Pause and resume in Rust

```rust
use tabrivet::{Config, Grid, TuningOptions, TuningOutcome};

let base = Config::load("examples/restaurants/ranking.yaml".as_ref())?;
let grid = Grid::load("examples/restaurants/search.yaml".as_ref())?;
let path = std::path::Path::new("runs/diner-stages-sdk");
let first = TuningOptions { max_fits: Some(6), ..Default::default() };
if let TuningOutcome::Paused(p) = grid.run_with(&base, path, first)? {
    println!("Next: trial {}, seed {}", p.next_trial, p.next_seed);
    let rest = TuningOptions { resume: true, ..Default::default() };
    if let TuningOutcome::Complete(report) = grid.run_with(&base, path, rest)? {
        println!("{}", report.selected_model.display());
    }
}
```

To request a pause from another thread, pass `interrupt: Some(&stop)`
with an `AtomicBool`. `Grid::run` and `tabrivet::tune` still return a
complete report or an error. Use `run_with` to handle a pause explicitly.

### How much work does recovery save?

After six fits, resuming saved **2.93 seconds** at the median. It beat
restarting in all six pairs on one Apple M5 Pro CPU thread. Peak RAM
was slightly higher: **11.64 MiB** for resume and **11.54 MiB** for restart.

Trials 1 and 3 took **30 epochs**. Trials 6 and 8 took **58**. Halfway
through the list of fits, we had done just over a third of the training
passes. All the searches chose trial **6**, with mean validation
**NDCG@10 ↑ 0.859942**. They also saved the same seed-42 model.

Choose a round below. Switch between **Work after the pause** and
**Include earlier work**. The difference in wall time within the pair
stays the same because you add the same first session to both sides.
Try **Peak RAM** next. Two processes running one after the other use
the larger of their two peaks.

<div class="tr-response tr-paired" data-search-recovery role="group" aria-label="Compare restarting and resuming a restaurant search" hidden>
<template><!--
{{#include ../design/search-recovery-view.json}}
--></template>
</div>

**Work after the pause** counts only the next command. Restart trains
all twelve models again. Resume checks six saved results and trains the
remaining six. Each column below is a median of six commands. Paired Δ
is the median of **resume − restart** calculated within each round.

{{#include ../design/search-recovery-costs.md}}

**Plan from scratch** compares one uninterrupted run with the combined
cost of the two sessions. Both do twelve fits. Splitting the job took
**223 ms longer** at the median of the paired differences. It was slower
in four of the six rounds, even though the two-session median looks
lower in the chart. Compare rounds 4 and 5: the slowest uninterrupted
run and the slowest two-session run happened in different rounds.

<div class="tr-figures">
<img src="assets/benchmark-search-recovery-time.svg" alt="Median wall time after six fits: 8,146 ms to restart, 5,219 to resume. From scratch: 8,146 ms in one session, 7,671 in two.">
<img src="assets/benchmark-search-recovery-ram.svg" alt="Peak RAM was 11.539 MiB for restart and 11.641 for resume. Including setup did not change either median peak.">
</div>

The [budget comparison below](#what-did-four-trials-miss) used an earlier
build and a separate timing session. Compare times within each experiment.

Check the [measurements and file hashes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#search-recovery)
offline with `cargo xtask search-recovery --archive`. Omit `--archive`
to repeat the comparison. The test split stays closed.

## Grow a completed search

You have a winner for four settings and time to try two more. Start
with the **completed** `runs/diner-stages` from [the two sessions](#finish-a-search-in-stages).
Keep the same YAML. `--trials 6` replaces just `sample.trials`.

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/restaurants/search.yaml --trials 6 --dry-run
{{#include ../design/start.txt:extend}}
```

The preview counts **all 18 fits**. The second command verifies and
copies **12** of them into `runs/diner-six`, then trains **6**:

| Trials in full-grid order | Fits | What happens |
| --- | ---: | --- |
| 1, 3, 6, 8 | 12 | Copy the original models and results. Look for `recovery: "reused"`. |
| 4, 10 | 6 | Train on the same three seeds, starting from fresh weights. |

Trial **10** wins the larger search. Its mean validation NDCG@10 ↑ is
**0.865800**, up from **0.859942** for trial 6. Trials 3 and 4 tie, so
3 ranks first among those two. The order of the copied files never
breaks a tie. The selected model is `runs/diner-six/trial-010/seed-42/best.safetensors`.
[Check the score for this seed](#does-a-better-mean-give-you-a-better-model)
before you decide which model to serve.

**Which command do I need?**

| Situation | Command options |
| --- | --- |
| Four settings finished, try six | `--trials 6 --extend-from runs/diner-stages --run runs/diner-six` |
| Time for just one new fit | Add `--max-fits 1`. Expect 13 of 18 complete, then trial 4, seed 7. |
| Finish that paused search | `--trials 6 --run runs/diner-six --resume` |
| Try another split, grid axis or seed list | Start a new search in a fresh directory. |

The larger run owns its model files. Once it pauses or completes you
can move the old folder. Keep both CSVs at the same paths. Each imported
fit has a recipe, a result bound to the new plan, a lock file and the
verified inference bundle. Training logs and optimizer checkpoints stay
in the original folder. If validation fails during import, correct the
source and retry the extension with a new destination. After `search.json`
has been written in the new directory, use `--resume` there.

### Grow a sample in Rust

```rust
use std::path::Path;
use tabrivet::{Config, Grid, TuningOptions, TuningOutcome};

let base = Config::load(Path::new("examples/restaurants/ranking.yaml"))?;
let grid = Grid::load(Path::new("examples/restaurants/search.yaml"))?;
let six = grid.with_trials(6)?;
let old = Path::new("runs/diner-stages");
let new = Path::new("runs/diner-six-sdk");
let options = TuningOptions { max_fits: Some(1), ..Default::default() };
if let TuningOutcome::Paused(p) = six.extend_from(&base, old, new, options)? {
    println!("{} of {} fits complete", p.completed_fits, p.fits);
    let rest = TuningOptions { resume: true, ..Default::default() };
    six.run_with(&base, new, rest)?;
}
```

`Grid::extend_from` requires a completed sampled grid, identical input
bytes, the same backend, the same seed order and identical axis lists,
including values the smaller sample missed. To grow all the way to the
full grid, keep the sample seed and set the trial count to `total_trials`
if the plan fits the 256-fit limit.

### Is it faster to extend the search?

**Already finished four trials?** Extending the search took **1.72 s**
at the median, including checks and copies. A fresh six-trial search
took **4.19 s**. Extension was faster in all six pairs. Peak RAM was
close: **11.875 MiB** for extension and **11.844 MiB** for a fresh run.
Both paths produced the same six-trial ranking and the same model for
each setting and seed.

**Know the budget before starting?** Run all six together. Both paths
train 18 models over 138 epochs. The two commands together took **4.43 s**
at the median and lost to one command in five of six pairs.

Try **Output size**. Switch from **Next command** to **Plan from scratch**.
The extension folder is smaller because it skips the earlier training
logs and optimizer checkpoints. Keep both folders and you also keep two
copies of the original twelve models.

<div class="tr-response tr-paired" data-search-extension role="group" aria-label="Compare a fresh six-trial search with extending four trials to six" hidden>
<template><!--
{{#include ../design/search-extension-view.json}}
--></template>
</div>

<div class="tr-figures">
<img src="assets/benchmark-search-extension-time.svg" alt="Median wall time: 4,189 ms for a fresh search, 1,716 ms to extend, 4,427 ms for both stages together.">
<img src="assets/benchmark-search-extension-ram.svg" alt="Median peak RSS: 11.844 MiB fresh, 11.875 MiB to extend, 11.938 MiB across both stages.">
</div>

<details>
<summary>Exact bytes, summed fit times and paired changes</summary>

**Next** compares a fresh search with the extension command alone.
**All** adds the initial four trials to the extension side. Sum times
and file sizes, take the higher RAM peak, then find the median across
six rounds. Paired Δ is the median of **extend − fresh** within rounds.
File sizes are logical bytes. With six measurements, the middle two
sizes can average to half a byte.

{{#include ../design/search-extension-costs.md}}

One Apple M5 Pro CPU thread. Each round used three new processes.
We excluded the warm-up round, then alternated which command followed
the initial search. Only the 50 epochs on settings 4 and 10 counted
toward new training time in the extension.

</details>

### Does a better mean give you a better model?

Here the answer depends on the seed. Trial 10 improved most at seed
123, enough to raise the mean. But the first seed, **42**, is the one
saved as `selected_model`. Its validation score **fell**.

| Validation NDCG@10 ↑ | Seed 42 | Seed 7 | Seed 123 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Four trials · winner 6 | **0.871349** | 0.857042 | 0.851435 | 0.859942 |
| Six trials · winner 10 | 0.855710 | **0.859565** | **0.882126** | **0.865800** |

<div class="tr-figures">
<img src="assets/benchmark-search-extension-quality.svg" alt="Mean validation NDCG at ten rose from 0.85994 to 0.86580. For the model served at seed 42 it fell from 0.87135 to 0.85571.">
<img src="assets/benchmark-search-extension-output.svg" alt="The extension folder was 289 KiB, smaller than 605 KiB for a fresh search. Both stages together used 673 KiB of logical file bytes.">
</div>

Set your selection and deployment rules in advance. These scores come
from the same **23 validation diners** with positive ratings. They do
not measure performance on new diners. The test split stayed closed.

[Use all three trial 10 models](ensemble.md#rank-the-mean-score) to score
each venue before ranking. The combined lists score **0.868701** on
the same validation diners. That improves on trial 10’s first seed,
but falls short of trial 6’s first seed.

Run `cargo xtask search-extension --archive` to check
[the measured pairs and model identities](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#search-extension)
offline. Omit `--archive` to repeat the comparison.

## What did four trials miss?

The smaller search saved **4.69 seconds** per pair at the median. All
three samples missed trial 12, the best setting on validation. Yet one
picked **exactly the same model** to serve. How can both be true?

We trained on [610 ratings from 72 diners](atlas-ranking.md#restaurants)
and ranked 238 ratings from 28 other diners. Five gave no positive
ratings, so **23 diners** contributed to validation NDCG@10 ↑.
Higher is better. Each result below is the winning trial’s mean across
model seeds 42, 7 and 123. The gap is the full mean minus that mean,
before rounding. Epoch counts sum the selected and completed epochs
over **all** fits in that search.

{{#include ../design/search-budget-scores.md}}

<div class="tr-figures">
<img src="assets/benchmark-search-budget-quality.svg" alt="Mean validation NDCG at ten: 0.87875 for all twelve trials. The three samples reached 0.85994, 0.85567 and 0.87291.">
<img src="assets/benchmark-search-budget-epochs.svg" alt="Completed epochs: 289 for the full search. The three samples used 88, 83 and 97. Fewer means less training.">
</div>

### Try another budget

Choose **search seed 123** and keep **four trials**. Switch from the
mean to **Seed 42**. Then increase the budget to **11**. The boxes
show which trials enter the comparison. The three-seed mean picks the
winner, whichever metric you display.

<div class="tr-response tr-paired" data-search-budget role="group" aria-label="Replay trial budgets on the measured restaurant leaderboard" hidden>
<template><!--
{{#include ../design/search-budget-view.json}}
--></template>
</div>

**Why does the seed-42 model match?** Trials 11 and 12 both use width
16 and learning rate 0.01. Raising patience from 2 to 5 lets **seed 7**
improve from 0.863306 at epoch 5 to 0.880817 at epoch 12. Seeds 42 and
123 both keep epoch 9 in either trial. The search compares the means
but serves seed 42. Its model contents match across the two trials.

<details>
<summary>See all twelve validation scores by model seed</summary>

{{#include ../design/search-budget-trials.md}}

Each row gives NDCG@10 ↑ for the model selected at each seed. Epochs
count all training passes, including the wait for improvement. Trials
3 and 4 tie, as do 7 and 8. The lower trial number wins each tie.

</details>

There are **495** ways to choose four of twelve settings. Exactly **165**
include trial 12. Another **120** include trial 11 without trial 12.
So **285 of 495** choices give the same seed-42 model here. These counts
and the other budgets in the viewer replay the full leaderboard. In this
study we timed the three four-trial samples and the full grid. The samples
overlap and share one validation split. The test set stayed closed.

### Time and peak RAM per search

<div class="tr-figures">
<img src="assets/benchmark-search-budget-time.svg" alt="Median wall time fell from 6,757.81 to 2,090.07 milliseconds. All six samples were faster than their full-grid partners.">
<img src="assets/benchmark-search-budget-ram.svg" alt="Median exit peak RAM fell from 11.938 to 11.609 MiB. Five samples had a lower peak than their full-grid partners.">
</div>

{{#include ../design/search-budget-costs.md}}

One Apple M5 Pro CPU thread. After a warm-up pair, we alternated the
order for six pairs. Each search seed appeared twice. The two columns
give medians; paired Δ is the median of **sample − full** within each
pair. Wall time includes input scans, checkpoints, selection and output
through process exit. The fit timers exclude the scans. Fits run one at
a time, so doing fewer of them barely changed peak RAM.

Run `cargo xtask search-budget --archive` to check these results
offline, or omit `--archive` to [repeat the study](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#budgeted-search).

## Compare stopping rules

How long should you wait for better restaurant suggestions? Run each
seed with the usual rule and with an [absolute margin](training.md#how-much-improvement-counts)
of 0.01 on `1 − NDCG@10`. Both use the recipe’s five epochs of patience.

```yaml
{{#include ../examples/restaurants/stopping.yaml}}
```

```sh
{{#include ../design/start.txt:stopping}}
```

In `runs/diner-stopping/report.json`, compare `best_epoch`, `completed_epochs`,
`metrics.ndcg_at_10` ↑ and `elapsed_seconds` ↓ in each trial’s `runs`.
An omitted `min_delta` means zero. The second command
[replays the saved seed 123 log](stopping.md#replay-a-saved-run) without fitting.
Check its two `patience: 5` results against the last row.

| Seed | Selected / completed · 0 | Selected / completed · 0.01 | Validation NDCG@10 ↑ · 0 | Validation NDCG@10 ↑ · 0.01 |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 1 / 6 | 1 / 6 | 0.855710 | 0.855710 |
| 7 | 2 / 7 | 2 / 7 | 0.859565 | 0.859565 |
| 123 | 11 / 16 | 1 / 6 | 0.882126 | 0.857346 |

On the native CPU run, **all ten saved epochs came from seed 123**.
Epoch 4 improved NDCG from 0.857346 to 0.860003. That small gain
kept the default run going until a larger gain arrived. With the
margin, the run stopped at epoch 6. You can see the two decisions
in `trial-001/seed-123/metrics.jsonl` and `trial-002/seed-123/metrics.jsonl`.

On the same sequence of scores, **zero can always match or beat a
positive margin on validation**. It saves every strict improvement and
can keep training longer. The leaderboard ranks by validation score
alone. To decide whether the time saving is worthwhile, check quality
on separate diners with [whole-group folds](#keep-each-person-together).
On those folds, the shorter runs [improved held-out NDCG for all three
restaurant seeds](stopping.md#did-shorter-training-help).

## How much data should I shuffle?

```sh
cargo tabrivet tune examples/msnbc/next.yaml --grid examples/msnbc/shuffle.yaml --run runs/click-order
```

```yaml
{{#include ../examples/msnbc/shuffle.yaml}}
```

Keep the update size at 512 visitors. With 16 batches, one block
mixes up to 8,192 visitors. With 337 batches, every one of the 172,530
training visitors can appear in the first update. Either way, a full
epoch takes 337 updates. Only their order and composition change.

Compare **mean validation log loss ↓** across the three seeds. A bigger
block needs more memory and delays the first update. For a ranker the
same setting counts whole queries; it never splits one across updates.
[Watch the batches change and compare all nine scores](packing.md#watch-one-block).

## Compare regression losses

Should a miss of 20 mpg have twice as much influence on the update as
a miss of 10 mpg? Squared error gives it twice the slope. With [Huber
loss](config.md#limit-the-influence-of-large-errors), the slope stops
growing once the error reaches a threshold.

```sh
cargo tabrivet tune examples/mpg/regression.yaml --grid examples/mpg/losses.yaml --run runs/mpg-losses
```

```yaml
{{#include ../examples/mpg/losses.yaml}}
```

This runs **12 fits**. In the YAML grid `null` selects mean squared error,
even if the base recipe sets a threshold. TOML arrays can compare numeric
thresholds. Omit the entire axis to inherit the recipe. Rank trials by
**mean validation RMSE ↓** in mpg. Training losses use different scales,
so comparing those numbers would be misleading.

On the original 280 training cars, MSE won with **4.6961 mpg** mean
validation RMSE. With 14 artificially inflated labels, δ 0.5 won with
**4.0921 mpg**. [Why did the cars improve?](robust.md#why-did-the-cars-improve)

## Compare target scales

Hold the Huber setting and seeds fixed. Change how the training labels
define one unit of error:

```sh
cargo tabrivet tune examples/abalone/regression.yaml --grid examples/abalone/scaling.yaml --run runs/abalone-scales
```

```yaml
{{#include ../examples/abalone/scaling.yaml}}
```

These **six fits** compare the [two target scales](config.md#choose-a-target-scale).
The same δ can mean a different number of rings. On the original Abalone
split the mean validation RMSE ↓ was **2.0193 rings** for `standard` and
**2.0190** for `robust`. That gap is smaller than the variation between
seeds. Check `leaderboard[].target_scaling` and the individual `runs`
in `report.json`. The winner’s `selected.yaml` omits `target_scaling`
when the default wins.
Try the [same comparison with altered labels](scaling.md#keep-the-loss-fixed).

### Keep the cutoff at one ring

Use `huber_cutoff` to specify the absolute error where the slope stops
growing. This holds the transition fixed when comparing target scales:

```yaml
{{#include ../examples/abalone/ring.yaml}}
```

```sh
cargo tabrivet tune examples/abalone/regression.yaml --grid examples/abalone/ring.yaml --run runs/one-ring
```

Check `leaderboard[].huber`: both trials use `cutoff: 1.0` but different
`delta` values. `selected.yaml` retains the requested cutoff. If you
train from scratch on a new table, the fitted delta can change.

On the original shells, the standard and robust deltas were **0.3069**
and **0.4497**. The six fits used **10.66 MiB** peak RAM on an Apple M5
Pro. Mean validation RMSE ↓ was nearly tied: **2.0180** and **2.0185**
rings. [Try the same cutoff with altered labels](scaling.md#hold-the-cutoff-at-one-ring).

To compare several cutoffs on your recipe’s scale, use this grid instead:

```yaml
{{#include ../examples/abalone/cutoffs.yaml}}
```

Use **one** loss axis. Either `huber_cutoff` or `huber_delta` in a grid
replaces the base recipe’s loss. A YAML `null` entry selects squared
error and omits `huber` from that trial. With neither axis the search
keeps the recipe’s loss.

## Compare scalar inputs and ramps

Should a change of 100 pounds mean the same thing for a light car and
a heavy one? Compare a standardized input with [linear ramps](piecewise.md)
using `examples/mpg/encodings.yaml`:

```yaml
{{#include ../examples/mpg/encodings.yaml}}
```

```sh
cargo tabrivet tune examples/mpg/regression.yaml --grid examples/mpg/encodings.yaml --dry-run
cargo tabrivet tune examples/mpg/regression.yaml --grid examples/mpg/encodings.yaml --run runs/mpg-encodings
```

The two settings cost six fits. Each map **replaces** the base recipe’s
entire `schema.piecewise_bins` map. Omit the axis to inherit it. Each
fit learns knots from the training rows only. Tied values can reduce
the number of intervals. If you also vary `drop_features`, every named
ramp column must remain in every feature set, even for a sampled search.

Compare `mean_score` and the input `buffers` in `report.json`. The
lowest mean validation RMSE wins. A tie keeps the scalar setting here
because it comes first. `selected.yaml` records the winning recipe and
`selected_model` points to its seed-42 model.

On the bundled 280 training and 58 validation rows, the mean favored
ramps. **Only seed 123 improved.** Its gain outweighed the losses on
the other seeds. The table shows validation RMSE in miles per gallon
(lower is better) and the input batch buffer for 32 rows.

| Weight encoding | Seed 42 | Seed 7 | Seed 123 | Mean | Batch bytes |
|---|---:|---:|---:|---:|---:|
| Scalar | 4.1713 | 4.5206 | 5.3963 | 4.6961 | 2,304 |
| Eight ramps | 4.5204 | 4.8996 | 4.5597 | 4.6599 | 3,200 |

Check serving cost as well. In the
[six Bench Atlas comparisons](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/encoding-choice-scores.md),
validation chose ramps every time, but the first seed’s batch p95 rose
on every split.

## Compare feature sets

Does a model still work if horsepower is unavailable? Save this grid
as `inputs.yaml` and fit three variants on the **same** Auto MPG files:

```yaml
drop_features:
  - []                    # all base inputs
  - [horsepower]          # omit one measurement
  - [horsepower, origin]  # also omit a category
seeds: [42, 7, 123]
```

```sh
cargo tabrivet tune examples/mpg/regression.yaml --grid inputs.yaml --run runs/mpg-inputs
```

Read `drop_features` alongside `mean_score` in `report.json`. Here the score
is validation **RMSE ↓**, in miles per gallon. A small increase may be worth
it if you no longer need an expensive measurement. This experiment refits
each model. [Permutation importance](embeddings.md#shuffle-related-inputs-together)
instead tests how much an existing model relies on one or more columns.

Only names in `features` or `categorical` are eligible. Each group must
be distinct, even after reordering. Keep at least one input. Removing the
last category also removes `min_frequency`. The saved `selected.yaml`
and model preserve the selected columns in base order. As with other grid
axes, each group multiplies the number of fits.

## Use Rust

```rust
use tabrivet::{Backend, Config, Grid, Predictor, tune};

fn main() -> anyhow::Result<()> {
    let config = Config::load("examples/cars/classifier.yaml".as_ref())?;
    let grid = Grid::load("examples/cars/grid.yaml".as_ref())?;
    let result = tune(&config, &grid, "runs/grades-rust")?;
    let model = Predictor::load(&result.selected_model, Backend::Cpu)?;
    println!("{:?}", model.evaluate(&config.data.validation, 128)?);
    Ok(())
}
```
