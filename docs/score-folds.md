# Which row did the model predict?

The first forecast is **57.55 Wh**. The first reading in `train.csv`
is **40 Wh**. Is the error 17.55 Wh? Check the date: the reading is
from January and the forecast is for March.

<img class="tr-cover" src="assets/score-folds.webp" width="1200" height="400" alt="A wren checks where the holes on a short paper strip line up with those on a longer strip.">

## Match a prediction to a reading

The upper strip represents the original CSV. The lower one shows which
records have predictions. Both use the same scale. The marker connects
one prediction to the record it belongs to.

<div class="tr-response" data-score-folds role="group" aria-label="Match an exported prediction to its source record and compare it with the score for the full run" hidden>
<template><!--
{{#include ../design/score-folds.json}}
--></template>
</div>

The first **7,629** readings are history. For the five evaluation
weeks, add 7,629 to the export record number. Both counts start at
one and exclude the header. A quoted field can span several lines.

| Export record | `source_row` | `fold` | Reading | Forecast · Expanding, seed 42 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 7,630 | 0 | 50 Wh | 57.55 Wh |
| 1,009 | 8,638 | 1 | 50 Wh | 49.00 Wh |
| 2,017 | 9,646 | 2 | 640 Wh | 203.31 Wh |
| 5,040 | 12,669 | 4 | 90 Wh | 80.88 Wh |

The first absolute error is **7.55 Wh**. Try record **2,017**. Switch
from **Expanding** to **Rolling**. The forecast falls to **133.18 Wh**,
but both models face the same 640 Wh spike. `fold` starts at zero:
fold 2 is the third week.

Now choose **Restaurants**, record **1**. The strips line up from the
start, even though the first score comes from **fold 4**. Each diner
belongs to one fold. The export follows the original order of ratings.
The menu shows the first record from each fold in file order, then
the last record. The pooled score uses **all** predictions.

## Try it without training

From the repository root, choose a new directory for `--prepare`.
It rebuilds 15 pairs of `report.json` and `out-of-fold.csv` from the
published results. You only need to do this once.

```sh
cargo xtask score-folds --prepare runs/saved
cargo tabrivet score-folds runs/saved/Expanding-42 examples/energy/train.csv --target appliances_wh
```

Check `first_source_row` (7,630), `last_source_row` (12,669), `rows`
(5,040) and `rmse` (**90.0331 Wh**). That’s one error calculation
across all five weeks. [Averaging five weekly RMSEs](time-folds.md#fit-and-score-all-five-weeks)
gives a different answer.

```sh
cargo tabrivet score-folds runs/saved/restaurants-42 examples/restaurants/train.csv --target rating --top-k 3,10
cargo tabrivet score-folds runs/saved/motion-42 examples/motion/train.csv --target activity
```

- **Restaurants:** look in `at_k`. At three places, 67 diners see
  a match. At ten, all 72 do. [Recall ↑](cross-validation.md#rescore-a-shorter-list)
  still falls short of 100% because some positive ratings rank lower.
- **Motion:** the highest probability gives the predicted class.
  Log loss uses the probability assigned to the actual class.
  Find the last one, record 5,962. The phone owner was going upstairs.
  Seed 42 predicts walking. Switch to seed 7 and check the new class.

## Use the Rust SDK

Run the [complete example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/score_folds.rs)
on the same directory. It needs neither a model file nor the `train` feature.

```sh
cargo run --locked --no-default-features --example score_folds -- runs/saved
```

`FoldExport::open` reads the report. Before comparing two histories,
check that they start scoring at the same record of the same source.
Each scoring call verifies the files as it reads them.

```rust
use tabrivet::FoldExport;
use anyhow::ensure;
let root = std::path::Path::new("runs/saved");
{{#include ../examples/score_folds.rs:forecasts}}
```

`None` gives each reading one vote. For other tasks:

```rust
{{#include ../examples/score_folds.rs:motion}}

{{#include ../examples/score_folds.rs:restaurants}}
```

## Use your own run

Add `--out-of-fold` to [cross-validate](tuning.md#save-held-out-predictions-in-source-order)
or [backtest](time-folds.md#fit-and-score-all-five-weeks). Keep the
original `data.train` CSV intact. You can move the two output files
together. Give `score-folds` their directory, the original CSV and the
target name from the recipe.

| What you want to change | CLI | Rust |
| --- | --- | --- |
| Which rows count more | `--weight-column NAME` | `score_predictions(input, target, Some(name))` |
| How many items to show | `--top-k 3,10` | `score_ranking(input, target, &[3, 10])` |

Use a [weight column](weighted-evaluation.md) already in the source.
Ranking gives each eligible query one vote. For external predictions,
use [score-predictions](weighted-evaluation.md#score-another-librarys-predictions)
or [score-ranking](rank-map.md).

<details>
<summary>Why did the scorer reject my files?</summary>

- Use a complete run with a regular `report.json` of at most 16 MiB.
  The report supplies the task, file identities and fold assignments.
  Use a report you trust. It cannot confirm your choice of target.
- Restore the exact original CSV, including earlier history, header
  and line endings. Even a change to an unscored row changes its SHA-256.
- Keep `out-of-fold.csv` in source order with its original columns.
  The scorer checks its size, SHA-256, record numbers, fold IDs, test
  windows and the ordered contents of each held-out fold.

</details>

## Compare repeated grouped forecasts

Suppose eight items have **16 readings**. You fit a reference recipe and
three alternatives on the same four group folds, with three different
splits. Each recipe produces 48 forecasts. How many items improved?

Use `tabrivet::data::repeated` with complete grouped regression exports.
Declare all recipes and repeat IDs up front. Each directory must contain
`report.json` and `out-of-fold.csv`. Here the two recipes used split seeds
42 and 83. Repeat IDs 0 and 1 are yours to assign, independent of the
training seed.

```rust,ignore
use tabrivet::data::repeated::{Export, Plan};
let plan = Plan {
    group: "item", target: "y", reference: "base",
    candidates: &["wide"], repeats: &[0, 1],
};
let files = [
    ("base", 0, "base-42"), ("wide", 0, "wide-42"),
    ("base", 1, "base-83"), ("wide", 1, "wide-83"),
].map(|(model, repeat, dir)| Export {
    model, repeat, run: dir.as_ref(), target: "y",
});
let result = plan.compare("train.csv", &files)?;
for (id, item) in &result.items {
    println!("{id}: {} readings, gain {}", item.readings, item.gains["wide"]);
}
```

**Positive gain means lower absolute error.** First average each reading’s
absolute errors over repeats. Subtract each candidate’s average from the
reference’s. Average the resulting gains within each item. Adding copies
of the same repeats leaves the eight item gains unchanged.

For example, let items a through h have 1, 3, 2, 4, 1, 1, 2 and 2 readings.
Suppose a candidate loses one unit on c, d and e and gains one elsewhere.

| Question | Field | Gain |
| --- | --- | ---: |
| What changed for a typical item? | `mean_per_item` | (5 − 3) / 8 = **0.25** |
| What changed for a typical reading? | `mean_per_reading` | (9 − 7) / 16 = **0.125** |

Check `source.rows`, `forecasts_per_model`, `items.len()` and `repeats`
before using the paired gains. The reader verifies the source and forecast
hashes, one prediction per source record, every held-out partition and
each group’s assignment against the named reference for that repeat.
The forecast records can arrive in any order **covered by their report’s
checksum**. Reordering a CSV after publication invalidates that checksum.
Chronological test windows and partial exports are excluded.

Supply `Export.target` from each frozen recipe. Older reports omit the
target name; the reader checks your declarations against the plan and
any recorded target. Use trusted reports. Matching forecasts cannot show
which labels were available during fitting. Check the
[training exclusions](tuning.md) separately.

## Time, RAM and file sizes

Rescoring **5,040 Expanding forecasts** took a median **5.33 ms** through
process exit with **4.34 MiB** peak resident memory. The CLI timer covers
opening the report, checking both CSVs and computing the scores. It ends
before printing JSON. Each median uses three fresh processes on an Apple
M5 Pro. Lower time and peak RAM are better.

<div class="tr-figures">
<img src="assets/benchmark-score-folds-time.svg" alt="Median wall time ranged from 2.17 ms for Restaurants to 9.40 ms for Motion. Both Energy histories took about 5.3 ms.">
<img src="assets/benchmark-score-folds-ram.svg" alt="Median peak RAM ranged from 4.34 to 4.39 MiB through exit and 4.25 to 4.30 MiB before reporting.">
</div>

{{#include ../design/score-folds-costs.md}}

**First launch matters.** The first Cars command took **381.34 ms**
through exit, of which **0.81 ms** was inside the CLI timer. It counts
toward the median. Three runs don’t tell us how often a long start occurs.

<details>
<summary>How many bytes did the scorer read and write?</summary>

Each command reads the report and scans each CSV once. The last three
columns count only temporary **label** bytes per command. The old Energy
example wrote the 5,040 labels to a new file and read them back.
Grouped exports already covered the whole source.

{{#include ../design/score-folds-bytes.md}}

These are file sizes, not physical disk traffic. RAM above is measured
separately. One MiB is 1,048,576 bytes.

</details>

<details>
<summary>All 15 runs · report and export sizes, scores by training seed</summary>

{{#include ../design/score-folds-seeds.md}}

Higher MAP, recall and accuracy are better. Lower log loss, RMSE and
MAE are better. The report sizes use portable, run-relative file paths.

</details>

`cargo xtask score-folds --archive` checks the
[measurements and all 53,412 predictions](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#rescore-saved-folds)
offline. Add `--json` to inspect individual scores, hashes and timings.
