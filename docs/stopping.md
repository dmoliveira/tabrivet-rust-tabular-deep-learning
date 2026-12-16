# When should training stop?

Suppose a restaurant ranker improves by less than one percentage point.
Do you give it another five passes through the data? In this experiment,
waiting longer helped rank **cars** but hurt recommendations for **new
diners**. On phone activities, both rules chose exactly the same models.

<img class="tr-cover" src="assets/stopping.webp" width="1200" height="400" alt="A hiker rests beside a cairn. The trail crosses a small rise before climbing to a higher summit with a yellow flag.">

## Watch two runs diverge

Start with **Cars, seed 42, fold 0**. The two runs see the same examples
in the same order. We save a model after the first pass, or *epoch*.
Then we allow **four epochs** without a new save. The only difference
is what counts as an improvement:

- **Margin 0** saves every new high in validation NDCG@10 ↑.
- **Margin 0.01** requires a gain of **more than** 0.01 since the last
  save. Several small gains can add up.

Change **Epoch** from 6 to 5. Which run resets its wait? Move ahead to
8. Only one run actually trained that far. The lower pair of bars shows
the final models on different, held-out groups.

<div class="tr-response tr-paired" data-stopping role="group" aria-label="Inspect validation decisions, epochs since a save and final held-out scores" hidden>
<template><!--
{{#include ../design/stopping-view.json}}
--></template>
</div>

| Epoch | Validation NDCG@10 ↑ | Margin 0 | Margin 0.01 |
| ---: | ---: | --- | --- |
| 2 | 0.961504 | Save | Save |
| 5 | 0.965427 | Save | Wait 3 of 4 |
| 6 | 0.964740 | Wait 1 of 4 | Stop and keep epoch 2 |
| 8 | 0.976301 | Save | Already stopped |
| 16 | 0.992524 | Save at the epoch limit | Already stopped |

Here the small gain at epoch 5 bought enough time for a bigger gain.
Yet the **seven held-out queries** scored 0.987176 at epoch 16 and
0.993796 at epoch 2. The earlier checkpoint did better on this fold.
Across **all 32 queries**, the result went the other way.

Try **Restaurants, seed 42, fold 0**. The gain from epoch 1 to 2 is
only 0.009524. At epoch 6, the gain since epoch 1 reaches 0.010250.
The margin run saves just as its five-epoch wait would have expired.

## How much work did it save?

For each setting, fit the same [five whole-group folds](cross-validation.md)
with seeds 42, 7 and 123. Keep the selection file separate, and score
each training row once per seed using a model that never saw its group.
Only the selection scores decide when to stop.

| Data | Groups held out in turn | Separate selection groups | Epoch limit / patience | Total epochs ↓ · 0 → 0.01 |
| --- | --- | --- | ---: | ---: |
| Cars | 32 queries | 8 queries | 16 / 4 | 222 → 138 |
| Restaurants | 72 diners | 28 diners | 25 / 5 | 169 → 116 |
| Motion | 17 people | 4 people | 80 / 10 | 179 → 179 |

The margin saved **84 passes on Cars** and **53 on Restaurants**.
Changing the stopping rule changed 25 of 45 selected epochs. All
20 unchanged choices gave identical model contents and predictions.

<div class="tr-figures">
<img src="assets/benchmark-stopping-epochs.svg" alt="Total training passes over 15 fits per setting. Cars fell from 222 to 138, Restaurants from 169 to 116, and Motion stayed at 179.">
<img src="assets/benchmark-stopping-quality.svg" alt="Held-out NDCG at ten, higher is better. Cars fell by 0.004449 and Restaurants rose by 0.007860.">
</div>

## Did shorter training help?

**NDCG@10 ↑** rewards putting highly rated choices near the top.
**MRR@10 ↑** rewards an early first match. For both, each eligible
query counts once. For Motion, pool all 5,962 windows before calculating
log loss ↓, accuracy ↑ and macro F1 ↑. Then take the mean of the
three seed scores. Δ is the result at 0.01 minus the result at zero.

{{#include ../design/stopping-scores.md}}

All three seeds agree on the direction for each dataset. Still, a
single fold can disagree: the margin improved NDCG in **5 of 15**
Cars fits and **9 of 15** Restaurants fits. These fits share data.
Treat the results as comparisons on these splits. The official test
sets stayed closed.

<details>
<summary>Compare scores, passes and changed checkpoints by seed</summary>

{{#include ../design/stopping-seeds.md}}

</details>

## Time and peak RAM

Each timed command fits five models and saves [one prediction CSV](cross-validation.md#rescore-a-shorter-list).
The margin finished sooner in **all 12 paired ranking commands**.
The median saving within a pair was **614 ms on Cars** and **349 ms
on Restaurants**. The change in peak RAM was small and mixed.

<div class="tr-figures">
<img src="assets/benchmark-stopping-time.svg" alt="Median wall time with a margin: Cars 953.50 ms, Restaurants 719.53 ms, Motion 1850.41 ms. Lower is faster.">
<img src="assets/benchmark-stopping-ram.svg" alt="Median exit peak RAM with a margin: Cars 11.367 MiB, Restaurants 11.117 MiB, Motion 12.750 MiB. Lower is better.">
</div>

<details>
<summary>See all timing and memory comparisons</summary>

{{#include ../design/stopping-costs.md}}

Apple M5 Pro, one CPU thread. Exclude one warm-up pair per dataset.
Alternate order across six measured pairs. Each setting shows its
median. Paired Δ takes the median of the six differences before
rounding, so it can differ from subtracting the displayed medians.
CLI time ends after saving the CSV. Wall time and peak resident memory
include process exit. Motion took the same number of steps in both
settings: its timing difference does not demonstrate work saved.

</details>

## Replay a saved run

How long would a different rule have waited? Try the saved restaurant
ranker from the [six-fit example](tuning.md#compare-stopping-rules).
You can run this straight from the checkout:

```sh
cargo tabrivet preview-stopping examples/restaurants/seed-123 --min-delta 0,0.01 --patience 5,0
```

This run used all 72 training diners and chose a checkpoint on 28
validation diners. It stopped at epoch 16 of a possible 25. Look in
`previews` for the four combinations, in the order you requested:

| Margin | Patience | Selected / completed | Validation NDCG@10 ↑ |
| ---: | ---: | --- | ---: |
| 0 | 5 | 11 / 16 | 0.882126 |
| 0 | 0 | Need epoch 17 | — |
| 0.01 | 5 | 1 / 6 | 0.857346 |
| 0.01 | 0 | Need epoch 17 | — |

**Why two missing scores?** Zero patience disables early stopping.
Those two rules need scores through epoch 25. The first missing one
is 17, so each reports `status: insufficient_history` and
`required_epoch: 17`. Try adding `--epochs 16`. Now all four rules
can decide. This sets a new cap for the preview only.

For a `decided` result, `metrics` describes the selected epoch.
`best_score` is the [loss the trainer minimizes](training.md#how-much-improvement-counts),
here **1 − NDCG@10 ↓**. `early_stopped` tells you whether patience
ran out, even if that happened on the last allowed epoch.

### Use your own history

Replace the example path with an idle training directory, a tuning
run such as `runs/diner-stopping/trial-001/seed-123`, or a fold’s
`fold-000/fit` directory. You can also copy just `config.toml` and
`metrics.jsonl` together. The preview never opens the CSVs or weights.

- Omit a flag to inherit the saved setting. `--epochs` defaults to
  the last recorded limit, including extensions on resume. Try up to
  256 combinations with distinct values on each axis.
- The reader checks the entire log, even if a rule stops early.
  Missing or repeated epochs inside the log, conflicting checkpoint
  decisions and recovery that rolls back a logged epoch are errors.
  A pause can leave a valid but short history.
- The report includes `log_sha256`, the input identities recorded at
  training time, replay time and process peak RAM. A preview tells you
  which checkpoint you would have kept. It cannot restore discarded
  weights or measure quality on new diners.

### Try it in Rust

Run `cargo run --no-default-features --example preview_stopping`.
The [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/preview_stopping.rs)
uses `StoppingGrid::preview` and handles both variants of `StoppingOutcome`.
If you already have validation losses, pass them in epoch order instead:

```rust
use tabrivet::config::Training;

let plan = Training { epochs: 4, patience: 2, min_delta: 0.5, ..Default::default() };
let pick = plan.preview_stopping([3.0, 2.75, 2.5, 2.0])?;
assert_eq!((pick.best_epoch, pick.completed_epochs), (1, 3));
```

At epoch 3, the gain equals the margin. The strict rule stops before
it sees epoch 4. This single-rule API returns an error if it runs out
of losses before it can decide.

### What does replay cost?

On the bundled log, asking for all four decisions together took **8.83 ms**
instead of **34.40 ms** for four separate commands. Most of that time
was outside the replay itself. The CLI measured 0.30 ms to read, check
and compare the log in one pass.

For a longer input, we generated 100,000 steadily improving RMSE values.
This **synthetic** log tests the reader, not a trained model. One grid
read 17,078,077 bytes once and took **80.08 ms** including startup and
exit. Both single-grid runs peaked near **8.5 MiB**.

<div class="tr-figures">
<img src="assets/benchmark-stopping-replay-time.svg" alt="Median wall time for four separate commands versus one grid, lower is better. Restaurants 34.40 to 8.83 ms. Synthetic 317.24 to 80.08 ms.">
<img src="assets/benchmark-stopping-replay-ram.svg" alt="Median peak resident RAM, lower is better. Separate commands and one grid both stayed between 8.52 and 8.58 MiB.">
</div>

<details>
<summary>See all six-pair comparisons</summary>

{{#include ../design/stopping-replay-costs.md}}

Apple M5 Pro. For separate commands, add the times and take the largest
peak, since only one process runs at a time. Δ is the median paired
change. The grid was faster in all 12 pairs. The small changes in peak
RAM were less consistent.

</details>

Verify the saved timings with `cargo xtask stopping-replay --archive`
or [repeat the measurement](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#stopping-replay).

## Try it on your data

Keep zero as a starting point. Set a margin in [the score’s own units](training.md#how-much-improvement-counts)
when you can say how much improvement is worth another wait.
For example, add `min_delta` to the existing `training` section of a
copy of `examples/restaurants/ranking.yaml`:

```yaml
training: {epochs: 25, patience: 5, min_delta: 0.01, batch_size: 64, shuffle_batches: 16, seed: 42}
```

Or [run six fits with the bundled grid](tuning.md#compare-stopping-rules).
In Rust, the same setting applies to every fold. Run this from the
repository root with a fresh output directory:

```rust
use tabrivet::{Config, FoldOptions, cross_validate};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut config = Config::load("examples/restaurants/ranking.yaml".as_ref())?;
    config.training.min_delta = 0.01;
    let report = cross_validate(&config, &FoldOptions::default(), "runs/diners-early")?;
    for fit in report.folds {
        println!("Fold {}: selected {} of {} epochs",
                 fit.fold, fit.best_epoch, fit.completed_epochs);
    }
    Ok(())
}
```

To reproduce the study, preview the stopping epochs from the original
validation histories, verify the saved run, or fit everything again:

```sh
cargo xtask min-delta --preview
cargo xtask min-delta --archive
cargo xtask min-delta
```

You can predict the stopping point because the margin only skips saves
and can end a run sooner. You still need the selected models to measure
held-out quality. See the [exact-unit proof](contributing.md#what-lean-checks),
[frozen design](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/min-delta-protocol.md)
and [timings, checks and raw results](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#early-stopping-margin).
