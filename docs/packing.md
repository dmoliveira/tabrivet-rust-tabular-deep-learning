# Which rows meet in one update?

The first **32** days in the bike file cover January and one day in
February. Can the first update include July? Yes, if we read far
enough before we shuffle.

<img class="tr-cover" src="assets/packing.webp" width="1200" height="400" alt="A bicycle carries a stack of tickets that unfold into a long strip of weather and calendar symbols.">

**Batch size** controls how many examples the network learns from at
once. **Shuffle batches** controls how far apart those examples can be
in the file. A **block** is the set of rows we mix before taking batches.

## Which days can meet?

```sh
cargo notebooks shuffle
```

[Lesson 22](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/shuffle.ipynb)
reads daily [Bike Sharing](recipes.md#predict-a-count) counts in date order.
It uses **547 training days** from January 2011 through June 2012,
**92 validation days** from July through September 2012 and leaves the
final **92 days** for testing. Four weather readings and seven calendar
or condition codes describe each day.

| Batches to mix | First block | July–September days available | Packed bytes ↓ |
| ---: | --- | ---: | ---: |
| 1 | Jan 1 – Feb 1, 2011 | 0 of 32 | 1,216 |
| 4 | Jan 1 – May 8, 2011 | 0 of 128 | 4,864 |
| 18 | Jan 1, 2011 – Jun 30, 2012 | 92 of 547 | 21,888 |

Only the last setting can include summer 2011 in the first batch.
For seed 42 that update drew **6 July–September days** out of 32.
It has the lowest **mean validation Poisson deviance ↓**: **92.11**,
versus **95.12** for four batches and **105.52** for one. Lower is
better. Four beat 18 for seeds 7 and 123, but the larger improvement
for seed 42 tipped the mean. Open `fits.csv` to check the nine fits.

## Watch one block

Now switch to [MSNBC](clicks.md). One row is one visitor’s first five
clicks and the section they visited next. The network gets **four
numbers** and **five section codes**. We train on **172,530 visitors**
and compare probabilities on **37,053 validation visitors**.

Change **16** to **337**. Each dot marks a training record in the
selected update. Its horizontal position is its row ID; the vertical
lanes separate dots that would overlap. The shaded band shows **all
eligible rows**. Switch to the last update and look for the short block.

<div class="tr-response" data-packing hidden>
<template><!--
{{#include ../design/packing.json}}
--></template>
</div>

With **16** batches, update 1 draws 512 visitors from IDs **0–8,191**.
The last update uses all **498** remaining visitors, IDs **172,032–172,529**.
With **337**, both updates draw from the whole training file without
replacement. Every visitor appears once per epoch in either case.

### Inspect your own schedule

```sh
cargo tabrivet check examples/msnbc/next.yaml --preview-batch 337 --epoch 1
```

`check` validates the inputs without fitting a model. `preview.row_ids`
lists records in training order. Count records **from zero** after the
header. Epochs and batches start at **one**. Try a different seed or
block size in Rust without reading the files again:

```rust
use tabrivet::{Config, data};
let config = Config::load("examples/msnbc/next.yaml".as_ref())?;
let scan = data::inspect(&config)?;
let mut settings = config.training.clone();
settings.shuffle_batches = 337;
let first = scan.preview_batch(&settings, 1, 1)?;
println!("First four IDs: {:?}", &first.row_ids[..4]);
```

The preview reconstructs just the requested block’s order. It assumes
the training file is unchanged. It works for ungrouped rows. A
[ranker](ranking.md) needs actual group boundaries: it shuffles whole
queries and keeps candidates together. Use [the query preview](rank-pairs.md#preview-your-own-query)
to see which rows it compares.

## Does more mixing help?

```sh
cargo tabrivet tune examples/msnbc/next.yaml --grid examples/msnbc/shuffle.yaml --run runs/click-order
```

**Log loss ↓** measures how much probability the network assigned to
the correct next section. Lower is better. All nine fits use 512 visitors
per full update, up to 16 epochs and the same validation split.

{{#include ../design/packing-scores.md}}

Each seed favors a different size: **16** for 42, **337** for 7 and
**256** for 123. The [grid](tuning.md#how-much-data-should-i-shuffle)
picks **256** by the lowest mean and exports the first declared seed,
42. The gain over 16 is only **0.000145**. That is smaller than the
variation across seeds (SD) for either setting. The whole search peaked
at **22.05 MiB**. No test results enter this choice.

## Does packing change the model?

Hold the settings, seed and order fixed. A dense shuffle stores every
one-hot channel. The packed reader stores a position for each category
and expands one batch at a time. For MSNBC the [per-row budget](scale.md#size-a-shuffle-block)
falls from **424 to 34 bytes**. Across 70 fits the two readers agreed on
every epoch score, saved model, checkpoint and validation prediction file
within each workload.

| Workload | Train rows | Validation rows | Numeric + categorical | Batch × block | Task |
| --- | ---: | ---: | ---: | --- | --- |
| Clicks · 16 | 172,530 | 37,053 | 4 + 5 | 512 × 16 | 17 sections |
| Clicks · 256 | 172,530 | 37,053 | 4 + 5 | 512 × 256 | 17 sections |
| Letters | 12,136 | 1,891 | 16 + 0 | 256 × 16 | 26 letters |
| Bikes | 547 | 92 | 4 + 7 | 32 × 18 | Daily counts |
| Cars | 1,152 | 288 | 0 + 6 | ≤48 × 8 queries | Rank 36 options |

Cars has **32 training queries** and **8 validation queries**. The
configured maximum is 48 rows per query; each actual query has 36.
Both readers used **two CPU threads for Letters** and **one** for
each other workload, following the recipes.

### Process time and peak RAM

<div class="tr-figures">
<img src="assets/benchmark-packing-ram.svg" alt="Median peak process RAM, lower is better. Mixing 256 batches of clicks fell from 65.17 to 15.32 MiB. Other datasets saved less than a quarter MiB.">
<img src="assets/benchmark-packing-wall.svg" alt="Median wall time in milliseconds, lower is better. Both click workloads got faster; Letters, Bikes and Cars got slower. Values follow.">
</div>

The biggest saving came from keeping **131,072 visitors** together.
With 256 batches, the packed process used **15.32 MiB** at its peak
versus **65.17 MiB** for dense. The small car ranker saved little RAM
and took longer in **all six pairs**.

{{#include ../design/packing-costs.md}}

**Shuffle bytes** are configured capacities. **Peak MiB** is measured
whole-process RAM (RSS). **Fit** includes training, validation and saves.
**Wall** also includes startup, input checks and shutdown.

<details>
<summary>Check the paired changes and reproduce the comparison</summary>

{{#include ../design/packing-pairs.md}}

For each round subtract dense from packed, then take the median of
the six differences. Negative means faster or smaller. Subtracting
the two medians above can give a different answer.

```sh
cargo xtask packed-training --archive
```

Native release builds `943729d` and `c3e3c21`, seed 42,
Apple M5 Pro, macOS 26.4.1, Rust 1.100.1. Each workload ran two excluded
warm-ups and six pairs in alternating order. Other work shared the
machine. See the [measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-packed-training.json)
and [reproduction steps](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#packed-training).

</details>
