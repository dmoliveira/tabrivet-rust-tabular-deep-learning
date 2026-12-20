# Dataset benchmark atlas

Choose a question, then compare a network with a simple rule on the
same rows. The atlas covers **20 bundled datasets**, plus the hourly
table from Bike Sharing. Several tables support more than one question.
That gives **21 tables and 27 fits**.

For external datasets, [explore Bench Atlas](bench-atlas.md). Compare
TabRivet with XGBoost and scikit-learn, including the official IMDb and
Newsgroups tests, a grouped Concrete split and calendar-only Bike forecasts.

For short text, open the separate [News Aggregator benchmark](news.md).
It compares three models across three seeds and follows headlines in
time order. The command can replay the results without downloading titles.

<img class="tr-cover" src="assets/atlas.webp" width="1200" height="400" alt="A folded map connects an iris, a bicycle and a village along a single route.">

## Explore one fit

Try **Online Retail**. On test, 428,928 rows describe only 3,351
shopping lists. Of these, **1,521** contain a purchase we can rank.
Switch to [Microsoft Web](atlas-ranking.md#microsoft-web). Why do all
3,453 test lists count there?

<div class="tr-response" data-atlas hidden>
<template><!--
{{#include ../design/atlas.json}}
--></template>
</div>

```sh
cargo xtask atlas --archive --only retail
```

This verifies the saved run offline. Change `retail` to `msweb`, `spam`, `bank` or `airfoil`.
Omit `--archive` for a fresh fit and validation scores. Add `--include-test`
only after choosing the settings.

## Find a dataset

The numbers are **model input rows**, excluding headers. For ranking,
one row is one candidate. Retail and Microsoft Web expand compact event
logs into these rows before training. Open a section for the number of
queries and the positive gain requirement. Extra calibration, decision or
reference rows appear in the relevant sections.

{{#include ../design/atlas-index.md}}

## How to read a result

1. **Start with the split.** Training defines numerical scales, missing
   value handling and category vocabularies. Each numeric input has a
   value and a missing flag. Categories reserve positions for missing and
   rare levels. An unseen category activates no position in its group.
2. **Compare across the row.** The first two scores use the metric at
   the left: **↓ lower is better**, **↑ higher is better**. The first
   score is a [reference with no input features](analysis.md#set-a-baseline-before-fitting).
   The remaining columns describe the network. Compare **◎** with the
   requested percentile. A score in Wh and a score in mpg have no shared
   scale.
3. **Read validation before test.** Validation picked the checkpoint.
   Test used the saved weights. Each recipe ran once, with its declared
   seed. See [paired comparisons](evaluation.md) for variation across
   seeds and stronger baselines such as XGBoost.

## How long did training take?

<div class="tr-figures">
<img src="assets/benchmark-atlas-time.svg" alt="Training wall time in seconds, lower is better. Restaurants took 0.151 s and Airfoil took 2.398 s. All values are in the linked dataset sections.">
<img src="assets/benchmark-atlas-ram.svg" alt="Training peak RAM, lower is better. Airfoil used 10.06 MiB and Digits used 15.33 MiB. All values are in the linked dataset sections.">
</div>

One release process per training run, reference scan and evaluation.
**Wall time** includes startup and file I/O. Training includes validation
and saving checkpoints. The reference scans training and comparison
rows; evaluation loads a model and reads the comparison file. Compilation
and candidate generation are separate. **Peak RAM** is the process’s
maximum resident size, in MiB (1,048,576 bytes). Do not add the peaks.

These are single observations on an Apple M5 Pro, macOS 26.4.1, Rust
1.100.1, with other work running. For controlled speed comparisons see
[inference benchmarks](latency.md) and [training memory](packing.md).

## Reproduce the atlas

```sh
cargo xtask atlas
cargo xtask bike
cargo xtask atlas --hourly --include-test
```

The first command is offline and uses validation only. The second
prepares the optional hourly table. The third reproduces the full scope
in a new `runs/atlas.*/` directory. Open `native-atlas.json` for the
combined results or an individual `atlas.json` beside the model.

[Measurements and input hashes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-atlas.json) ·
[Sources, licenses and split rules](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md) ·
[Prepare candidate rows](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#dataset-atlas)
