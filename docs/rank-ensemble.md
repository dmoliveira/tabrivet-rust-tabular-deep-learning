# Should three models rank the list?

One diner gave a single restaurant the highest grade. The first model
put it **last**. Averaging three models’ scores put it **first**. A
second diner got a worse recommendation under the same rule.

<img class="tr-cover" src="assets/rank-ensemble.webp" width="1200" height="400" alt="Three songbirds sit on separate wires that join on the way to a bistro.">

**On all three datasets, averaging improved validation NDCG@10 ↑ but
lowered test NDCG@10.** The differences on purchases and web visits
were small. Before paying for three models, check the gain on new
queries and compare the serving cost with one fit.

## Follow a restaurant

Choose **U1023** and find venue **132733**. Change **Sort by** from
**Seed 42** to **Mean score**. Each model scores every candidate.
We average the scores for each venue, then sort once. The observed
grades, from 0 to 2, are used only for evaluation.

<div class="tr-response tr-paired" data-rank-ensemble role="group" aria-label="Rank a validation diner's restaurants with each seed and with their mean" hidden>
<template><!--
{{#include ../design/rank-ensemble-view.json}}
--></template>
</div>

| U1023 · venue | Grade | Seed 42 | Seed 7 | Seed 123 | Mean | Rank at 42 → mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 132715 | 0 | −0.13854 | 0.11338 | 1.45838 | 0.47774 | 3 → 2 |
| 132717 | 0 | −0.09159 | 0.36601 | 0.58551 | 0.28664 | 2 → 3 |
| **132733** | **2** | −0.13983 | 0.44635 | 1.53434 | **0.61362** | **4 → 1** |
| 132740 | 0 | −0.03211 | 0.03344 | 0.76470 | 0.25535 | 1 → 4 |

Only one venue earned a positive grade. It contributes `1 / log2(5)`
at rank four and full credit at rank one. **NDCG@10 ↑** goes from
**0.43068 to 1.00000**. Higher is better. Scores can be negative and
are meaningful only within a query. The sort uses full precision.

- **U1076:** Set the list length to **Top 1**. Seed 42 chooses `135073`
  (grade 2). The mean chooses `135027` (grade 0). Switch to **Top 3**.
  The three leaders have identical features, so the earlier input wins.
- **U1019:** Every grade is zero. The models still return a list. There
  is no relevant venue to rank, so this diner contributes to the
  skipped count instead of the mean.

## Reproduce the list

Use a fresh run folder. The [grid](ensemble.md#use-your-own-models)
changes just the training seed.

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml \
  --grid examples/ensemble.yaml --run runs/three
cargo tabrivet ensemble examples/restaurants/validation.csv \
  --model runs/three/trial-001/seed-42/best.safetensors \
  --model runs/three/trial-001/seed-7/best.safetensors \
  --model runs/three/trial-001/seed-123/best.safetensors \
  --item venue --top-k 3 -o runs/three/top3.csv
```

Replace the last line with `--top-k 1,3,5,10` to evaluate four list
lengths in one pass. Or [use the Rust SDK](ensemble.md#try-it-in-rust).
The CSV reader encodes each batch once. A query can cross any number of
batches. The shortlist keeps only the best `k` items so far.

The [tuning leaderboard](tuning.md#does-a-better-mean-give-you-a-better-model)
averages **three evaluation metrics**: **0.865800** on the 23 eligible
validation diners. Here, scoring the **one combined list per diner**
gives **0.868701**. Sorting and truncating each list before averaging
would throw away some of the candidates.

## Did the improvement carry over?

We reused the original [RankNet and XGBoost fits](rank-weighting.md)
on previously reported splits. The comparison was [specified in advance](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/3815ecb/benchmarks/rank-ensemble-protocol.md).
We kept seed 42 as the single model. The mean uses seeds 42, 7 and 123
in that order, with `f64` addition and division. We used the RankNet rule
selected on validation: Swap on Retail and Uniform on the other two.

| UCI task | Training | Validation · eligible / all | Test · eligible / all |
| --- | --- | ---: | ---: |
| [Retail](retail.md) · next 61 days | 1,884 shopper windows × 128 items | 1,161 / 2,920 | 1,521 / 3,351 |
| [Microsoft Web](msweb.md#build-the-ranking-table) · hide one visit | 5,779 visitors × 32 areas | 3,398 / 3,398 | 3,453 / 3,453 |
| [Restaurants](ranking.md#rank-restaurants-for-new-diners) · graded preferences | 610 ratings from 72 diners | 23 / 28 | 26 / 28 |

<div class="tr-figures">
<img src="assets/benchmark-rank-ensemble-validation.svg" alt="Validation NDCG at ten, higher is better. Averaging RankNet scores improved all three datasets.">
<img src="assets/benchmark-rank-ensemble-test.svg" alt="Test NDCG at ten, higher is better. RankNet seed 42 beat its three-model mean on all three datasets. XGBoost led on Microsoft Web.">
</div>

**Δ = mean-list NDCG@10 − seed-42 NDCG@10**. A positive difference
favors averaging. The last column reverses only exact ties in both
lists, including all candidates tied across the cutoff.

{{#include ../design/rank-ensemble-quality.md}}

The largest drop was on Restaurants, where only **26** diners counted.
Reversing ties changed the difference from **−0.010743 to +0.000167**.
Consider what else might distinguish venues with the same inputs:
[distance and cuisine](dining.md) are two possibilities.

On Retail, both native choices scored above the XGBoost reference.
On Web, both scored below it. The three XGBoost 3.4.1 fits produced
identical scores within each dataset. Averaging identical answers
cannot change their order.

### What if only the first item matters?

On Web, the mean put the hidden visit first for **three more visitors**
out of 3,453, even though NDCG@10 fell. **Hit@1 ↑** counts only the
first result. **[MAP@10 ↑](rank-map.md)** also credits later matches.
Both average across eligible queries. Higher is better.

{{#include ../design/rank-ensemble-matches.md}}

The last two columns count model files in bytes. “Three” sums the three
saved files, even for identical trees. A serving system only needs one
copy of an identical model.

## What does a second and third model cost?

**Keep one model for these workloads.** On Web that took **504 ms** for
the validation file, compared with **735 ms** for three resident models
and **1,069 ms** for three streamed models. The streamed process also
peaked higher in RAM in all 18 comparisons with three resident models.
All three native model files together use less than 16 KiB per dataset.
Saving the space for two sets of weights matters little at this scale.

Already have all three models and a list in memory? [Compare two ways
to serve a top ten](ensemble-session.md#compare-one-request) without
reading a CSV on every request.

The native Rust CLI read **373,760** Retail rows, **989,271** Web rows
or **238** restaurant rows per validation pass. All three modes use
`ensemble`, one CPU thread, batches of 512 and the same four cutoffs.

- **Single:** keep seed 42 in memory.
- **Resident:** keep all three models and reuse them across batches.
- **Stream:** verify one model at a time, then reopen and check each
  model for each batch. This limits live weights. It adds file reads.

<div class="tr-figures">
<img src="assets/benchmark-rank-ensemble-time.svg" alt="Median wall time in milliseconds, lower is better. One model had the lowest median on all three datasets. Exact values below.">
<img src="assets/benchmark-rank-ensemble-ram.svg" alt="Median process peak RAM in MiB, lower is better. Streaming had the highest median on each dataset.">
</div>

{{#include ../design/rank-ensemble-costs.md}}

Each value is a median of six fresh processes. **Load** covers initial
verification and loading. **Evaluate** includes reading the CSV, scoring,
ranking and reloading streamed members. **Wall** includes startup through
exit. **Peak RAM** is process-wide maximum resident memory through exit.
One MiB is 1,048,576 bytes. Lower is better for time and memory.

<details>
<summary>Compare the two modes within each round</summary>

Each cell shows the median of six paired differences, with the number
of times the first named mode used less in parentheses. Negative favors
the first named mode. Medians of paired differences can differ from
differences of medians.

{{#include ../design/rank-ensemble-pairs.md}}

</details>

## Check the evidence

```sh
cargo xtask rank-ensemble --archive
cargo xtask rank-ensemble --archive --json
```

The [benchmark notes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#ranking-ensembles)
describe the measurements and the original score checks. Replay uses
the archived grades and ordered tie blocks. No model download is needed.

**Sources:** D. Chen, [Online Retail](https://doi.org/10.24432/C5BW33);
J. Breese, D. Heckerman and C. Kadie, [Anonymous Microsoft Web Data](https://doi.org/10.24432/C5VS3Q);
R. Medelln and J. Serna, [Restaurant & consumer data](https://doi.org/10.24432/C5DP41).
UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We grouped candidates, derived features and attached model scores.
