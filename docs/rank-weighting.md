# Does paying more attention to the top ten help?

Shopper 0 bought a red lunch bag. All three models put it on the first
page. One put it **second**, another **fifth**, the third **seventh**.
If we only count whether the page contained a purchase, they all get the
same credit. **NDCG@10 ↑** rewards the higher position.

<img class="tr-cover" src="assets/rank-weighting.webp" width="1200" height="400" alt="A red alarm clock moves from the far end of a shelf to the first spot, ahead of a pot, cup, plant and parcel.">

We trained RankNet two ways. **Uniform** gives every selected pair the
same weight. **Swap** gives more weight to pairs whose positions matter
more to NDCG@10. It won validation on Retail, but its small lead
disappeared on the next two months of purchases. **Start with Uniform**
unless repeated comparisons on your own lists support a change.

Each rule was trained three times. What happens if you [combine the
three models before sorting](rank-ensemble.md) instead of serving one?

## Follow a lunch bag

Start with **Shopper 0**. Find product **2**, then switch **Rank with**
from Uniform to Swap and XGBoost. “Was 5” means Uniform originally put
that item fifth. “Outside 10” means it came from below the cutoff.

<div class="tr-response" data-ranked-lists role="group" aria-label="Reorder one validation list and inspect its observed grades" hidden>
<template><!--
{{#include ../design/rank-weighting-lists.json}}
--></template>
</div>

| Shopper 0 | Lunch bag position | Purchases in top ten | NDCG@10 ↑ |
| --- | ---: | ---: | ---: |
| Uniform | 5 | 1 of 4 | 0.15102 |
| Swap | 7 | 1 of 4 | 0.13013 |
| XGBoost | 2 | 1 of 4 | 0.24630 |

All four purchases count toward the *ideal* order. Only the lunch bag
appears in the first ten. Its position accounts for the entire difference.
Now try these examples:

- **Shopper 8:** Swap puts the purchased LOVE blocks ahead of the
  bunting. NDCG@10 rises from **0.63558 to 0.78601**.
- **Shopper 3:** No product in the catalog was bought. There is no
  positive example to put first. We exclude this list from quality
  averages and keep it in request timings.
- **Microsoft Web → Visitor d10003:** All three put Knowledge Base first.
  Reordering the other areas has no effect on this visitor’s score.
- **Restaurants → Diner U1081:** Keep Uniform. Switch **Exact ties** to
  **Later first**. Venue 135076, rated 1, moves ahead of 135052, rated 0.
  A tie also crosses the tenth position. NDCG@10 changes from **0.64584
  to 0.86366** without changing a single prediction.

The viewer takes the **first 28 validation queries** from each dataset,
in order, including all 28 diners. It uses seed 42. Of these 84 queries,
19 have no positive grade. In 11 of the 252 model–query combinations,
a tie crosses position ten. Look at
[all eligible queries](#compare-the-models) before choosing a method.

## Try the same pairs

```sh
cargo notebooks ranking
```

In [lesson 5](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/ranking.ipynb),
one diner rated eight venues. Of 28 possible pairs, 17 have different
ratings. Uniform gives each **5.88%** of the loss. Suppose all model
scores tie. Swapping the first and last venues would move a favorite
to the bottom. That pair gets **19.47%** with Swap. The last two get
just **0.17%**. In step 3, set `last_score` to `1.0` and run the cell
again. Which pairs in `shares.svg` gained weight?

The weights change as the network learns. Scoring still needs just
one model. To inspect the weights without fitting:

```sh
cargo run --no-default-features --example rank_weights
```

To try both rules on your own ranking recipe, use this
[grid](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/restaurants/weighting.yaml):

```yaml
{{#include ../examples/restaurants/weighting.yaml}}
```

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml \
  --grid examples/restaurants/weighting.yaml --run runs/first-ten
```

Open `runs/first-ten/report.json`. The smallest `mean_score` wins:
it measures **1 − validation NDCG@10 ↓**. Seed 42 alone favors Swap.
Across the three seeds, Uniform leads **0.865800 to 0.855176**.
`selected_model` points to seed 42 of the winning rule.
[See the Rust API and swap calculation](rank-pairs.md#inspect-the-weights).

## Compare the models

Try **Retail → Test · NDCG@10**. Change **Show** from the mean to seed
42, then 7. Which model leads? Switch to **hit rate** to see why the
answer depends on what you want the list to do.

<div class="tr-response" data-rank-weighting role="group" aria-label="Compare ranking quality, latency, throughput, model size and peak RAM" hidden>
<template><!--
{{#include ../design/rank-weighting-view.json}}
--></template>
</div>

<div class="tr-figures">
<img src="assets/benchmark-rank-validation.svg" alt="Mean validation NDCG at ten, higher is better. Swap leads on Retail, XGBoost on Microsoft Web and Uniform on Restaurants.">
<img src="assets/benchmark-rank-test.svg" alt="Mean test NDCG at ten, higher is better. Uniform leads on Retail, XGBoost on Microsoft Web and Restaurants. All values follow.">
</div>

All scores below use the **first ten positions**. Higher is better.
**MRR** rewards finding the first positive early. **Hit rate** counts
lists with any positive in the first ten. **Reversed** changes only the
order of exact score ties, including ties across position ten.
Bold marks the **native rule selected on validation**. XGBoost is a
separate reference.

{{#include ../design/rank-weighting-scores.md}}

[Compare MAP@1, 3, 5 and 10 on these same predictions](rank-map.md#compare-the-same-predictions).
It gives credit at every match. On Restaurants, the method with the best
first match differs from the one with the highest MAP@10.

- **Retail:** Swap reached slightly more buyers, but the first purchase
  tended to appear later. Hit rate rose by **0.46 percentage points**;
  MRR fell by **0.00322**.
- **Microsoft Web:** XGBoost led on all three test measures. It also
  took longer to [serve one query](#time-one-query).
- **Restaurants:** Every method found a positive for every eligible
  diner. Reversing ties changed the NDCG leader from XGBoost to Uniform.
  With only 26 eligible diners, treat this as a check on graded ratings.

## Did the improvement repeat?

Subtract Uniform from Swap on the **same test queries**. Positive changes
favor Swap. A “better” query earns higher NDCG@10 even if its first hit
stays put. “Same” means equal NDCG, which can include different lists.

{{#include ../design/rank-weighting-changes.md}}

All three intervals include zero. On Retail, seed 42 alone suggested
an improvement of **0.004328**. The other two seeds went the other way.

<details>
<summary>See each seed and count the queries that changed</summary>

{{#include ../design/rank-weighting-pairs.md}}

¹ Best validation epoch for Uniform → Swap. Each fit used its own
earliest best checkpoint. XGBoost selected rounds **120, 176 and 3**
on Retail, Web and Restaurants respectively. Within each dataset the
three tree seeds produced identical models and predictions.

</details>

<details>
<summary>How we calculated the intervals and decided what to recommend</summary>

Average the three paired changes for each eligible test query. Draw
the same number of queries with replacement 10,000 times per dataset,
resetting the random seed to 42. Take the 2.5th and 97.5th percentiles
of the resulting means. This describes variation across these queries
with the models held fixed. It cannot tell us how much new seeds,
months or reference visitors would change the result.

We [set the rule before fitting](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/rank-weighting-protocol.md).
Swap had to win validation, improve all three test seeds, raise mean
test NDCG@10 by at least 0.005, keep the lower interval endpoint above
zero, preserve or improve mean MRR and still improve NDCG when ties
were reversed. No dataset met all six conditions.

</details>

## Time one query

One request scores **every candidate** and returns the first ten in
stable order, or all of them on a shorter list. Both workers start with
the same encoded values in RAM. Both allocate results. XGBoost builds
a fresh `DMatrix` on each call.

<div class="tr-figures">
<img src="assets/benchmark-rank-p95.svg" alt="Warm p95 in microseconds, lower is better. On Microsoft Web, Uniform took 35.584, Swap 35.417 and XGBoost 322.125.">
<img src="assets/benchmark-rank-ram.svg" alt="Peak serving RAM in MiB, lower is better. On Microsoft Web, Uniform used 7.875, Swap 7.891 and XGBoost 14.656. All values follow.">
</div>

{{#include ../design/rank-weighting-calls.md}}

**p95 ↓** is the time by which 95% of warm calls finished. **Queries/s ↑**
counts complete lists per second. **Peak MiB ↓** covers the whole process,
including loading and verification. The viewer also gives exact bytes.

We cycled through the first 128 validation queries, or all 28 diners.
Each seed-42 model ran in three fresh processes with rotating order.
Each process made one first call, 256 warm-ups and **4,096 timed calls**.
We excluded loading, the first call, warm-ups and output checks from
latency. The table gives the median of each process statistic. These
single-thread measurements exclude network traffic and feature extraction.
To keep only the first ten in a Rust application, [reuse a CPU session](ranking.md#serve-one-list-at-a-time).
The table above measures the original worker that returns all scores too.
[Compare both public Rust APIs](rank-session.md#where-did-reuse-help)
on the same validation lists and Uniform models.

## Train and export

The Retail Swap fits finished sooner, but they also ran **8, 5 and 6**
epochs versus **8, 10 and 10** for Uniform. Total fit time cannot tell
us whether one update was faster.

{{#include ../design/rank-weighting-costs.md}}

Each value is a median across three seeds. **Fit** includes validation
and saving the chosen model. **Validation** and **Test** time separate
exports of every score to CSV, each in a new process. The native worker
reads CSV and fits or applies preprocessing. The tree worker reads
already encoded files and constructs matrices. Times run from startup
through exit. Dataset preparation and compilation are separate.

## What went into each list?

One row represents one candidate. We kept each query together. The
counts after the slash include queries with no positive grade.

| Dataset | Training rows · queries | Validation rows · eligible / all | Test rows · eligible / all |
| --- | ---: | ---: | ---: |
| [Retail](retail.md) | 241,152 · 1,884 | 373,760 · 1,161 / 2,920 | 428,928 · 1,521 / 3,351 |
| [Microsoft Web](msweb.md) | 184,928 · 5,779 | 989,271 · 3,398 / 3,398 | 1,004,991 · 3,453 / 3,453 |
| [Restaurants](ranking.md#rank-restaurants-for-new-diners) | 610 · 72 | 238 · 23 / 28 | 251 · 26 / 28 |

- **Retail** ranks 128 products using earlier popularity, purchases,
  text similarity and co-purchases. Freeze the catalog before day 121.
  Predict the next 61 days from cutoffs 121 and 182 in training, 243
  in validation and 304 in test. Shoppers can return.
- **Web** hides one visit. The eight inputs include text and co-visits
  from 19,522 separate reference visitors. Train on the hidden area plus
  31 alternatives. Evaluate every unseen area. A top-ten position in a
  short training list can mean something different in the full list.
- **Restaurants** ranks only visited venues using eight categorical
  preferences and venue attributes. Each diner belongs to one split.
  Grades are 0, 1 or 2. IDs and post-visit attributes stay out.

Each method used the same training-fitted inputs: **12, 16 and 38**
encoded columns respectively. RankNet used width 16, one residual
block, AdamW, decay 0.01 and no dropout. Both rules saw the same
comparisons at each matching update.

| RankNet recipe | Batch limit | Shuffle block | Learning rate | Epoch limit | Patience |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retail | 128 | 64 | 0.001 | 10 | 3 |
| Microsoft Web | 32 | 64 | 0.001 | 6 | 2 |
| Restaurants | 64 | 16 | 0.003 | 25 | 5 |

The batch limit counts candidates. Each shuffle block counts queries.
Training makes one update per query. XGBoost 3.4.1 used `rank:ndcg`,
CPU histograms, exponential gain, learning rate 0.05, at most 500 rounds
and patience 25. It constructs its own pairs.

Validation kept the earliest best checkpoint per run. We locked every
choice before preparing test tables. We averaged **scores**, not model
predictions, first over eligible queries and then over seeds 42, 7 and
123. These test splits have appeared in earlier studies.

## Reproduce the comparison

```sh
# Replay the published lists and 110,592 request times offline.
cargo xtask rank-weighting --archive
# Fit the six native networks on the small dataset first.
cargo xtask rank-weighting --dataset restaurants
# Supply the official XGBoost library to run all 27 fits.
cargo xtask rank-weighting --xgboost PATH --include-test
```

Published on an Apple M5 Pro with macOS 26.4.1 and Rust 1.100.1, one
CPU thread per worker. [Data and licenses](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md)
· [Settings, archives and checks](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#ndcg-weighted-ranknet)
· [Training configuration](ranking.md#weight-the-first-ten-results).
