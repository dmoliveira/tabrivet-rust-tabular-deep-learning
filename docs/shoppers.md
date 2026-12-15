# Can similar shoppers improve a top ten?

One shopper bought a tea glass. The original model put it **17th**.
Give the model one more clue from shoppers with similar baskets and
the glass makes the list at **9th**. On later purchases the average
ranking improved, but **481 of 1,521** shoppers got worse rankings.

<img class="tr-cover" src="assets/shoppers.webp" width="1200" height="400" alt="Two baskets share a striped teapot and an orange. A red mug in the second basket suggests a product for the first.">

```sh
{{#include ../design/start.txt:shoppers}}
```

[Lesson 27](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/shoppers.ipynb)
fits two networks on the bundled data. The second command checks the
recorded [three-seed benchmark](#test-on-later-purchases) offline.

## Follow the purchase

Both shoppers bought just **one** catalog product in August–September.
Choose **Gain** or **Loss**, then switch seeds. The line falls **after**
rank 10. A lower rank number is better.

<div class="tr-response" data-shoppers hidden role="region" aria-label="Validation purchases moving across the top-ten boundary">
<template><!--
{{#include ../design/shoppers.json}}
--></template>
</div>

| Shopper and purchase | Earlier buyers | Weighted vote | Seed 42 | Seed 7 | Seed 123 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1754 · tea glass, ID 115 | 28 / 200 | 12.27% | 17 → 9 | 20 → 8 | 22 → 9 |
| 1512 · lunch bag, ID 53 | 35 / 200 | 17.02% | 10 → 12 | 10 → 11 | 10 → 13 |

The lunch bag had **more** support, yet it lost its place. At seed 42,
two wicker hearts went from 15th and 13th to 9th and 10th. RankNet
learns how to combine all its inputs, and a refit can change every score.
These are the lowest shopper IDs to gain or lose a hit at seed 42
among people with a single purchase. They illustrate the cutoff.

## How a vote works

1. Freeze everyone’s purchase history **before** the prediction window.
   Count a product once per person, even if they bought it on five days.
2. Compare two shoppers by **binary cosine**: shared products divided
   by the square root of the product of their distinct product counts.
   Skip yourself and people with no overlap. Keep the closest `k`, with
   smaller shopper IDs first on ties.
3. For each product, divide the weight of neighbors who bought it by
   the weight of all retained neighbors. Each weight is that neighbor’s
   cosine. With no matches, every vote is zero.

For the tea glass, **28 / 200 = 14%** of the neighbors bought it, but
their share of the weight is **8.281 / 67.512 ≈ 12.27%**. A person
can support several products. This fraction describes earlier baskets;
it does not predict a 12.27% chance of buying the glass.

**Try it.** In step 2, set `shopper = 1512`, `product = 53`, `k = 8`.
One of eight neighbors bought the bag. The next two did not. The
numerator stays fixed while the vote falls from **11.24% to 9.23%**.
This cell changes only the inspection. The fitted recipe still uses 200.

## Online Retail · four windows

[UCI Online Retail](https://doi.org/10.24432/C5BW33) · CC BY 4.0 ·
541,909 invoice lines → **79,150** distinct day–shopper–product events
from **3,977** shoppers. Freeze the 128-product catalog and descriptions
before April 2011. Every list considers all 128 products, including
repeats. The same shopper can return in later windows.

| Purchases to predict | Prior shoppers | Lists kept | Candidate rows | Products bought |
| --- | ---: | ---: | ---: | ---: |
| Train · Apr–May | 1,978 | 877 | 112,256 | 7,016 |
| Train · Jun–Jul | 2,524 | 1,007 | 128,896 | 7,440 |
| Validate · Aug–Sep | 2,920 | 2,920 | 373,760 | 9,215 |
| Test · Oct–Nov | 3,351 | 3,351 | 428,928 | 11,327 |

“Products bought” counts distinct shopper–product pairs within each
window. Training keeps only lists with both labels. **Every** earlier
shopper can still be a neighbor, even without a training list. Evaluation
keeps all lists. Scores give equal weight to shoppers with a catalog
purchase: **1,161** on validation and **1,521** on test.
[Data preparation and attribution](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#recommend-products-from-earlier-purchases).

## Choose on validation

Keep the [six original inputs](retail.md#build-the-six-inputs). Train
either that base recipe or add **one** vote from up to 10, 50 or 200
neighbors. Each model picks its best epoch on validation. The numbered
columns give **validation NDCG@10 ↑** by seed. The final columns average
over the three fits, including process wall time and peak RAM.

{{#include ../design/shoppers-selection.md}}

**NDCG@10 ↑** rewards purchased products near the top, relative to an
ideal list. **MRR@10 ↑** rewards an early first purchase: 1/rank for
a hit, zero for a miss. Higher is better for both. The primary measure,
mean NDCG, chose **200**. If we cared only about the first hit, **10**
had the highest mean MRR. We kept the original selection rule.

The comparison uses a 16-unit network with one residual block, trained
for up to ten epochs. At seed 123, the vote improved NDCG by just
**0.000118** and MRR fell. The averages hide that disagreement.

## Test on later purchases

Score only **Base** and **Vote 200** on October–November. Mean NDCG@10
rose **0.457244 → 0.464290** and MRR@10 rose **0.577766 → 0.583324**.
Both increased on each seed. **Items hit** counts purchased products in
the first ten. **Lists hit** counts shoppers with at least one hit.
Time and RAM here cover evaluation from an already prepared CSV.

{{#include ../design/shoppers-test.md}}

The [original Retail study](retail.md#results-at-a-glance) reports the
seed-42 base score, **0.455834**. Here we compare the same seeds on
both sides. The next table counts each shopper’s list once per seed.

{{#include ../design/shoppers-lists.md}}

Across the three seeds, **834** purchased products entered the top ten
and **686** left on test. Of the **148** net extra hits, **115** were new
to the shopper and **33** were repeats. On validation the lists included
more purchases, yet **five fewer lists** had a hit.

### How often did shoppers gain?

Average each shopper’s results across seeds first. Each person now
counts once per split.

<img src="assets/benchmark-shoppers-change.svg" width="430" alt="Vote 200 minus base. On test, the 95% shopper interval is positive for NDCG at ten but crosses zero for MRR at ten. Both validation intervals cross zero.">

| Split · metric | Better / tied / worse | Mean change | 95% shopper interval |
| --- | ---: | ---: | ---: |
| Validation · NDCG@10 ↑ | 446 / 304 / 411 | +0.003406 | −0.000078 to +0.006874 |
| Validation · MRR@10 ↑ | 220 / 732 / 209 | +0.004427 | −0.003040 to +0.011946 |
| Test · NDCG@10 ↑ | 598 / 442 / 481 | +0.007045 | +0.003792 to +0.010308 |
| Test · MRR@10 ↑ | 313 / 954 / 254 | +0.005558 | −0.000628 to +0.011796 |

We resampled shoppers **20,000 times** with replacement, keeping both
models and all three seeds together. The interval shows sensitivity to
which shoppers were scored. It holds the fitted networks, shared
neighbors and dates fixed. It cannot tell us what will happen next season.

**Who gained?** Among 292 test shoppers with 1–5 earlier products and no
retained training list, mean NDCG rose by **0.019898**. Yet 63 lost
ground. We noticed this group on validation. Treat it as a question for
another period before using it to choose a model for each shopper.

<details>
<summary>Compare short and long histories, with and without a training list</summary>

“Yes” means at least one of the shopper’s two training windows supplied
a list with both labels. “No” includes people who first appeared later.
Count distinct earlier products at each cutoff. Each shopper falls in
exactly one row per split. Positive changes favor the vote.

{{#include ../design/shoppers-groups.md}}

</details>

## What does it cost?

Two experiments answer different questions. The first adds the vote to
the model. The second [speeds up the same vote](#same-votes-less-time).
Each reports medians from its own six paired rounds.

### Add a vote to the base model

For seed 42, rerank the **2,920 validation lists** directly from sparse
histories and product text using the original search. Then try restricting the network to at most
50 positive text matches. Products missed by search still count against
the score. Read each cell **Base → Vote 200**.

<div class="tr-figures">
<img src="assets/benchmark-shoppers-time.svg" alt="Median ranking time for every validation list together. All products: 50.73 to 117.74 ms. Up to 50 text matches: 18.18 to 88.00 ms. Lower is better.">
<img src="assets/benchmark-shoppers-ram.svg" alt="Median peak resident RAM. All products: 7.05 MiB for both. Up to 50 text matches: 8.57 to 8.70 MiB. Lower is better.">
</div>

{{#include ../design/shoppers-serving.md}}

The smaller pool cuts network work, but each shopper still needs a
neighborhood. Adding the vote took a median **68.26 ms** extra for the
full catalog and **69.32 ms** for the smaller pool, pairing runs within
each of six rounds. Both were slower in all six. The table reports
separate medians, so subtracting them gives slightly different numbers.

**Rank** includes building the buyer index, finding matches, scoring and
selecting ten. **Wall** also includes startup, the snapshot, retrieval
and result checks. **Peak** is process-wide RSS at exit. The validation
buyer index itself holds **130,656 bytes** in three arrays on a 64-bit
host. It stores earlier purchases by item, without a square matrix of
shopper scores. [Measurement protocol and hashes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#similar-shoppers).

### Same votes, less time

Keep the **same seed-42 Vote 200 model**. Change only how we find the
neighbors. Both versions returned the same products, in the same order,
with identical scores. The faster one reranked the full catalog in
**76.40 ms** and the smaller pool in **42.64 ms**. Those are totals
for 2,920 shoppers, including the work of building the buyer index.

<div class="tr-figures">
<img src="assets/benchmark-shopper-speed.svg" alt="Median reranking time, lower is better. Full catalog fell from 118.38 to 76.40 ms. Up to 50 text matches fell from 84.38 to 42.64 ms.">
<img src="assets/benchmark-shopper-peak.svg" alt="Median process peak RAM, lower is better. Full catalog went from 7.09 to 7.05 MiB. Text matches went from 8.67 to 8.68 MiB.">
</div>

**All** scores 373,760 candidates. **Text** scores 119,852. **Paired Δ**
is the median change within a round, after minus before. **Lower in**
counts rounds where the new search used less time or RAM.

{{#include ../design/shopper-speed.md}}

Time fell in every pair. Peak RAM moved little, with three lower readings
in each pool. A run that builds the full snapshot still has to keep the
same histories, products and model in memory.

<details>
<summary>Repeat with a fresh fit on a busier machine</summary>

We retrained once. The model, training history and validation predictions
matched exactly. On the same computer with other jobs running, the
buffer won **11 of 12** timing pairs. The smaller pool had one slowdown
and used **0.27 MiB more** peak RAM by median paired change. The table
shows before → after. These measurements are separate from the charts.

{{#include ../design/shopper-refit.md}}

</details>

<details>
<summary>How can we skip work without losing a neighbor?</summary>

Imagine you want two neighbors. Once four matches are in the buffer,
keep the best two. Suppose their scores are 0.9 and 0.7. A new match
at 0.6 already has two better rivals. It can never catch up, even if we
have thousands more shoppers to check.

At 0.7, the smaller shopper ID wins. If we visit shoppers in ascending
order, a later tie always loses. With other arrival orders, we compare
IDs explicitly. The code compares exact integer products before rounding
any weights. It sorts the final matches before summing their votes.

For 200 neighbors, the buffer holds up to **400 matches**. The search
also adapts to how many buyers each product has. A single product needs
just one list. For several widely scattered products we track only the
shoppers we reach. When many lists overlap, it can be cheaper to scan
the counts between the first and last buyer.

</details>

```sh
cargo xtask shopper-speed --archive
```

[Reproduce the two-build comparison](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#same-shopper-model-two-builds).

## Use the feature

```sh
cargo playbook --shopper-votes
```

In the printed folder, open `retail/shoppers/ranked.csv` for the first ten products per
shopper or `retail/shoppers/shuffles.json` to see what happens when the
vote and co-purchase columns are shuffled. To edit the recipe first:

```sh
cargo playbook --shopper-votes --prepare shop-inputs
cargo tabrivet train shop-inputs/shoppers.yaml --run runs/shop-model
```

Use new folders. The prepared tables contain `vote10`, `vote50` and
`vote200`. Only columns named under `features` enter the model.

```yaml
{{#include ../examples/retail/shoppers.yaml}}
```

In Rust, inspect a neighbor’s weight and the vote for a product:

```rust
use tabrivet::{baskets::PurchaseLog, features::Tfidf};
let items = ["green teapot", "orange", "red mug"];
let text = Tfidf::fit(items, 100)?.transform(items)?;
// Day, shopper ID, product ID. Only shopper 8 bought the mug before day 4.
let events = [(1, 7, 0), (2, 7, 1), (1, 8, 0), (2, 8, 1), (3, 8, 2), (4, 7, 2)];
let log = PurchaseLog::from_sparse(text, events)?;
let past = log.before(4)?;
let result = past.shopper_votes(0, 200)?; // row 0 is shopper 7
let peer = result.neighbors[0];
assert_eq!(past.shoppers()[peer.row], 8);
assert_eq!(peer.shared, 2);
assert_eq!(result.votes[2], 1.0); // the only matching shopper bought it
```

`write_csv_with_votes` makes labeled tables. `candidates_csv_with_votes`
uses the same inputs for serving. Both accept up to eight increasing
neighbor counts in `1..=4096`. For [in-memory reranking](candidates.md),
`rerank` and `rerank_pools` read the vote counts directly from the
model. A recipe without votes skips the buyer index.
