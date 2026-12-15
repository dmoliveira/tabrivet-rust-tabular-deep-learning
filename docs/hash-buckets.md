# Will this shopper buy the same product again?

A shopper bought a harmonica and some paper bunting on the same day.
By 1 August, 178 days had passed without another purchase of either
item. A model that knows only **how often** and **how recently** they
were bought has to give them the same score.

What if we also tell it **which shopper and product**? On 37,060
shopper–product pairs, TabRivet’s mean test log loss fell from **0.451841
to 0.429211** with 256 hash buckets. The tradeoff was a larger model
and a slower response. And those two products still tied.

<img class="tr-cover" src="assets/hash-buckets.webp" width="1200" height="400" alt="A cup and an alarm clock send different tags to a single orange tray.">

## Follow two products

We join the IDs with a colon: `203:28` for the harmonica, `203:38`
for the bunting. A **hash** turns each string into a number. We use
the number to assign the key to a group, or **bucket**. Two different
keys can land in the same bucket. That’s a **collision**.

Change **Hash 256** to **Hash 1,024**. Then switch to **XGBoost**.
Does separating the keys always change the prediction?

<div class="tr-response" data-collision role="group" aria-label="Compare two earlier purchases by shopper 203" hidden>
<template><!--
{{#include ../design/buckets-products.json}}
--></template>
</div>

With 256 buckets both keys land in **159**. With 1,024 they land in
**415** and **671**. At seed 42, the network now puts the harmonica
first. The trees still tie. A model can ignore a difference in its inputs.

{{#include ../design/buckets-products.md}}

These are **validation** probabilities at seed 42. Only the harmonica
was bought again in August or September. We picked this pair to show
how a collision works. Use the full comparison below to decide on a width.

## Try it in Rust

Run [lesson 31](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/buckets.ipynb)
from the checkout. It builds the tables, fits all three networks and
writes `loss.svg`, `bytes.svg` and `products.svg`.

```sh
cargo notebooks buckets
```

To fit just the 256-bucket recipe, choose a new directory:

```sh
cargo run --locked --release --no-default-features --example repurchases -- runs/again
cargo tabrivet check runs/again/repurchase.yaml
cargo tabrivet train runs/again/repurchase.yaml --run runs/again/fit --quiet
cargo tabrivet predict runs/again/fit/best.safetensors runs/again/validation.csv -o runs/again/scores.csv
```

Read `probability_1` in `scores.csv`. The first row, key `0:0`, gets
**24.80%**. Compare lines **2,955** and **2,957** in both CSVs, counting
the header as line 1. You’ll see the tie for shopper 203.

<details>
<summary>See the YAML and how Rust builds each row</summary>

```yaml
{{#include ../examples/retail/repurchase.yaml}}
```

To try Base, remove `categorical`, `hash_buckets` and `min_frequency`.
Keep `features` and the same CSVs. Train in another directory.

The [split generator](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/repurchases.rs)
uses `PurchaseLog::window`. Each earlier purchase contributes to
`frequency` and `recency`. Only the future window supplies `bought`.

```rust,ignore
{{#include ../examples/repurchases.rs:table}}
```

The SDK takes **raw keys**. For the fitted 256-bucket model:

```rust,ignore
let key = &model.profile().vocabularies[0];
assert_eq!(key.bucket("203:28"), Some(159));
assert_eq!(key.id(Some("203:28")), Some(161));
let score = model.predict_mixed(&[Some(1.), Some(178.)], &[Some("203:28")])?;
```

Slots 0 and 1 are reserved for missing and rare values. Frequent
buckets get consecutive slots in numerical order. All 256 occur in
training, so bucket 159 gets slot 161. Four numerical channels come
first, placing the active value at **index 165** in the sparse row.
See [hashing rules and limits](config.md#bound-a-large-category).

</details>

## Count keys before hashing

The training set contains **25,844 distinct keys**. An exact dictionary
stops at 4,096, even with `min_frequency: 3`, because the limit applies
before pooling. Hashing lets us bound the number of groups in advance.

| Input | Occupied buckets | Additional keys sharing a bucket | Most keys in one bucket | Model inputs |
| --- | ---: | ---: | ---: | ---: |
| Base | — | — | — | 4 |
| Hash 256 | 256 | 25,588 | 127 | 262 |
| Hash 1,024 | 1,024 | 24,820 | 44 | 1,030 |

Base uses two standardized numbers and two missing flags. Each hashed
model adds the occupied buckets and two reserved slots. Only training
rows set the means, standard deviations and bucket counts.

**5,102 validation keys** and **11,216 test keys** never appeared in
training. Every bucket was already occupied, so the [shift report](analysis.md#check-classes-and-categories)
found **zero new buckets**. If you need to spot new keys, count them
before encoding. A familiar bucket doesn’t imply a familiar shopper.

## Compare the same pairs

We used the [128-product catalog](retail.md) fixed before April 2011.
Its 79,150 records count distinct purchase days by shopper and product.
At each cutoff we kept every earlier pair, even if the shopper never
returned. The label asks whether that pair recurred in the next 61 days.

| Use | History ends | Label window | Pairs | Bought again |
| --- | --- | --- | ---: | ---: |
| Train | 31 March | April–May | 19,040 | 3,536 |
| Train | 31 May | June–July | 25,844 | 4,513 |
| Validate | 31 July | August–September | 30,946 | 5,739 |
| Test | 30 September | October–November | 37,060 | 6,779 |

Each pair gets one vote per window. The test repeat rate was **18.29%**.
This asks about products a shopper already bought. To include new ones,
[rank the whole catalog](retail.md#three-slots-or-ten).

Start with **Test · Log loss ↓**. Switch to **Seed 7**, then **Seed 42**.
How much does the gain vary? Choose **Fit peak RAM ↓** or **Warm p95 ↓**
to see the cost of each width. Each scale starts at zero and stays fixed
across seeds or timing rounds for the selected learner and measure.

<div class="tr-response" data-buckets role="group" aria-label="Compare repeat-purchase scores, time and memory at three input widths" hidden>
<template><!--
{{#include ../design/buckets-view.json}}
--></template>
</div>

**Log loss ↓** penalizes confident mistakes. **Brier ↓** measures
squared probability error. **Average precision (AP) ↑** rewards putting
repeat purchases early. **ROC AUC ↑** measures how often a repeat ranks
above a nonrepeat. AP keeps whole ties; AUC gives ties half credit.

For time and RAM, the bars show medians. The change below them is
calculated **within each seed or round first**, then summarized by its
median. For example, the two fit peaks of 10.48 and 12.89 MiB differ
by 2.41 MiB, while the median paired increase was 2.50 MiB.

### Choose on validation

We chose the lowest mean validation log loss per learner, using seeds
**42, 7 and 123**. We averaged scores, keeping each model’s predictions
separate. Bold labels show the choices locked before test scoring.

{{#include ../design/buckets-validation.md}}

### Check on test

{{#include ../design/buckets-test.md}}

Both selected models beat their own Base on log loss at all three
seeds without lowering mean test AP. That meets the
[rule set before fitting](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/4f363ad/benchmarks/hash-buckets-protocol.md#scores-and-costs).
TabRivet gained **0.022631 nats** on average. XGBoost gained just
**0.000210**. Its 256-bucket model did better on test, but we kept
the validation choice.

**For this task**, try 256 buckets with TabRivet. For XGBoost, weigh
the small gain against the cost of the wide dense matrix below.
The same pairs recur across months, and these historical windows have
been used in other studies. A wider input also changes neural initialization
and training. This comparison alone can’t tell us how much the key taught
the model.

<details>
<summary>Check each seed and the training settings</summary>

{{#include ../design/buckets-pairs.md}}

Each Δ is Hash minus Base on the same seed, before rounding. Steps are
selected epochs or boosting rounds, Base → Hash. XGBoost predictions
were identical across seeds for a given width, so its three rows repeat
one result.

- **TabRivet:** width 16, one residual block, AdamW at 0.003, weight
  decay 0.01, batches of 512, shuffle buffer of 16 batches. No dropout
  or smoothing. Up to 16 epochs, patience 3.
- **XGBoost 3.4.1:** official CPU `gbtree`, `hist`, `binary:logistic`,
  `eta=0.05`, `boost_from_average=1`. Up to 2,000 rounds, patience 50.
  It received the same dense `f32` values, including zeros.

Each fit kept the earliest minimum validation log loss. We scored
the saved probabilities without clipping or refitting.

</details>

## Time and peak RAM

One CPU thread on an Apple M5 Pro, macOS 26.4.1, Rust 1.100.1.
**↓ Lower is better. ↑ Higher is better.** Each peak covers the whole
process through exit, including buffers and libraries. Select a RAM
measure above for exact bytes. One MiB is 1,048,576 bytes.

### Fit and export

Medians across three seeds. **Test** here means exporting probabilities
for all 37,060 test rows in a new process. Compare widths **within**
each learner: TabRivet reads CSVs, applies transforms and saves recovery
checkpoints during training. The tree worker starts with prepared matrices.
Neither timer includes compilation or building the common rows.

{{#include ../design/buckets-costs.md}}

TabRivet’s selected model took **274.56 ms** to fit and peaked at
**12.89 MiB**. XGBoost’s selected model peaked at **1,219.83 MiB**
in this dense workflow. Its saved file was smaller than the Base file:
model size alone is a poor estimate of training RAM.

<details>
<summary>Why include two Manual rows?</summary>

We independently replaced each key with a string such as `b0159` and
trained ordinary exact categories. At both widths, all six paired fits
matched native hashing on transformed values, validation loss histories,
selected epochs and prediction CSVs. The saved metadata differs.

The Manual rows above start **after** the conversion. Add preparation
once per fit for the comparison below. **Extra** is the median paired
difference from native hashing, calculated before taking medians.
Preparing test inputs was timed separately, once per width.

{{#include ../design/buckets-prep.md}}

</details>

### Score one encoded row

<div class="tr-figures">
<img src="assets/benchmark-buckets-p95.svg" alt="Warm p95 ↓. Base to selected width: TabRivet 0.292 to 0.500 microseconds, XGBoost 9.250 to 17.250.">
<img src="assets/benchmark-buckets-ram.svg" alt="Serving peak RAM ↓. Base to selected width: TabRivet 3.00 to 16.61 MiB, XGBoost 7.06 to 39.22.">
</div>

{{#include ../design/buckets-calls.md}}

At seed 42, each process cycled over the first 4,096 validation rows.
We excluded the first request and 1,024 warm-ups, then timed **16,384**
single-row calls. The table gives the median of three fresh processes
per design. **p95** means 95% of timed calls finished within that time
in the corresponding process. Rates use the whole timed loop.

These calls start **after encoding**. TabRivet’s `predict_transformed`
allocates the result. The tree worker creates a `DMatrix` for each call
and converts its predictions to the same owned output. Peak RAM includes
the stored inputs and verification. All 98,304 prefix checks matched
the saved predictions.

## Reproduce the results

```sh
cargo xtask hash-buckets --archive
```

This rebuilds the rows from the event log and checks 24 fits, 48
prediction exports and 393,216 timed calls offline. Omit `--archive`
to train the native models through validation. See [benchmark commands
and raw measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#hashing-shopper-and-product-keys)
for XGBoost and test scoring.

Source: D. Chen (2015), [Online Retail](https://doi.org/10.24432/C5BW33),
UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[How the extract was made](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#recommend-products-from-earlier-purchases).
