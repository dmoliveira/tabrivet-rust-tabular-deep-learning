# Bench Atlas: three engines on the same rows

On **Forest Cover**, changing how the network reads ten numbers raised
accuracy from **85.99% to 90.32%**. On **Housing**, the same idea cut
RMSE by about $8,048, but XGBoost still led. On **HAR**, a linear
classifier beat both. The choice depends on what you need to predict and
how much training time and memory you have.

[Follow a split across six benchmark passes](benchmarks/) ·
[What changed and why](benchmark-progress.md)

<img class="tr-cover" src="assets/bench-atlas.webp" width="1200" height="400" alt="Three paths connect a stopwatch, a bicycle below a mountain forest and a magnifier over punched cards.">

## Compare a dataset

Choose **Forest Cover** and switch from **Test score** to **Fit · seconds**.
Then choose **Warm p95** and switch between 1 and 64 rows. Each bar measures
one whole request. **↑ Higher is better. ↓ Lower is better.**

<div class="tr-response" data-bench-atlas hidden>
<template><!--
{{#include ../design/bench-atlas.json}}
--></template>
</div>

**Summary** shows the mean test score and the median cost across seeds
42, 7 and 123. The scale screen uses 42 alone. The scikit-learn control is
one fit: logistic regression for text, ridge for the other tasks. Ridge
returns scores rather than probabilities, so it has no log loss here.

[Full results and timings](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/scores.md)
· [Results for each complete run](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks/bench_atlas/cycles)
· [Compare quality and five costs per engine](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/engines.md)
· [Paired ranges](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/sensitivity-scores.md)
· [Data, code and replay](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks/bench_atlas)
· [Notebook](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/compare.ipynb)

### How much does the test sample matter?

Choose **Fashion-MNIST → Test score → Summary**. The original network
beat XGBoost by 0.02 percentage points. When we resampled the test rows,
the middle 95% of the gaps ran from **−0.39 to +0.45 points**. Either
model could come out ahead. On Forest Cover the corresponding range
was **+4.41 to +4.75 points**.

Each comparison uses the same 2,000 draws for both engines. We keep
related rows together where possible: whole participants for HAR, users
for MovieLens and time blocks for Bike and Fraud. Across the 13 prepared
splits, the original network’s range against XGBoost stayed above zero
on five, below on three and included zero on five. These ranges describe
the saved models. They don’t capture how results would change after
retraining or moving to a new population.
[See the resampling units and limits](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/sensitivity.md).

## What did four points of accuracy cost?

Forest Cover has seven classes and **116,203 test rows**. The original
network gives each number one slope. [Quantile ramps](config.md#give-a-number-several-slopes)
let that slope change across up to 16 ranges learned on the fit set.

| Forest Cover | Accuracy ↑ | Fit s ↓ | Fit peak MiB ↓ | 1 row p95 µs ↓ | Serve peak MiB ↓ |
|---|---:|---:|---:|---:|---:|
| TabRivet | 85.99% | 17.41 | 13.42 | 1.958 | 2.91 |
| TabRivet + ramps | 90.32% | 31.72 | 16.80 | 3.334 | 3.11 |
| XGBoost | 81.41% | 83.68 | 914.64 | 229.125 | 16.81 |
| Ridge † | 69.99% | 6.36 | 874.39 | 37.209 | 145.23 |

The extra accuracy cost **14.31 seconds** of training and **1.38 µs**
at p95 for a single prediction. All six ramp trials improved the native
mean and won at least two of three paired seeds. The gain varied: on Bank,
average precision rose only from 0.43658 to 0.43967, still below 0.46631
for trees. On random Concrete, ramps beat trees on mean RMSE but won
only **one** of the three seed pairs against them.

To try both encodings on your own data, [compare scalar inputs and ramps](tuning.md#compare-scalar-inputs-and-ramps)
on the same validation rows and seeds.

### What the clocks include

One CPU thread per release worker, on a shared Apple M5 Pro with 64 GiB.
Fit wall includes startup, reads and saving. The dense neural CLI also
scans CSV and writes checkpoints. Tree, linear and sparse classifiers start
from encoded inputs. Peak RAM is the process high-water resident set (RSS),
measured separately during training and serving. It includes libraries.

Serving starts with encoded rows already in memory. We timed the first
prediction, warmed up 64 times per size, then measured 512 individual calls
and 128 batches of 64. A p95 of 3.334 µs means at least 95% of calls finished
within that time in the median run. The main XGBoost path builds a fresh
DMatrix per call to avoid cached answers. The scikit-learn path includes
Python. These are local calls without network latency.

For throughput, compare the total time divided by the number of rows
instead of dividing p95 by the batch size. In [passes 003–006](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/cycles/batch/006.md),
batching 64 rows cost less per row on every seed in every pass for
24 of 34 native splits. The workers measured single rows first.

### Does the serving interface matter?

Across the 34 original splits, TabRivet's original recipe had lower
single-row and batch p95 and lower serving peak RAM than the DMatrix
path. It used less peak RAM during training on 31 splits and fit faster on
18. The [in-place replay](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/direct.md)
changes the picture. It uses the same trees and input buffers, through the
XGBoost C API, on all 12 prepared datasets plus grouped Concrete.

Choose **Cancer → Warm p95 → 64 rows**. With XGBoost 3.4.1 the original
path took 140.79 µs, versus **75.75 µs** in place and **85.79 µs** for
TabRivet. In-place XGBoost also had lower batch p95 on random Concrete.
TabRivet had lower single-row p95 and serving peak RAM on all 13 splits.
All 59,982 in-place calls across both XGBoost versions matched the original
predictions. The runs took place under different host loads, so the timings
can't isolate the effect of a version upgrade.

### Can the same network answer faster?

On Apple silicon, TabRivet now uses a fixed array for 64 running sums.
We compared the old and new Rust code in alternating order on saved
**validation** inputs. For Concrete batches of 64, median p95 fell from
**72.69 to 49.98 µs**. All 16 dense and sparse cases ran faster in
each of six pairs. Predictions, hidden vectors and heap allocations
matched exactly. Peak serving RAM rose by at most 24 KiB on the paired
measure. One control that skips the changed code, Bank with cached
embeddings, had 7.88% higher p99.
[See the paired results](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks/bench_atlas/width64).
The chart above shows the original test runs.

### Is a smaller model worth it?

On random Concrete, halving `model.width` to 32 **with ramps** cut mean
test RMSE from 5.83 to **5.65 MPa**. The smaller model beat XGBoost 3.4.1
on all three seeds. [Version 3.2.0 had lower mean error](#what-if-you-train-again).
Ramps 32’s 64-row p95 was **35.35 µs** versus **86.17 µs**
for in-place XGBoost 3.4.1, and serving peak RAM was 2.83 versus 5.66 MiB.
Training took longer: 0.87 versus 0.06 seconds.

**For a new concrete mix, use the grouped test.** Of the 206 random
test rows, 125 shared a mixture with fitting and 25 more with validation.
Only 56 used new mixtures. On those 56, the smaller ramp network’s lead
over trees was just 0.08 MPa. On the separate grouped test, all 195 rows
came from unseen mixtures. XGBoost had lower RMSE, **5.20 vs 5.42 MPa**.
The paired range included zero on both tests, even with three seed wins
on the random split. [Compare familiar and new mixtures](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/sensitivity-scores.md#which-mixtures-did-the-models-see).

With scalar inputs, shrinking the network raised error on both Concrete
splits. On Cancer, the smaller network reached 97.95% accuracy, just
below ridge at 98.25%.

These 15 additional fits used previously seen tests. For timing we
rotated the worker order and used the first 64 **validation** rows.
The optimized 64-unit scalar network beat in-place XGBoost at batch p95
on every seed of both original exceptions. The earlier Rust build also
did so on Cancer in this replay. On random Concrete the new scalar
network's p99 was still higher than XGBoost's, 291 versus 173 µs.

<details>
<summary>Test scores, paired request times and peak RAM by width</summary>

Cancer uses ROC-AUC ↑. Concrete uses RMSE ↓ in MPa. Scores are three-seed
means. Costs are medians across worker orderings, then across seeds.
The Rust worker includes the Apple silicon change. XGBoost uses in-place
prediction on the same channels as Scalar. The ramp models use more channels.

{{#include ../design/bench-widths.md}}

[Both builds, individual seeds and training costs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/compact-scores.md)

</details>

## Which gaps closed?

Five follow-ups used **previously seen tests**. We fixed the changes before
refitting, kept the same row order, and refit both references whenever the
inputs changed. Every new native recipe beat its original on all three seeds.
These results suggest what to try on fresh data.

* **Forecasting hourly rentals.** With calendar inputs alone, TabRivet
  missed by 104.65 rentals per hour on average. Ramps cut that to 63.94.
  Treating hour and other calendar fields as categories and combining hour
  with working-day status cut it to **60.40**, versus **64.10** for trees
  with the same inputs. This test uses the last 3,476 hours, unlike the
  [earlier 2,168-hour test](evaluation.md).
* **Rare heartbeats.** ECG5000 has just one fit example of the rarest
  class. Weighting classes by inverse square root of frequency raised
  macro-F1 from **0.42982 to 0.57400**, versus 0.53290 for trees.
  Recall on class 3 rose from 1.16% to 41.47%, but class 5 recall was
  still only 4.55%. Ordinary accuracy above 92% hid that weakness.
* **Predicting prices and strength.** Housing ratios and spatial features
  reduced RMSE from $60,731 to $46,756. Trees still did better at $43,874.
  Ingredient ratios and log age helped both models on Concrete. With
  entire mixtures held out, native RMSE was **5.19 MPa** and tree RMSE
  was **4.59 MPa**. A random row split asks a different question.

### Do ramps still help with extra features?

**Only grouped Concrete met the improvement rule.** We kept the expanded
tables above and added 16-bin ramps to the eight original numeric columns.
The added features stayed scalar. On grouped Concrete, TabRivet’s test
RMSE fell from **5.187 to 4.824 MPa**. All three seeds improved. That
narrowed the observed gap to XGBoost 3.4.1 by 61%, leaving **0.230 MPa**.
Both tree versions won every seed: **4.594 MPa** for 3.4.1 and **4.584 MPa**
for 3.2.0 on average.

<div class="tr-response" data-bench-combined role="group" aria-label="Expanded features, prediction errors and costs" hidden>
<template><!--
{{#include ../design/bench-combined.json}}
--></template>
</div>

**Could one mixture explain the gain?** We left out each of the 86
mixtures in turn. Ramps still beat scalar TabRivet by **0.257 to 0.562
MPa**. But when we resampled whole mixtures, the middle 95% of the gaps
ran from **−0.290 to +0.999 MPa**. Either recipe could lead with a different
mix. The tree versions were close enough that five individual omissions
reversed their order.

Choose **Equal-unit RMSE** to give a mixture tested at five ages the
same weight as one tested once. The ramp model still beat the scalar
model, **5.392 vs 5.808 MPa**. On Housing, a unit is a quarter-degree
tile. Those tiles can also contain training rows.
[See all ranges and omissions](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/combined-scores.md#how-much-does-the-test-mix-matter).
For your own exports, `score-predictions --equal-groups mixture`
[counts rows per mixture](weighted-evaluation.md#give-each-group-one-vote).
It matched explicit weights for [all 36 prediction files](weighted-evaluation.md#what-does-counting-groups-cost).

Switch to **Validation RMSE**. Ramps had the lowest
mean validation error on grouped Concrete, but both tree versions did
better on the test. On **Concrete · random**, ramps helped two seeds yet
raised mean test error from 5.70 to 6.17 MPa. Select **Seed 42** to see
why. Housing error also rose, from $46,756 to $46,967.

For **64 rows** on grouped Concrete, p95 rose from 21.94 to **29.46 µs**
with ramps. That was still below in-place XGBoost 3.4.1 at **39.67 µs**.
Peak serving RAM was **2.84 vs 6.31 MiB**. On random Concrete, median
batch p95 was higher for ramps than for either tree version. These 18 new fits
used known tests. [Compare all seeds, fit costs and paired timings](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/combined-scores.md).

## How many frauds can reviewers catch?

On **IEEE-CIS**, the last 118,108 transactions contain 4,064 frauds.
Reviewing the highest-scoring 1% gives a team **1,181 reviews**. Adding
history improved TabRivet’s ROC-AUC on all three seeds, yet **caught
fewer frauds on every seed**. The average fell from 942 to 914. With
history, XGBoost found **1,015** and ridge found **950**. Ridge had the
lowest ROC-AUC of the three.

<div class="tr-response" data-bench-ieee role="group" aria-label="IEEE-CIS transaction history and fraud reviews" hidden>
<template><!--
{{#include ../design/bench-ieee.json}}
--></template>
</div>

**Current row** uses daily and weekly cycles, amount features and log
scales for skewed values. **With history** adds counts, time gaps and
changes in amount for recurring patterns such as card code plus address.
These keys can represent many customers. [Rust’s `PriorEvents`](features.md#use-only-earlier-events)
reads strictly earlier inputs, including during the test period. It
excludes labels and all transactions in the same second. This simulates
online arrivals. The 1% queue is ranked after the test period ends.

Across three seeds, the original network scored **0.83694** ROC-AUC.
Current row raised it to **0.86386**, and history to **0.86832**. The
gap to matched trees shrank from 0.04878 to 0.02128. Trees still led at
**0.88960**. This follow-up used the same known test as the one-seed screen.

For 64 encoded rows with history, TabRivet took **37.19 µs** at p95
versus **124.21 µs** for in-place XGBoost. Serving peaked at **2.95 vs
8.66 MiB**. Budget separately for history: the Rust pass over 590,540
transactions took **0.187 s** and peaked at **123.66 MiB**.
[See all three input sets, per-seed results and costs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/ieee-scores.md).

## Which orders will arrive late?

On **Olist**, a team can review 96 of 9,695 purchases. With route
details, TabRivet flagged **13.3 late orders** on average, up from **5.3**
with the original inputs. Ridge caught **14**. Switch from **Late orders
found** to **Average precision** (AP) to see how the ranking changes
when you consider the whole list.

<div class="tr-response" data-bench-olist role="group" aria-label="Olist late deliveries at purchase" hidden>
<template><!--
{{#include ../design/bench-olist.json}}
--></template>
</div>

**Route** uses the first seller’s state, the customer’s state, weekdays
until the promised date and order details such as freight share. TabRivet
AP rose from **0.04651 to 0.06423** across three seeds. It beat XGBoost
on those inputs (0.04903) every time. XGBoost with the original inputs
still led at **0.07244**. TabRivet’s log loss got worse, from 0.22790
to 0.23553. Always predicting “on time” already gets 94.74% accuracy.

**Prior deliveries** adds the number and mean duration of earlier
deliveries, plus the difference between the promise and that mean.
Rust [records a delivery only when it arrives](features.md#use-only-earlier-events).
History stops before validation. Adding it lowered TabRivet AP to
**0.05637** and reduced the number of late orders found on every seed.

**The validation cutoff missed 131 of 165 late deliveries.** For an
order to count, it had to arrive before the next window. That left
34 late orders out of 8,271 (0.41%) for checkpoint selection. Even
after all 9,801 observed deliveries in that window arrived, only 1.68%
were late, compared with 5.26% in test. We kept the original split and
used the later arrivals only to check the cutoff. This comparison
reuses a known test period.

[Compare how often on-time and late labels were visible](time-folds.md#which-labels-are-missing).
The Rust `audit-labels` command scanned all 99,441 purchases in a median
**10.005 ms** at **3.812 MiB** peak RSS across five processes.

With Route, the 64-row p95 was **46.06 µs** for optimized TabRivet and
**187.98 µs** for in-place XGBoost. Serving peaked at **2.82 vs 7.85 MiB**.
These calls start with encoded rows. Building the delivery history was
a separate pass: **0.156 s** and **2.80 MiB** for 167,666 events.
[See the cutoff counts, per-seed scores, seller coverage and timings](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/olist-scores.md).

## What if we wait four weeks?

**XGBoost gained the most.** On the same 9,695 test purchases,
its average precision with Original inputs rose from 0.07244 to
**0.10982**. TabRivet improved from 0.04651 to 0.05644 on Original
and from 0.06423 to **0.06665** on Route. Route TabRivet beat Route
XGBoost (0.06233) on all three seeds, but its log loss rose from
0.23553 to 0.24649.

Switch to **Late orders found**. In the four-week comparison, Route
TabRivet caught **13.3** late deliveries per 96 reviews on average,
ahead of Original XGBoost at **12.7**. That’s the same number TabRivet
found before. The earlier Route ridge model caught 14.

<div class="tr-response" data-bench-wait role="group" aria-label="Olist purchase schedules and four-week observation periods" hidden>
<template><!--
{{#include ../design/bench-olist-wait.json}}
--></template>
</div>

**Which part did waiting change?** We moved validation purchases four
weeks earlier, ending on 20 June. That window already had **439** visible
late deliveries when purchases closed. Waiting until 18 July revealed
**66 more**, bringing coverage from **82.36% to 94.75%** of the same
533 late deliveries. The original window had only 34 visible late orders.

We also stopped taking training purchases four weeks before validation.
Fit size fell from 74,850 to 63,661. The models saw different dates and
fewer recent orders, so the score changes cannot tell us what waiting
alone would do. We kept this separate from the original benchmark.

**Compare timings within the four-week run.** On Route, 64-row p95
was 226.90 µs for TabRivet and 433.58 µs for in-place XGBoost. Peak RSS
was 2.84 and 6.40 MiB. The host was busy. Switch to **Seed 123**:
XGBoost had the lower batch p95 on that pair.
[See the schedule, checkpoint choices and all 14 fits](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/olist-wait-scores.md).

### Which labels changed the winner?

**Extra training labels reversed the Route result on every seed.**
We held the earlier purchase dates fixed and ran 42 more fits. Compare
**At close** (count arrivals only until each purchase window closes)
with **Fit only** (allow four extra weeks for training outcomes).
TabRivet AP barely moved, from 0.06679 to 0.06665. XGBoost went from
0.08480 to 0.06230. That drop put TabRivet ahead.

<div class="tr-response" data-bench-cutoffs role="group" aria-label="Olist arrival cutoffs with purchase dates fixed" hidden>
<template><!--
{{#include ../design/bench-olist-controls.json}}
--></template>
</div>

**Validation only** allows four extra weeks for checkpoint selection.
**Both** allows them for training and selection. The extra 2,026 validation
labels included 66 late deliveries. They left all six Route TabRivet
checkpoint choices and test predictions unchanged.

Switch to **Original**. XGBoost already reached **0.13118** at close,
before either wait. Waiting for both sets of labels lowered it to
**0.10982**. The earlier gain over 0.07244 therefore cannot be credited
to waiting. The purchase dates and which orders we set aside mattered.
[Inspect all 56 fits and the paired changes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/olist-controls-scores.md).

### Do ramps help on Olist?

**TabRivet lost average precision on all six comparisons.** We kept
both four-week waits and the same 9,695 test orders. We replaced each
standardized number with up to 16 [linear ramps](piecewise.md), fitted
on training orders alone. All three engines received the same inputs.
TabRivet AP fell from 0.05644 to 0.05182 on Original and from 0.06665 to
0.05616 on Route. XGBoost with Original scalar inputs still led at 0.10982.

<div class="tr-response" data-bench-ramps role="group" aria-label="Olist scalar inputs versus numeric ramps with both waits fixed" hidden>
<template><!--
{{#include ../design/bench-olist-ramps.json}}
--></template>
</div>

Switch to **Late orders found**. With ramps on Route, ridge found **16**
late orders in 96 reviews, ahead of TabRivet (11 on average) and
XGBoost (6). Ridge used one deterministic fit. The best model for
this small queue differs from the one with the highest AP.

**What did the ramps miss?** The shortest training promise was eight
days. On test, **1,260 orders** promised three to seven days. The ramps
encode every one of those promises like eight days. No validation order
fell outside the training range. On Route, 2,628 values fell outside
the range across 1,367 test orders. You can [check for clipping](piecewise.md#check-for-clipping)
without labels. This observation alone cannot explain the AP drop.

**Only ramp models share these timings.** On Route, TabRivet and
in-place XGBoost had single-row p95 of **0.584 and 6.083 µs**, 64-row
p95 of **30.250 and 48.563 µs**, and peak serving RAM of **2.91 and
6.39 MiB**. Rust used less RAM and had lower p95 on each seed, but
XGBoost trained faster (1.28 vs 2.46 s). The requests used encoded
rows. The earlier scalar run had a different host load.
[Read the scores, fitted widths and costs for all 14 new fits](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/olist-ramps-scores.md).

## Scores by split

These **34 splits** come from **28 sources**. We ran 196 fits, then 31
exploratory fits. The grouped Concrete split, Energy targets and ESC folds
reuse data. Validation selects the earliest lowest log loss or RMSE.
Each selected checkpoint gets a test score; the mean includes every seed.
The linear control is deterministic. A dash means the recipe wasn't run.

On the **12 original exports**, the original TabRivet recipe had the best
mean primary score on five, XGBoost on four and scikit-learn on three.
Some differences were small: on Fashion-MNIST, TabRivet averaged 88.53%
accuracy versus 88.50% for trees but won only one of the three seed pairs.
XGBoost also had lower log loss (0.314 versus 0.339).

Across **all 34 splits**, XGBoost led on 20, TabRivet on nine and
scikit-learn on five. The count includes all five ESC-50 folds, where
trees led every time. On IEEE-CIS transaction fraud, the gap was 0.84669
versus 0.88695 ROC-AUC in favor of trees with seed 42.
[Compare all three seeds and the effect of history](#how-many-frauds-can-reviewers-catch).

AP is average precision, sensitive to the fraction of positives. ROC-AUC
measures ranking across positive–negative pairs. Macro-F1 gives each class
equal weight. For regression, MAE is the average absolute miss and RMSE
penalizes large misses more. Rossmann RMSPE is relative to positive sales;
Porto Seguro uses Gini = 2 × ROC-AUC − 1. [More metric definitions](metrics.md).

{{#include ../design/bench-atlas.md}}

## When does ridge win?

The [Rust ridge classifier](features.md#classify-with-ridge) chose the
same class as scikit-learn’s Float64 solver on all 16,604 test rows
across four tasks. It beat the scalar network and XGBoost on Cancer
and HAR. XGBoost led on Bank and ECG5000. Both ridge models missed
all 22 examples of the last ECG class, which had just one training row.

On HAR, Rust reached **0.96850 macro-F1**. Its median training peak was
**52.66 MiB** versus 370.86 MiB for scikit-learn, but fitting took
**28.38 seconds** versus 15.35. These are separate [follow-up fits](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/ridge/classification-scores.md)
on the original splits. The interactive chart shows the original controls.

## What the split can hide

* **Identity and time.** The twelve prepared exports contain 1,199,793
  records and 255,611 test rows. No source ID crossed the outer boundary.
  Validation uses 15% of training, stratified where appropriate. Fraud
  keeps timestamp ties together. HAR holds out entire participants.
  Concrete groups by seven ingredients without age for validation and for
  the separate mixture test. The raw editions also use supplied folds,
  scaffold groups or temporal boundaries where available.
* **Unseen movies.** MovieLens 100K keeps 68,000 ratings for fitting,
  12,000 for validation and all 20,000 official `u1.test` ratings.
  Every test viewer appears in training, but **36 ratings** refer to
  unseen movies. A [rating model](ranking.md#predict-a-star-rating)
  with [24 factors](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/ratings/scores.md)
  averaged 0.94383 RMSE versus 0.95510 for the scalar network, 0.96206
  for ridge and 1.06074 for XGBoost. On those 36 ratings, the
  [personal genre fallback](ranking.md#rate-a-movie-with-no-history)
  lowered RMSE from 1.25213 to 1.17290. Across the whole test that
  moved RMSE only to 0.94365. This measures rating error on movies
  people chose to rate, not retrieval from a catalogue.
* **Variation across people.** On HAR the network averaged 0.93649
  macro-F1 across nine held-out participants, ranging from 0.8239 to
  0.9903 across participants and seeds. On Adult, the seed-42 model's
  error was 11.11% for the 135 records in the source's “Other” race
  category. Its 95% Wilson interval spans 6.85%–17.52%.
  [See all subgroup counts and intervals](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/scores.md#who-was-scored).
* **Class imbalance.** Fraud has 36 validation and just 75 positive test
  cases out of 56,962. Calling every test case negative already gets
  99.87% accuracy. Native AP was 0.81504 versus 0.79934 for trees, while
  trees had lower log loss. On [Olist](#which-orders-will-arrive-late), a delivery had to finish before the
  next boundary to enter fit or validation. That removed 3,654 orders
  beyond the 2,971 unobserved outcomes. Only 34 validation orders were
  late. Native AP of 0.04624 fell below the 5.26% test prevalence.
* **Repeated inputs.** Removing 215 blank posts from the official
  Newsgroups test raised native macro-F1 from 0.67768 to 0.69488.
  Removing 123 previously seen IMDb reviews changed accuracy from
  0.88588 to 0.88550. The main scores keep them. On RelBench churn,
  344,026 of 351,885 test rows matched at least one earlier four-feature
  vector. The 0.00038 AUC gap over trees rests on one seed.
* **Representation.** The five ESC-50 folds average 0.3345 ± 0.0239
  accuracy for TabRivet, 0.3910 ± 0.0271 for trees and 0.2570 ± 0.0163
  for ridge. Four recording IDs cross official folds. These are clip
  scores on spectral summaries. CIFAR uses pooled pixels; Arxiv uses
  supplied paper vectors without edges. No specialist encoders were fit.

## Did an upgrade change the predictions?

We replayed **105 saved native models** on `7ed8b30` and `5e70b7e`.
Dense CSV outputs matched byte for byte at batch size 512. Sparse text
outputs also matched exactly. Raw and encoded predictions agreed, as did
the serving probes. For **84 tree models**, Python `inplace_predict` on
XGBoost 3.2.0 and 3.4.1 reproduced the Rust worker's scores exactly.
These checks exercise the same saved models across runtimes. They don't
establish that two versions train identically.

After accepting the new 64-unit loop, we also replayed every retained
model of that width, including dense HIGGS. All **1,633,495 predictions
across 83 models** matched the earlier score files byte for byte.
[See which models were available](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks/bench_atlas/width64#post-decision-compatibility-check).

**† One numerical exception.** A Forest Cover ridge margin differed by
0.00000225 between single-row and batch prediction, outside the original
tolerance. Repeating one row with the same float32 coefficients reproduced
the difference in NumPy. No class changed. The timing stays visible with
a flag. [Reproduce the discrepancy](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks/bench_atlas#discrepancies-and-failed-attempts).

### What if you train again?

**The tree version changes the Concrete comparison.** On the random
split, TabRivet Ramps 32 scored **5.65 MPa** RMSE. XGBoost 3.4.1 scored
**5.94**, but 3.2.0 scored **5.61**. Choose **Seed 123** to see why the
network lost on mean error against 3.2.0 despite winning two seed pairs.
Both tree versions beat it on mean error for unseen mixtures.

<div class="tr-response" data-bench-refit role="group" aria-label="Test scores after retraining across versions" hidden>
<template><!--
{{#include ../design/bench-refit.json}}
--></template>
</div>

We trained **184 models from scratch** on the 16 splits with complete
local inputs. Both Rust revisions (`5e70b7e` and `6da4a14`) matched all
61 reference fits from `7ed8b30`: every validation loss, selected model
and test score. The 16 scikit-learn fits also matched across 1.7.2 and
1.8.0. The chart shows those shared scores once.

All **46 XGBoost refits** differed from the first validation round.
Across seeds, **7,525 of 209,444** class decisions changed. On IMDb
alone, 3,604 decisions changed even though mean accuracy moved by just
0.04 percentage points. Loading the same saved trees still gave identical
predictions in both versions.

**A seed doesn’t freeze the sample.** With seed 42 and 90% row sampling,
one tree used 617 of 696 Concrete training rows in 3.2.0 and 631 in
3.4.1. With both row and column sampling off, all five validation rounds
in a short diagnostic matched on every seed. Record the library version
alongside the seed and keep the checkpoint if you need the same answers.
[Reproduce the three-row example and compare fit costs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/refit-scores.md).

## Beyond the three-engine table

The [50-entry inventory](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/scores.md#catalogue-coverage)
has **44 full-data evaluations**: 36 with a native fit, search or inference
step and eight reference-only. The other six entries below have no model score.

| Native study | Result | What limits the comparison? |
|---|---|---|
| [HIGGS](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks/atlas_higgs) | ROC-AUC 0.76467 for the online classifier, 0.80633 for trees and 0.80877 for sklearn MLP | 11 million rows, one seed, unequal training budgets. The MLP was fastest in the original pilot. |
| [Amazon All Beauty](inverted-cosine.md) | NDCG@10 0.00713 → 0.00839 | 91.2% of requests used the popularity fallback. |
| [RetailRocket](inverted-cosine.md) | Recall@20 0.01182 → 0.19244 | Most purchased targets had previous interactions. |
| [OTTO](repeats.md#fill-empty-slots-without-dropping-recent-items) | Weighted Recall@20 0.86655 for recent items, 0.85963 with reserved popularity slots, 0.86705 filling only vacancies | Last event per session, 97.24% of order targets previously seen in that session. |
| [SciFact](story-search.md) | BM25 NDCG@10 0.66168 | All 300 top-100 lists matched an independent scorer. |
| [SIFT1M and GloVe](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks/atlas_vectors) | Recall@10 0.99935 and 0.99999 | Exhaustive search, 10,000 queries each. Cutoff ties still count as misses. |
| [RCV1-v2](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/atlas_stream/native.md) | Micro-F1 0.47279 | SciPy fit the centroids. Rust matched all 80,470,295 decisions, including two inactive topics. |

**Recommendation follow-ups.** On OTTO, [likely next products](repeats.md#try-likely-next-products)
raised weighted Recall@20 to 0.90018. With a global time cutoff on
[RetailRocket](repeats.md#does-the-rule-work-across-visits), the same
rule reached 0.24729 Recall@20. For cosine, [separate searches from
popularity fallbacks](inverted-cosine.md#skip-products-that-cannot-score-above-zero)
when estimating serving costs.

**HIGGS input layout.** Almost all 28 inputs are nonzero. In [four alternating pairs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/atlas_higgs/layout-scores.md),
[dense rows](features.md#train-directly-on-dense-rows) reduced the online
classifier’s median peak from **2,411.53 to 1,338.09 MiB**. All 994
parameters and 500,000 test probabilities matched. Fit time barely
changed: 14.91 versus 14.90 seconds. These peaks cover the Rust worker
alone. The driver and reference engines use additional memory.

**HIGGS training budget.** We also tried a [different network](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/atlas_higgs/dense.yaml)
on the same split. It reached **0.84156 ROC-AUC and 75.76% accuracy**.
The Rust trainer streamed 10 million rows four times in 160.68 seconds,
peaking at 14.22 MiB. Preparing the CSVs in Python took another 255.03
seconds and used separate memory. Warm p95 was 1.50 µs for one prepared
row and 85.21 µs for 64. This exploratory run used a known test, a
different optimizer and more passes than the original neural models.

For the **reference-only** results, see [anomaly detection, survival,
clustering and online classification](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks/atlas_special),
[Criteo Uplift](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks/atlas_stream)
and [M5 forecasting](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks/atlas_temporal).

**Parser checks only:** one Click Logs shard, Camelyon17 metadata, the
Speech Commands test archive, COCO validation annotations and one MVTec
image/mask pair. MSLR-WEB10K was missing. [Inspect sample counts and RAM](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/samples.json).
