# What if 8 rings becomes 80?

Row 20 of the Abalone training table describes a shell with **8 rings**.
Give it an extra zero. Make the same mistake every 20 rows. How much
does the model change on the **same 453 validation shells**?

<img class="tr-cover" src="assets/robust.webp" width="1200" height="400" alt="Between a car and an abalone shell, one orange point sits far above a line of green points.">

```sh
cargo notebooks robust
```

The notebook changes a copy of **122 of 2,440 training labels**. With
those errors, switching from squared error to Huber loss cut validation
**RMSE ↓ from 4.32 to 2.09 rings**. On the original data, squared error
won. Check the source of suspicious labels before changing how you train.

## Compare the same validation rows

Switch **Training labels** to **Original**. Then go back to **5% altered**
and try each seed. Does Huber δ 0.25 beat mean squared error (MSE) every
time? Bar lengths use one scale per dataset and metric across both tables.

<div class="tr-response" data-robust hidden>
<template><!--
{{#include ../design/robust.json}}
--></template>
</div>

**Yes, on the altered shells.** For seeds 42, 7 and 123, RMSE fell by
**2.45, 2.54 and 1.72 rings** respectively. These are three starts on
one split. They tell us about training variation, not how results vary
across populations.

<div class="tr-figures">
<img src="assets/benchmark-robust-rings.svg" alt="Abalone validation RMSE ↓ in rings. Original labels: MSE wins at 1.991. Altered: Huber δ 0.25 gives 2.086, MSE 4.323 and XGBoost 5.337. All values follow.">
<img src="assets/benchmark-robust-mpg.svg" alt="Auto MPG validation RMSE ↓ in mpg. Original labels: MSE wins at 4.696. Altered: Huber δ 0.5 gives 4.092, MSE 9.291 and XGBoost 8.139. All values follow.">
</div>

**Try Auto MPG → 5% altered → MAE.** The lowest mean absolute error
comes from δ 1 (3.1600 mpg), just ahead of δ 0.5 (3.1755). Switch back to
**RMSE** and they swap places. RMSE gives large misses extra weight.
Choose the [metric](metrics.md#numbers-and-counts) before you compare.

<details>
<summary>All 20 comparisons · validation means and selected epochs</summary>

{{#include ../design/robust-scores.md}}

We averaged the scores of three individual models, in mpg or rings for
RMSE and MAE. **R² ↑** is unitless. A negative value means a model did
worse than predicting the validation mean. The last column shows the
best epoch per seed, or boosting round for XGBoost.

</details>

## How much can one mistake matter?

Imagine the prediction is one training standard deviation (SD) too high.
The slope of the squared error is **2**. With Huber δ 0.25 the slope is
**0.25**. Double the miss: the first slope doubles, the second stays put.
Move the slider to see where the two rules start behaving differently.

<div class="tr-response" data-slopes hidden></div>

The bars show how strongly **one prediction** affects the loss. For an
absolute standardized miss `x`, the slope magnitudes are `2x` for squared
error and `min(x, δ)` for [Huber](architecture.md). A miss in the other
direction reverses the sign. The optimizer combines many rows to update
the weights.

**What does 0.25 mean in rings?** Multiply it by the SD of the training
labels. The artificial mistakes increase that SD from 3.26 to 20.82 rings.
The same δ starts limiting the slope at **0.81 rings** on the original
data and **5.21 rings** on the altered copy. Huber limits the influence
of large misses during training. Large labels can still change the scale.
What if we use the [middle half of the labels](scaling.md) instead?

## Why did the cars improve?

On Auto MPG, the best altered result (4.09 mpg) even beat the best original
one (4.70 mpg). Check what happens with **no network at all**. Predict
the training mean for all 58 validation cars:

| Training labels | Training mean | Validation mean | Constant RMSE ↓ |
| --- | ---: | ---: | ---: |
| Original | 20.68 mpg | 29.39 mpg | 11.86 mpg |
| 14 altered | 30.42 mpg | 29.39 mpg | 8.11 mpg |

Training covers **1970–78**, validation **1979–80**. The newer cars
use less fuel per mile. The artificial errors happen to move the training
mean much closer to the newer cars’ mean. Even the constant improves.
On Abalone the same rule **worsens** constant RMSE from 3.12 to 5.36 rings.

This is a reason to check distribution changes, not evidence that label
errors help. The failures are artificial, always upward, and tied to file
order. We also used validation to choose epochs and losses. Estimating
future performance needs a separate, untouched evaluation.

## Run the comparison

```sh
cargo xtask robust --archive
cargo tabrivet tune examples/mpg/regression.yaml --grid examples/mpg/losses.yaml --run runs/mpg-losses
```

The first command checks the recorded results offline. The second trains
on **original** car labels with this [grid](tuning.md#compare-regression-losses):

```yaml
{{#include ../examples/mpg/losses.yaml}}
```

`null` selects MSE. Each loss gets the same three seeds, up to 40 epochs
and patience 8. The lowest **mean validation RMSE** wins. The selected
model uses the first declared seed, 42. The XGBoost reference uses
squared error with the same [fitted input columns](predict.md#export-and-reuse-network-inputs)
and labels. It does not enter the neural grid.

In [lesson 17](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/robust.ipynb),
open `limits.svg` for the change in scale and `scores.csv` for all 24
neural fits. Change `compare` in step 6 to `0.5` or `1.0` and rerun just
that cell. To try the cars, start a new output folder and set `dataset`
to `"mpg"` in step 1. Both experiments use [UCI data](recipes.md)
and leave the test and calibration rows out.
To [specify a cutoff in rings or mpg](scaling.md#hold-the-cutoff-at-one-ring),
set `fixed_cutoff = true` before fitting.

## Time and peak RAM

Each row below measures **one 12-fit neural grid** in a fresh CLI process.
Seconds include input checks, training, validation and writing checkpoints.
Peak RAM is the highest resident memory used by that process.

{{#include ../design/robust-grids.md}}

The next charts compare **one-row predictions** for the selected loss
and the tree reference. **p99 ↓** is the time within which 99% of warm
calls finished. Each bar is the median of three process results.

<div class="tr-figures">
<img src="assets/benchmark-robust-p99.svg" alt="Warm p99 latency ↓. On altered Abalone the selected network took 0.375 µs and XGBoost 5.291 µs. On altered cars the times were 0.334 and 5.250 µs.">
<img src="assets/benchmark-robust-ram.svg" alt="Peak inference RAM ↓. On altered Abalone the selected network used 2.75 MiB and XGBoost 6.08 MiB. On altered cars the peaks were 2.56 and 5.98 MiB.">
</div>

Both workers read the same encoded float32 values. TabRivet receives a
ready-made one-row matrix. XGBoost builds a `DMatrix` inside each call.
These numbers include that API difference. Huber only affects training:
small timing differences between networks do not show a faster loss at
prediction time.

<details>
<summary>All 20 response measurements · percentiles, throughput and RAM</summary>

{{#include ../design/robust-response.md}}

Each fresh process handled 50 warm-ups and 10,000 timed requests.
Percentiles use individual calls. **Rows/s ↑** uses the whole timed loop.
Peak RSS includes loading, input buffers and checking predictions.
One MiB is 1,048,576 bytes.

</details>

Apple M5 Pro · one CPU thread · macOS 26.4.1 · Rust 1.100.1 · XGBoost 3.4.1.
[Reproduce the run and inspect the raw records](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#regression-under-label-errors).
