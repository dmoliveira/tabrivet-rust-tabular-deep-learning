# How big is a large miss?

A model predicts **12 rings** for a shell with **10**. Is that a large
error? With the same Huber setting and the same training rows, one model
treats two rings as a small miss. The other already limits its influence.

<img class="tr-cover" src="assets/scaling.webp" width="1200" height="400" alt="A caliper measures an abalone shell. One orange dot sits well beyond five clustered green dots.">

The difference is **what counts as one unit**. On [Abalone](recipes.md)
we multiplied every twentieth training label by ten, as in
[lesson 17](robust.md). The standard deviation grew from **3.26 to
20.82 rings**. The middle half of the labels barely moved.

## Keep the loss fixed

Start with **5% altered** and **Huber δ 0.25**. The upper bars show
where the [slope stops growing](robust.md#how-much-can-one-mistake-matter).
The lower bars show the error on unchanged validation rows.
Toggle **Original** and **5% altered**. Then choose **Huber 1 ring**.
Can the lower bars move when the upper bars are equal?

<div class="tr-response" data-scaling hidden>
<template><!--
{{#include ../design/scaling.json}}
--></template>
</div>

On the altered shells, the two-ring miss is below the standard cutoff
of **5.206 rings** and above the robust cutoff of **0.741 rings**.
Robust scaling lowered validation RMSE ↓ for **all three seeds**, from
**2.086 to 2.017 rings** on average.

**Now choose MSE.** With squared error the direction reverses on all three
seeds: **4.323 → 5.090 rings**. Changing the scale changes the starting
predictions and the size of normalized errors. It cannot cap the slope
of squared error. If you suspect a data entry mistake, check the source
first.

## Where do the cutoffs come from?

Sort the training labels. The middle half starts at the first quartile
(Q1) and ends at the third (Q3). Its width is the interquartile range.

| Training rings | Mean | Standard deviation | Q1 | Median | Q3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 9.96 | 3.26 | 8 | 10 | 11 |
| 122 altered | 14.39 | 20.82 | 8 | 10 | 12 |

- **Standard:** subtract the mean, then divide by the standard deviation.
- **Robust:** subtract the median, then divide by `(Q3 − Q1) / 1.349`.
  The constant puts the scales on a similar footing for bell-shaped data.
  A zero interquartile range uses a divisor of one.

For the altered labels, the robust divisor is `(12 − 8) / 1.349 ≈ 2.965`.
Multiply by `0.25` for the cutoff in rings. To put the cutoff at **one
ring** instead, set `huber_cutoff: 1.0` under `training`. TabRivet divides
one by 2.965 to get δ ≈ 0.337. On the same labels with standard scaling
the calculation gives δ ≈ 0.048. [Try the one-ring grid](tuning.md#keep-the-cutoff-at-one-ring).

## Does the same choice work on cars?

<div class="tr-figures">
<img src="assets/benchmark-scaling-rings.svg" alt="Altered Abalone mean validation RMSE in rings, lower is better. At δ 0.25 standard scored 2.086 and robust 2.017. With MSE, standard 4.323 and robust 5.090.">
<img src="assets/benchmark-scaling-mpg.svg" alt="Altered Auto MPG mean validation RMSE in mpg, lower is better. At δ 0.5 standard scored 4.092 and robust 4.659. With MSE, standard 9.291 and robust 5.117.">
</div>

On **Auto MPG**, robust scaling helped MSE but hurt Huber δ 0.5.
Even after choosing a loss for each scale, the best standard model
(δ 0.5, **4.092 mpg**) edged out the best robust model (δ 1, **4.167
mpg**). The validation cars are newer and more efficient. Check
[what happened to a constant prediction](robust.md#why-did-the-cars-improve).

On the **original tables**, MSE won with either scale. Robust scaling
lowered its mean RMSE slightly: **1.991 → 1.983 rings** and **4.696 →
4.645 mpg**. These are validation comparisons on one split per dataset.
The three seeds measure variation between training runs.

<details>
<summary>Fixed δ · 36 mean validation scores over seeds 42, 7 and 123</summary>

{{#include ../design/scaling-scores.md}}

**RMSE ↓** and **MAE ↓** use the original units. **R² ↑** is unitless.
On altered Abalone with robust scaling, δ 0.25 and δ 1 both round to
2.0166 RMSE. Their means differ by less than 0.000004 rings. They
are practically tied on this metric; δ 0.25 also had lower MAE.

</details>

## Hold the cutoff at one ring

Choose **Huber 1 ring** in the [explorer](#keep-the-loss-fixed). Both
models now limit the slope at exactly the same size of miss. They still
start from different centers and divide the errors by different amounts.

- **Altered shells:** switching from standard to robust scaling lowered
  mean validation RMSE ↓ from **2.058 to 2.017 rings**. All three seeds
  improved. On the original shells the difference was less than 0.001.
- **Altered cars:** switch to **Auto MPG**. At a cutoff of one mpg, the
  same change raised RMSE from **4.657 to 5.050 mpg**. All three seeds
  favored standard scaling.

<div class="tr-figures">
<img src="assets/benchmark-cutoffs-rings.svg" alt="Altered Abalone validation RMSE ↓. Robust scaling gave lower error at all three fixed cutoffs. At half a ring, the means were 2.051 standard and 2.014 robust.">
<img src="assets/benchmark-cutoffs-mpg.svg" alt="Altered Auto MPG validation RMSE ↓. Standard scaling gave lower error at all three fixed cutoffs. At 2 mpg, the means were 4.532 standard and 5.066 robust.">
</div>

**Pick units before tuning.** If a one-ring error has the same meaning
in each batch of shells, use `huber_cutoff`. If a large miss means a
fraction of the training spread, use `huber_delta`. These grids cover
different ranges. For example, on the altered cars with standard scaling,
δ 0.5 means **22.32 mpg**, well outside the 0.5–2 mpg grid.

<details>
<summary>Fixed cutoffs · 36 mean validation scores over the same three seeds</summary>

{{#include ../design/cutoffs-scores.md}}

Cutoffs, RMSE ↓ and MAE ↓ are in rings or mpg. Higher R² ↑ is better.
Both sessions reproduced the same squared-error and tree predictions.

</details>

## Try both scales in Rust

```sh
cargo tabrivet tune examples/abalone/regression.yaml --grid examples/abalone/scaling.yaml --run runs/shell-scales
```

```yaml
{{#include ../examples/abalone/scaling.yaml}}
```

That trains six models on **original labels**. Compare
`leaderboard[].mean_score` in `runs/shell-scales/report.json`. The
winning recipe is `selected.yaml`. Leave `target_scaling` out of your
[base schema](config.md#choose-a-target-scale) for the standard default.

For a fixed cutoff, run the [one-ring example](tuning.md#keep-the-cutoff-at-one-ring).
To reproduce the label edits, run `cargo notebooks robust`. In the
[editable notebook](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/robust.ipynb),
set `fixed_cutoff = true` in step 1. Change `threshold` in step 3 to
preview δ without fitting. Train on both copies, then repeat in a fresh
folder with `scaling = TargetScaling::Robust`. Compare the `delta` and
`cutoff` columns for the same seed and loss in the two `scores.csv` files.

## Time and peak RAM

Each bar covers a fresh **12-fit grid**, including preflight, training,
validation and checkpoints. Each grid ran once, standard first. Early
stopping changed the number of epochs. Other work ran during the cutoff
session. Use these times to plan a run; they cannot tell us which scale
is faster. For preflight measurements without training,
see [large CSV scans](scale.md#fit-a-target-scale).

### Fixed δ

<div class="tr-figures">
<img src="assets/benchmark-scaling-time.svg" alt="Grid wall time, lower is better. The eight grids took 4.14 to 6.43 seconds each.">
<img src="assets/benchmark-scaling-ram.svg" alt="Grid peak resident memory, lower is better. The eight grids used 10.17 to 11.92 MiB each.">
</div>

{{#include ../design/scaling-grids.md}}

<details>
<summary>Fixed δ · one-row latency, throughput and peak RAM</summary>

{{#include ../design/scaling-response.md}}

</details>

### Fixed cutoffs

<div class="tr-figures">
<img src="assets/benchmark-cutoffs-time.svg" alt="Grid wall time ↓. The eight fixed-cutoff grids took 3.13 to 15.26 seconds each.">
<img src="assets/benchmark-cutoffs-ram.svg" alt="Peak process RAM ↓. The eight fixed-cutoff grids used 10.45 to 11.30 MiB each.">
</div>

{{#include ../design/cutoffs-grids.md}}

<details>
<summary>Fixed cutoffs · one-row latency, throughput and peak RAM</summary>

{{#include ../design/cutoffs-response.md}}

</details>

### Scoring one row

Both scales multiply by the divisor and add the center. For altered
Abalone with a one-ring cutoff, median peak RAM was **2.73 MiB** for
standard and **2.77 MiB** for robust. Their p99 latencies were **0.917**
and **0.916 µs**. The tree reference used **6.12 MiB** and took **20.292 µs**.

Each value is the median of three fresh processes, each with 50 warm-ups
and 10,000 timed requests. **p99 ↓** is the time within which 99% of
calls finished. **Rows/s ↑** uses the timed loop. **Peak MiB ↓** is the
process peak through exit. The tree worker builds a `DMatrix` per request;
TabRivet receives ready-made rows. The workers share the same encoded
input bytes. Timings vary across processes and sessions.

```sh
cargo xtask robust --scaling --archive
cargo xtask robust --cutoffs --archive
```

Each command checks 96 neural fits, 12 XGBoost references and 1,080,000 request
timings offline. The trees use raw targets, so both scales share one
reference per table and seed. Only the neural models enter the grid.
Training and validation use the same splits throughout; calibration and
test rows stay out of the comparison.

Apple M5 Pro · one CPU thread · macOS 26.4.1 · Rust 1.100.1 · XGBoost 3.4.1.
[Measurement protocol and raw records](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#paired-target-scales).
