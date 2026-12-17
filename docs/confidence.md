# How sure is the first guess?

The model saw a **U** and gave **N** a 97.73% chance. We can make it
less certain about that mistake. But what happens to the 2,885 letters
it got right?

<img class="tr-cover" src="assets/confidence.webp" width="1200" height="400" alt="A printed U passes through a dial. The ranked suggestions are N, U and D.">

```sh
cargo notebooks confidence
```

This trains a classifier on [UCI Letter Recognition](https://doi.org/10.24432/C5ZP40)
and saves five charts and `comparison.csv`. Start with `before.svg` and
`after.svg` to compare confidence with accuracy. To see the three-seed
results without fitting anything, run `cargo xtask confidence --archive`.

For a model with several members, [adjust the average prediction](shared-temperature.md)
and compare the result with scikit-learn on exactly the same scores.

## Try a temperature

Pick **Fitted**, then slide toward **0.5**. Watch the probability of the true
letter and the penalty for missing it. **Row log loss ↓** is the negative
natural log of that probability. A smaller penalty is better.

<div class="tr-response" data-thermostat hidden>
<template><!--
{{#include ../design/letter-example.json}}
--></template>
</div>

On test row 12, the fitted temperature **T = 1.3825** moves N from
97.73% to 91.51% and U from **1.27% to 3.96%**. The penalty falls from
**4.364 to 3.228**. N still wins. On a correct first guess, taking
probability away from the winner would *raise* the penalty.

The network outputs 26 scores, called logits. Divide each by the same
positive T before converting to probabilities. **T = 1** keeps the
original values, **T > 1** softens them and **T < 1** sharpens them.
The class order stays fixed. All 26 classes count, including those
outside the [three-letter shortlist](classification.md#shortlist-three-letters).

## Where does T come from?

Use four separate sets of letters. Identical measurements stay together
in the [bundled split](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#recognize-a-letter).

| File | Rows | Decision |
| --- | ---: | --- |
| `train.csv` | 12,136 | Learn network weights from 16 shape measurements. |
| `validation.csv` | 1,891 | Keep the epoch with the lowest log loss. For seed 42 that was epoch 25. |
| `calibration.csv` | 2,963 | Freeze the weights. Find one T between 0.25 and 4 to minimize log loss. |
| `test.csv` | 3,010 | Compare both versions on the same unseen letters. |

With seed 42, **calibration** log loss fell from 0.16214 to 0.14971.
The separate **test** improvement was smaller: 0.13278 to 0.12882.
Both versions got **2,885 first guesses** and **2,995 top-three lists**
right. [Fit and reload a temperature in Rust or the CLI](classification.md#adjust-the-probabilities).

## Does 85% confidence mean 85% correct?

Start with seed **42** and the **80% to under 90%** band. Switch from
**Original** to **Scaled**. Compare the two bars, then check the count.

<div class="tr-response" data-reliability hidden>
<template><!--
{{#include ../design/letter-bands.json}}
--></template>
</div>

| Seed 42 · test | Correct | Mean confidence | Accuracy | Absolute gap ↓ |
| --- | ---: | ---: | ---: | ---: |
| Original | 77 / 105 | 85.33% | 73.33% | 11.99 points |
| Scaled | 151 / 173 | 85.86% | 87.28% | 1.43 points |

The band gained letters as confidence shifted. Its accuracy can go up
even though **no prediction changed class**. Gaps use unrounded values.
Try seed **7**: the absolute gap in this band grows, even as the overall
error falls.

**Expected calibration error (ECE) ↓** averages the absolute gaps in ten
equal-width bands, weighted by their row counts. Empty bands are omitted;
the last includes 100%. Seed 42’s overall gap fell from **1.356 to 0.980
percentage points**. A band with just two letters tells you very little
about the next hundred.

<details>
<summary>Read all eight bands after scaling · open the SVG</summary>

<figure class="tr-heatmap">
<a href="assets/letters-scaled.svg"><img src="assets/letters-scaled.svg" width="664" height="684" loading="lazy" alt="After scaling, 173 letters are in the 80% to under 90% band. Mean confidence is 85.86%, below accuracy of 87.28%. The lowest occupied band has only two letters. Overall calibration error is 0.980 percentage points."></a>
<figcaption>Seed 42 · T = 1.3825. The circle marks mean confidence, the diamond marks accuracy. A shorter gap is better.</figcaption>
</figure>

Compare with the [original diagram](assets/letters-reliability.svg).
Run `cargo playbook --only letters --test` for both SVGs, or
[plot your own classifier](classification.md#plot-reliability) with
`evaluate --reliability`.

</details>

## Does the improvement repeat?

Each pair uses the same fitted network and test rows. Only T changes.
**Log loss ↓** measures how much probability the correct answer got.
**Brier score ↓** sums squared probability errors over all 26 classes,
then averages over letters.

<div class="tr-figures">
<img src="assets/benchmark-confidence-loss.svg" alt="Test log loss before and after scaling, lower is better. Seed 42: 0.1328 to 0.1288. Seed 7: 0.1426 to 0.1417. Seed 123: 0.1532 to 0.1482.">
<img src="assets/benchmark-confidence-brier.svg" alt="Brier score before and after scaling, lower is better. Seed 42: 0.0622 to 0.0618. Seed 7: 0.0691 to 0.0693. Seed 123: 0.0718 to 0.0721.">
</div>

Test log loss and ECE fell for **all three seeds**. Mean log loss fell
**2.31%**, from 0.14286 to 0.13957. Brier score got slightly worse for
**two of three** seeds. Choose the metric that matters to your application
before looking at the test results.

The [Banknote Authentication](https://doi.org/10.24432/C55P57) classifier
went the other way: all three fits chose **T = 0.25**, the sharpest
allowed setting. Each already got **203/203** test notes right. That small
sample tells us little about the cost of a future confident mistake.

## Time and peak RAM

Fitting T once took **7.92 ms** and **8.50 MiB** peak RAM for 2,963
letters. The fitter reads the CSV once and reuses **105 bytes per
letter**: one label and 26 four-byte scores. When the cache passes
8 MiB it moves to a temporary file.

<div class="tr-figures">
<img src="assets/benchmark-confidence-fit.svg" alt="Temperature fit time in milliseconds, lower is better. Original 2,963 rows: 7.92. Replayed 94,816 rows: 258.61. Replayed 379,264 rows: 1,049.62.">
<img src="assets/benchmark-confidence-memory.svg" alt="Process peak RAM in MiB, lower is better. Original: 8.50. Replayed 94,816 rows: 18.30. Replayed 379,264 rows: 18.31.">
</div>

The two larger files repeat the calibration rows **32× and 128×** to
test memory use. The temporary file grew from **9,955,680 to 39,822,720
bytes** while peak RAM stayed near 18.3 MiB. The replays add no new
evidence about accuracy.

### Scoring a new row

<div class="tr-figures">
<img src="assets/benchmark-confidence-p99.svg" alt="One-row p99 in microseconds before and after scaling, lower is better. Banknote: 0.229 both ways. Letters: 2.687 to 2.583.">
<img src="assets/benchmark-confidence-ram.svg" alt="One-row peak RAM in MiB before and after scaling, lower is better. Banknote: 7.98 to 8.08. Letters: 8.23 to 8.34.">
</div>

On Letters, **p50 ↓** rose from 2.042 to 2.083 µs. **p99 ↓** fell in
only three of six paired rounds. The ranges overlap: 2.542–3.167 µs
before and 2.500–2.708 µs after. Peak RAM rose by about **0.10 MiB**.

<details>
<summary>Session 1 · Both batch sizes, throughput, RAM and the previous CLI</summary>

{{#include ../design/confidence-times.md}}

**Before** and **Scaled** use the same Rust CLI. **8e50259** is an earlier
unscaled build. Its ranked predictions matched Before byte for byte.
Percentiles time scoring a whole warm batch. Rows/s include reading
and preparing the CSV. Wall time and peak RAM cover the entire process.

</details>

### Did the timing repeat?

We refit all six networks, then repeated the comparison without the old
CLI. The models, temperatures, test metrics and rankings matched. The
latencies varied. At **32 letters per call**, median p99 went from
75.312 to 73.895 µs in the first session. In the repeat it **rose from
85.604 to 103.520 µs**, with slower scaled calls in five of six rounds.
Peak RAM in the repeat went from 8.30 to 8.52 MiB. Check the tail on
your own workload before setting a deadline.

<details>
<summary>Session 2 · Same inputs, alternating original and scaled</summary>

{{#include ../design/confidence-repeat.md}}

</details>

Apple M5 Pro · native Rust CPU · seed 42 · one scoring thread. Each
value is the median of six fresh processes, or three per synthetic
replay. Run `cargo xtask confidence` for a fresh study. See the
[measurement protocol and records](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#classifier-confidence).

### What does saving a diagram cost?

`evaluate --reliability` uses the same confidence bands as `--detailed`.
It adds an SVG write. On the 3,010 original test letters, median wall
time went from **29.02 to 36.85 ms** and peak RAM from **8.41 to
8.44 MiB**. In a second session these were **40.31 to 46.38 ms** and
**8.32 to 8.41 MiB**. Both runs produced the same 9,962-byte SVG.

<details>
<summary>Original and scaled reports · 120 timed CLI runs</summary>

{{#include ../design/reliability-times.md}}

**JSON** and **JSON + SVG** use the same release. **Previous JSON** is
the earlier `626c378` CLI. Each row reports medians of six processes.
Wall time includes startup, loading the model, evaluation, JSON output
and any file write. Compare rows within a session: in the second
session, even the scaled JSON-only run took 72.55 ms.

All versions returned identical reports for the same inputs and
temperature. [Repeat the diagram measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#reliability-diagrams).

</details>
