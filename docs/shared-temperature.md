# Calibrate the average prediction

The model read a handwritten **5** as a **9**. After calibration it was
even more certain. How could the same method improve the average score
on **1,797 digits**?

<img class="tr-cover" src="assets/prism.webp" width="1200" height="400" alt="A wren watches three beams meet in a prism and illuminate a single handwritten eight.">

Three [members of one network](ensemble.md#what-is-shared) each give ten
probabilities. **Raw** averages them, digit by digit. **Scaled** adjusts
that average using one number, the **temperature** (T). The adjustment
keeps the order of all ten guesses. It changes how much probability each
one gets.

## Try the same guess twice

Keep seed **42** and choose **Fitted**. Watch the probability of **5**,
the true digit. Then choose **Same guess, correct**. Compare the two
changes in **row log loss ↓**. Lower is better.

<div class="tr-response" data-digit-temperature role="group" aria-label="Adjust confidence for handwritten digits and compare the first guess with the true digit" hidden>
<template><!--
{{#include ../design/shared-temperature-digits.json}}
--></template>
</div>

- **Row 6** is a 5. Its probability shrinks from **0.001607% to
  0.001018%**. The penalty rises from **11.038 to 11.495**.
- **Row 10** really is a 9. It already had **99.999888%** probability.
  Sharpening saves only about **0.0000005** in loss.

The penalty is `−ln(probability of the true digit)`. A tiny probability
can make one mistake costly. Here **T = 0.96022** makes a strong favorite
even stronger. Switch to seed **7**. Its **T = 1.28414** softens the
first guess, reducing the penalty on its first mistake from **9.914 to
7.921**. The guess is still wrong.

### Can the first two guesses both gain probability?

Choose seed **42**, test **Row 679** and **Fitted**. It’s another 5,
this time mistaken for a 4. Switch between **1 · original** and
**Fitted**. Which bar gets shorter?

| Row 679 | Raw | Scaled |
| --- | ---: | ---: |
| 4 · first guess | 44.04% | 44.42% |
| 5 · true digit | 41.12% | 41.36% |
| Other eight together | 14.84% | 14.22% |

The 4 pulls further ahead, but **both** gain probability at the expense
of the other eight. The penalty for missing the 5 **falls** from
**0.889 to 0.883**. This happened on just **3 of 60** mistakes.
Now try seed **7** on the **same row**. Its first guess is 0.
Softening gives more probability to the other eight, so both 0 and 5
lose probability.

<details>
<summary>All 17 examples · original → fitted</summary>

For each seed, take its first wrong prediction in test file order, then
the first correct prediction of that same digit. The remaining rows
include **every** mistake where the first guess and the true digit
both gained probability (seed 42) or both lost it (seeds 7 and 123).
Count rows from one, excluding the header. The 8 × 8 images show the
64 ink counts in the
[original data](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#handwritten-digits).

{{#include ../design/shared-temperature-digits.md}}

Only **Fitted** and **1 · original** use the saved predictions. The other
settings illustrate the same formula on this row. For every class, take
`p^(1/T)` and divide by the sum of those values over all ten classes.
A zero stays zero. Log loss uses a floor of `1e-15`.

</details>

```sh
cargo notebooks prism
```

[Prism · lesson 43](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/prism.ipynb)
fits the seed 42 model and saves a reusable `shared.yaml` and
`temperature.json`. Open `digit.svg` for all ten probabilities on
row 679. **Which digit gave up the most?** In step 6, change `example`
to `404` or `1606` and rerun just that cell. Find the same row in
`penalties.csv` to check its rank and log loss. You can also
[replay the saved model from the CLI](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/README.md#prism-replay).

{{#include ../design/lesson-costs.md:prism}}

## Does the gain carry over?

The three seeds start training with different weights. We fit a
temperature for each model using **405 calibration digits**. All three
calibration losses fell. On test digits from **13 different writers**,
only **two** fell. Their gains outweighed the loss on seed 42.

<div class="tr-figures">
<img src="assets/benchmark-temperature-digits-loss.svg" alt="Digits test log loss, lower is better. Seed 42 worsened. Seeds 7 and 123 improved. The mean fell from 0.13435 to 0.12773.">
<img src="assets/benchmark-temperature-spam-loss.svg" alt="Spambase test log loss, lower is better. All three seeds improved. The mean fell from 0.19836 to 0.19562.">
</div>

Each chart starts at zero and has its own scale. Compare the numbers
within a dataset. On the **same test rows** for each seed:

| Three-seed mean | Log loss ↓ | Brier ↓ | Accuracy ↑ | Calibration error ↓ |
| --- | ---: | ---: | ---: | ---: |
| Digits | 0.134352 → 0.127732 | 0.054714 → 0.054398 | 96.42% both | 1.277% → 1.140% |
| Spambase | 0.198359 → 0.195615 | 0.057541 → 0.057153 | 92.28% both | 2.020% → 1.577% |

**Try seed 42 on Digits.** Switch **Score on** between **Calibration**
and **Test**. Then compare **Log loss** with **ECE** on Test. The
average confidence in ten bands moved closer to accuracy overall,
even as the penalty for confident mistakes grew.

<div class="tr-response" data-temperature-quality role="group" aria-label="Compare original probabilities, native temperature scaling and scikit-learn for each seed and split" hidden>
<template><!--
{{#include ../design/shared-temperature-quality.json}}
--></template>
</div>

The [rule we chose before training](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/shared-temperature-protocol.md#decision-and-costs)
required at least a **1%** reduction in mean test log loss, improvement
for at least two seeds, no increase in mean Brier score and identical
native rankings. **Digits passed with 4.93%** and **Spambase with
1.38%**. Seed 42 was the planned serving example. Its Digits loss
**rose 2.29%**. The three-seed result describes the method, not a
guarantee for one saved model.

<details>
<summary>Which predictions changed the loss?</summary>

Sum the penalties on correct guesses and divide by **all** test rows.
Do the same for mistakes. These two contributions add up to the mean
log loss, apart from rounding.

{{#include ../design/shared-temperature-parts.md}}

On Digits seed 42, the **1,737 correct** guesses saved about **0.00091**
in mean loss. The **60 mistakes** cost an extra **0.00400**. On seed 7,
softening cost **0.00730** on correct guesses but saved **0.02174**
on mistakes.

</details>

<details>
<summary>All test and calibration scores</summary>

**Test.** The [Brier score](metrics.md#class-labels-and-probabilities)
measures squared error in the probability of spam, or the sum of squared
errors over ten digits. **ECE** is the average absolute gap between
confidence and accuracy across ten equal-width bands, weighted by row
count. Both are better when smaller.

<div class="tr-figures">
<img src="assets/benchmark-temperature-digits-brier.svg" alt="Digits test Brier score, lower is better. Seed 42 rose from 0.05344 to 0.05366. The mean fell from 0.05471 to 0.05440.">
<img src="assets/benchmark-temperature-spam-brier.svg" alt="Spambase test Brier score, lower is better. The mean fell from 0.05754 to 0.05715.">
</div>

{{#include ../design/shared-temperature-test.md}}

**Calibration.** These are the rows used to fit T. The fit minimizes
log loss. Other scores can worsen on those very rows.

{{#include ../design/shared-temperature-calibration.md}}

</details>

## Compare with scikit-learn

We gave [scikit-learn 1.8.0](https://scikit-learn.org/1.8/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)
the exact Raw probabilities from each model and let it fit its own
temperature. The largest difference in any **test probability** was
**0.000000141**. This checks two calibrators on the same predictions.
Only TabRivet trained networks and ran the timing study.

<details>
<summary>Temperatures, probability differences and precise test losses</summary>

`CalibratedClassifierCV(method="temperature")` wraps a frozen estimator.
It reconstructs the binary complement, takes `ln(p + 1e-12)` and searches
log inverse temperature from −10 to 10. TabRivet uses both probabilities
directly and limits T to **0.25–4**. Max Δp is the largest absolute
difference across all rows and classes in the named split.

{{#include ../design/shared-temperature-reference.md}}

</details>

## Time a prediction

Scaling one Spambase message raised **p99 latency** by **1.214 µs**
in the median paired comparison. That’s **13.37%** of the Raw median,
over our **5%** limit. At batch size **32** the increase was **2.12%**.
If you serve one message at a time, check that cost against your
response-time budget.

A later CPU build [reuses temporary memory](shared-scratch.md) across
members. The timings below compare Raw and Scaled on the earlier build.

<div class="tr-response" data-temperature-serving role="group" aria-label="Compare Raw and Scaled prediction costs by dataset, batch size and paired round" hidden>
<template><!--
{{#include ../design/shared-temperature-serving.json}}
--></template>
</div>

**Why isn’t 9.735 − 9.082 the change?** The bars show the two medians.
To compare runs close together in time, subtract Raw from Scaled in
each round, then take the median of those **six differences**. Try
rounds 2 and 4. Their differences point in opposite directions.

<div class="tr-figures">
<img src="assets/benchmark-temperature-one.svg" alt="One-row batch p99 in microseconds, lower is better. Spambase 9.082 to 9.735, Digits 36.366 to 36.511.">
<img src="assets/benchmark-temperature-many.svg" alt="Batch size 32 p99 in microseconds, lower is better. Spambase 251.106 to 252.764, Digits 781.652 to 750.051.">
</div>

Across the four workloads, paired throughput fell **0.66–2.55%**.
Median peak RAM stayed near **17 MiB**. None crossed the **5%** throughput
loss or **1 MiB** paired peak increase limits.

<details>
<summary>Throughput, peak RAM and all 28 cost comparisons</summary>

Each process loaded the seed 42 model on one CPU thread and read the
**selection** file 32 times. One pair warmed the machine before the six
measured pairs. Order alternated, Raw first in odd rounds.

- **Batch p99 ↓**: 99% of timed batches finished within this time,
  from encoded inputs through decoded predictions. A final short batch
  counts once. Compare the same batch sizes.
- **Rows/s ↑** includes reading and encoding the CSV. **Load ↓** includes
  reading the temperature JSON for Scaled.
- **Wall time ↓** and **peak RAM ↓** cover a whole process through exit.
  These are medians on one Ubuntu runner. Each figure has its own scale.

<div class="tr-figures">
<img src="assets/benchmark-temperature-rate.svg" alt="Rows per second, higher is better. With batches of 32, Spambase fell from 190,356 to 185,297 and Digits from 64,197 to 63,717.">
<img src="assets/benchmark-temperature-peak.svg" alt="Process peak RAM in MiB, lower is better. With batches of 32, Spambase used 17.102 and 17.168. Digits used 17.248 and 17.195.">
</div>

{{#include ../design/shared-temperature-serving.md}}

</details>

## Fit one temperature

Keep four sets of rows. Train the shared weights on the first, choose
an epoch on the second, fit T on the third and evaluate once on the
fourth. The [Banknote example](classification.md#adjust-a-shared-classifier)
shows how to do this in Rust and from the CLI. Add `--temperature` to
`predict`, `evaluate` or `benchmark` to use the saved adjustment.

| UCI data | Train | Choose epoch | Fit T | Test |
| --- | ---: | ---: | ---: | ---: |
| [Digits](https://doi.org/10.24432/C50P49) | 3,054 | 364 | 405 | 1,797 |
| [Spambase](https://doi.org/10.24432/C53G6X) | 2,871 | 425 | 450 | 855 |

We split each original validation file by hashing **only the inputs**.
All six models and temperatures were fixed before scoring the test
files. The [earlier comparison with three independent models](shared-ensemble.md)
used the full validation files for selection. It answers a different
question about storage.

<details>
<summary>Training, calibration and saved bytes for all six models</summary>

Each row records one training process and one calibration process.
**Epoch / run** is the chosen epoch and the number completed. **Train**
and **Fit wall** include startup. **Fit T** is the operation inside
the calibration process. Each peak is for the process to its left.

{{#include ../design/shared-temperature-fits.md}}

The calibration pass cached one label byte and eight bytes per class
per row: **7,650 bytes** for Spambase and **32,805** for Digits.
Neither used a temporary file. At serving time keep the model and its
**359–360 byte** JSON file.

</details>

Replay the published study from the [checkout](install.md):

```sh
cargo xtask shared-temperature --archive
cargo xtask shared-temperature --archive --json > comparison.json
```

[Reproduce the measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#calibrate-the-shared-mean)
· [Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/shared_temperature.rs)
· [Python comparison](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/shared-temperature.py)
