# Where does the sound peak?

At one wind tunnel setting, the airfoil is loudest at **4,000 Hz**.
One network puts the peak a step too early. The other finds it, but
misses badly at low frequencies in a different run. What changed?

<img class="tr-cover" src="assets/airfoil.webp" width="1200" height="400" alt="A fan sends air over an airfoil in a wind tunnel. A microphone records the sound.">

## Follow a sweep

Hold the wind tunnel settings fixed and measure the sound at each
frequency. That series of readings is a **sweep**. The vertical axis
shows scaled sound pressure level in decibels (dB). Along the horizontal
axis, equal distances mean the same frequency ratio.

**Try sweep 15 · seed 42.** Step back one band from the measured
peak to **3,150 Hz**. Which prediction gets louder? Then switch to
**sweep 12** and compare the first band, **200 Hz**.

<div class="tr-response" data-airfoil hidden role="region" aria-label="Compare measured sound levels with two predictions at each frequency">
<template><!--
{{#include ../design/airfoil.json}}
--></template>
</div>
<div class="tr-air-static">
<img src="assets/benchmark-airfoil-sweep.svg" width="740" height="395" alt="Sweep 15, seed 42. The measured and logged curves peak at 4,000 Hz and the raw curve at 3,150 Hz. The table below gives all 13 bands.">
</div>

<details>
<summary>Sweep 15 · seed 42 · all measured and predicted values</summary>

```text
{{#include ../design/airfoil-sweep.txt}}
```

</details>

The raw network peaks at **3,150 Hz**. The logged one gets the peak
frequency right, though it predicts **134.53 dB** there instead of
**135.33 dB**. On sweep 12 at 200 Hz the measured level is **114.75 dB**.
Raw overshoots by **3.28 dB**, logged by **14.54 dB**. The error shown
for one band is prediction minus measurement. When several bands tie
for the highest level, the viewer shows the lowest frequency.

```sh
cargo notebooks airfoil
```

[Lesson 28](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/airfoil.ipynb)
fits both networks in **3.41 s · 7.06 MiB** in the [recorded lesson run](notebooks.md#time-and-memory).
Open `sweep.svg` or change `sweep` in step 5. You can explore all
21 validation sweeps without retraining.

Can [three fits of the logged recipe](ensemble.md#try-one-reading) help
on sweep 12? Try row 171 in lesson 33. Its absolute error falls from
14.54 to 12.49 dB. Compare the change on row 17.

Can the network learn a different slope at low and high frequencies?
In [lesson 32](piecewise.md), use the same sweeps to compare a single
frequency with five or nine inputs fitted from the training rows.

## Hold out whole wind tunnel settings

[Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C) has **1,503 rows**
from **106 settings**, with no missing values. Each setting fixes
angle of attack, chord length, air speed and displacement thickness.
The chord runs from the front to the back of the airfoil. Displacement
thickness describes how the slower air near the surface affects the flow.
We assume it is available **before** measuring the sound.

| Split | Rows | Settings | Bands per setting | Observed dB |
| --- | ---: | ---: | ---: | ---: |
| Train | 887 | 64 | 8–18 | 106.11–140.99 |
| Validation | 307 | 21 | 10–18 | 103.38–138.56 |
| Test | 309 | 21 | 8–19 | 104.20–139.23 |

A random row split could put a setting’s 3,150 Hz reading in training
and its 4,000 Hz reading in test. Instead we assign **all** its readings
to one split. This measures performance at new settings in the same
experiment. It tells us little about a new tunnel or airfoil family.

## Which five inputs?

Start with frequency `f` in Hz, angle in degrees, chord `c` in metres,
speed `v` in m/s and thickness `d` in metres. All four recipes keep the
angle and the dB target unchanged.

| Recipe | Frequency input | Other inputs besides angle |
| --- | --- | --- |
| Raw | `f` | `c`, `v`, `d` |
| Logged | `ln(f)` | `ln(c)`, `ln(v)`, `ln(d/c)` |
| Scaled | `b = ln(f × d / v)` | Same as Logged |
| Curve | `b` and `b²` | Same as Logged |

Logging frequency gives 200 → 400 Hz the same step as 400 → 800 Hz.
Using thickness **relative to chord** also changes the ordering of
some rows. The experiment changes both at once. We cannot attribute
the result to the logarithm alone.

```yaml
schema:
  task: regression
  target: scaled_spl_db
  features: [ln_frequency, angle_deg, ln_chord, ln_speed, ln_relative]
```

## Choose on validation

**RMSE ↓** squares each miss, takes the mean over rows and then the
square root. Large misses weigh heavily. **MAE ↓** averages absolute
misses. For **equal-sweep RMSE ↓**, first average squared misses within
each sweep, then average the 21 results and take one square root.
This gives a short sweep the same weight as a long one. All are in dB.

The three seed columns show row RMSE. The last three columns average
the corresponding error over seeds. **Mean row RMSE** picks the recipe.

{{#include ../design/airfoil-grid.md}}

**Logged** won by just **0.013 dB** over Scaled. Scaled had lower MAE.
With one seed, 42, we would have picked Raw. We kept the original and
the validation winner, then evaluated only those two designs on test.

<details>
<summary>Validation search · 12 training runs</summary>

{{#include ../design/airfoil-grid-costs.md}}

</details>

## What changed on test?

<div class="tr-figures">
<img src="assets/benchmark-airfoil-validation.svg" alt="Validation row RMSE in dB, lower is better. Logged beat raw only at seed 7, 2.417 versus 3.393. Both networks beat the matching XGBoost trees on average.">
<img src="assets/benchmark-airfoil-test.svg" alt="Test row RMSE in dB, lower is better. Logged won seed 7 by 0.94 dB. Raw won seeds 42 and 123 by 0.07 and 0.30 dB.">
</div>

{{#include ../design/airfoil-means.md}}

Logged reduced mean neural test RMSE by **0.19 dB**. The gain at
seed 7 outweighed losses at both other seeds. Our deployed example uses
the first declared seed, **42**: **2.26 dB** logged versus **2.20 dB** raw.
XGBoost preferred Raw. Its predictions were identical across seeds
within each recipe.

<details>
<summary>All 12 fits · validation and test errors in dB</summary>

Each group of three metrics gives row RMSE, MAE and equal-sweep RMSE.
Lower is better throughout.

{{#include ../design/airfoil-scores.md}}

</details>

### Does one unusual sweep explain the result?

Count the sweeps where Logged has lower neural RMSE than Raw. **Mean**
compares the three-seed averages within each sweep. For the last column,
leave out one sweep at a time and recompute the difference in mean
row RMSE over the remaining rows: Logged minus Raw. No refitting.

{{#include ../design/airfoil-wins.md}}

Logged won **13 of 21** test sweeps on average. Its overall advantage
survived every single-sweep omission. The range measures sensitivity to
one setting; it is not a confidence interval.

### Where did errors grow?

Training thickness spans **0.41229–36.8233 mm**. Compare mean row
RMSE ↓ in dB inside and outside that range.

{{#include ../design/airfoil-support.md}}

For Logged, the network’s test error rose from **2.15 to 2.69 dB**
outside the range. The matching trees rose from **2.56 to 7.52 dB**.
Only four test settings fall outside, and other inputs also change.

## Time and peak RAM

With logged inputs and seed 42, training took **1.385 s** and peaked
at **10.14 MiB** for TabRivet. XGBoost took **0.028 s** including
prediction export and peaked at **13.27 MiB** during fitting.

<details>
<summary>Epochs, seconds, peak RSS and saved model sizes</summary>

{{#include ../design/airfoil-costs.md}}

</details>

One CPU thread on an Apple M5 Pro. Both processes include startup,
selection and model writes. The network reads CSV and saves checkpoints;
the tree worker starts from the fitted binary inputs and exports predictions
before exiting. Peak resident RAM is measured through the model write.
See the [atlas](atlas-numbers.md#airfoil-noise) for separate evaluation costs.

## Run the study

```sh
cargo playbook --only airfoil
cargo xtask noise-grid --archive
cargo xtask noise --archive
```

The playbook fits the selected YAML on the bundled CSVs. The two archive
commands check the validation search and the paired evaluation offline.
Omit `--archive` for fresh validation runs. To score test rows after
selection, use `cargo xtask noise --include-test` and optionally add
`--xgboost PATH` for the official library.

[Source, license and split algorithm](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#airfoil-self-noise)
· [Settings and archived predictions](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#airfoil-self-noise)
