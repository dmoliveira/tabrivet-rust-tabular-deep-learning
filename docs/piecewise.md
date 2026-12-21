# Give a number several slopes

What if a change of 100 Hz matters more at low frequencies than at
high ones? We can let a network learn a different slope in each range.
It still takes **one frequency** from the CSV.

<img class="tr-cover" src="assets/ramps.webp" width="1200" height="400" alt="Air flows over an airfoil. A microphone picks up the sound behind it.">

**Start with one standardized number.** It beat both wider TabRivet
models on every Airfoil test seed. The one clear gain in this study
was for **XGBoost on Abalone**: five ramps for shell weight reduced
test RMSE by **1.51%**. They also increased fit time and peak RAM.

## Try 500 Hz

Sort the **887 training frequencies** and mark every fifth of the
observations. The boundaries, called **knots**, are 200, 630, 1,250,
2,500, 5,000 and 20,000 Hz. The gaps in Hz can be very different.

Each interval gets one number. It starts at zero, rises in a straight
line, then stays at one. At 500 Hz, the first interval is
`(500 − 200) / (630 − 200)` = **69.77% full**. The other four are empty.

<div class="tr-response tr-paired" data-ramps role="group" aria-label="Explore the input channels of three fitted numeric features" hidden>
<template><!--
{{#include ../design/ramps-edges.json}}
--></template>
</div>

Move one step left to **400 Hz**. Then switch to **nine intervals**.
The same reading now fills the first ramp. Move to **Missing** at the
end of the slider. One extra flag tells missing and low values apart.
The steps are example inputs, including artificial probes beyond the
training range. The bars show what enters the model, not a prediction.

| Frequency | Five values, rounded | Missing flag |
| --- | --- | ---: |
| 100 or 200 Hz | `0, 0, 0, 0, 0` | 0 |
| 400 Hz | `0.465, 0, 0, 0, 0` | 0 |
| 500 Hz | `0.698, 0, 0, 0, 0` | 0 |
| 1,000 Hz | `1, 0.597, 0, 0, 0` | 0 |
| 20,000 or 40,000 Hz | `1, 1, 1, 1, 1` | 0 |
| Missing | `0, 0, 0, 0, 0` | 1 |

Only one ramp can be partway up. Each has its own first-layer weight,
so the network can change slope at a knot. The price is **clipping**:
this feature cannot distinguish two readings above its training maximum.

## Run it in Rust

```sh
cargo tabrivet check examples/airfoil/ramp5.yaml
cargo run --locked --release --example piecewise
cargo notebooks ramps
```

The first command shows the training knots, positions and buffer sizes.
The second fits the network and prints four transformed rows.
In [lesson 32](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/ramps.ipynb),
change `i` from `4` to `3` in step 4. Rerun just that cell. Then check
`rmse.svg` for the errors on all 307 validation readings.

```yaml
{{#include ../examples/airfoil/ramp5.yaml}}
```

In Rust, set `config.schema.piecewise_bins.insert("frequency_hz".into(), 5)`.
Keep passing five raw numbers to `Row::new`. Read `model.profile().numeric_inputs()`
to find the fitted positions. Frequency occupies `4..9`, with its flag
at index `13`. [See the complete Rust example and limits](config.md#give-a-number-several-slopes).

TabRivet fits each feature on observed training values. Repeated knots
merge. A constant emits one zero and a flag. Check the fitted width
before allocating a matrix. Reloading the model reuses its exact knots.
To decide whether ramps help, [compare encodings on the same validation
rows and seeds](tuning.md#compare-scalar-inputs-and-ramps).

## Check for clipping

Can the model distinguish 100 Hz from 200 Hz? Both produce five zeros.
Use `audit-ramps` to find readings outside the fitted range **before**
you have labels. Train once, then try six fictional readings:

```sh
cargo tabrivet train examples/airfoil/ramp5.yaml --run runs/airfoil-ramps
cat > runs/airfoil-ramps/readings.csv <<'CSV'
frequency_hz,angle_deg,chord_m,velocity_m_s,displacement_m
100,0,0.3048,31.7,0.00331266
200,0,0.3048,31.7,0.00331266
500,0,0.3048,31.7,0.00331266
20000,0,0.3048,31.7,0.00331266
21000,0,0.3048,31.7,0.00331266
,0,0.3048,31.7,0.00331266
CSV
cargo tabrivet audit-ramps runs/airfoil-ramps/best.safetensors runs/airfoil-ramps/readings.csv
```

**Two of six rows** fall outside the range. One is below 200 Hz and one
above 20,000 Hz. The endpoints themselves count as in range. The empty
reading counts as missing. Try `examples/airfoil/test.csv` instead:
all 309 readings are in range.

The CLI verifies the model and reports its `content_sha256`, the CSV
digest, elapsed time and peak process RAM. It also works with a training
checkpoint and an [inference-only build](install.md#standalone-cpu-prediction). In Rust:

```rust
let model = tabrivet::artifact::inspect("runs/airfoil-ramps/best.safetensors".as_ref())?;
let audit = model.header.profile.audit_ramps("runs/airfoil-ramps/readings.csv".as_ref())?;
println!("{} rows, {} clipped values", audit.clipped_rows, audit.clipped_values);
for c in audit.columns {
    println!("{}: {} below, {} above, {} missing",
             c.name, c.below_train_min, c.above_train_max, c.missing);
}
```

Supply a nonempty CSV with all model features in any order. Labels,
group IDs and training files are optional. The scan reads the CSV once
without running the network. It checks raw float32 values against the
saved knots. For a constant feature, every other observed value falls
outside the range. At least one feature must use ramps.

`clipped_values` counts each affected cell. `clipped_rows` counts a
row just once even when two features cross their limits. Use this
difference to see how widespread a change is.

## Compare equal widths

Adding four channels also changes how a network starts training.
To check that effect, we trained a second network at each new width.

- **Scalar** gives each number one standardized value.
- **Ramp 5** and **Ramp 9** replace just the last numeric feature.
- **Pad 5** and **Pad 9** keep that scalar and add two or four columns
  of zeros. Their missing flags also stay zero. They match the ramp
  model’s width, parameter count and initial random weights for the
  same seed. The extra weights never receive an input signal.

The pads show what width and initialization alone can change. They
cannot separate clipping from extra active weights. They were never
eligible for selection. Trees have no random neural layer to match,
so we skipped the pads for XGBoost.

We chose **Scalar, Ramp 5 or Ramp 9** by lowest mean validation loss,
in that order for ties. We saved all six choices before exporting any
test predictions. **Bold** marks those choices in the tables.

<div class="tr-response tr-paired" data-piecewise role="group" aria-label="Compare scalar, ramp and equal-width models by dataset, learner, score and cost" hidden>
<template><!--
{{#include ../design/ramps-view.json}}
--></template>
</div>

Try **Abalone → Test · RMSE → TabRivet → Seed 7**. Did the gain from
Ramp 9 hold up? Switch to **Fit peak RAM** to see the exact bytes.
Quality uses mean scores over seeds 42, 7 and 123. Costs use medians.
For changes we subtract within each seed or timing round first.

To [recommend a ramp](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/b448996/benchmarks/piecewise-protocol.md#quality-and-cost),
we required the validation winner to lower mean test loss by at least
**1%** from Scalar and improve on **all three seeds**. Mean absolute
error could not rise, or for Bank, average precision could not fall.
TabRivet also had to beat its matched pad on mean test loss.

## Airfoil and Abalone

**RMSE ↓** is the square root of mean squared error. Large misses
count more. **MAE ↓** averages the absolute misses. Both use the
original target units. Lower is better.

<div class="tr-figures">
<img src="assets/benchmark-ramps-airfoil.svg" alt="Airfoil test RMSE in dB, lower is better. TabRivet Scalar 2.159, Ramp 5 2.620, Ramp 9 2.567. XGBoost 3.189 for all three.">
<img src="assets/benchmark-ramps-abalone.svg" alt="Abalone test RMSE in rings, lower is better. Ramp 9 barely changed TabRivet error. Both ramps improved XGBoost from 2.170 to 2.138.">
</div>

### Does splitting frequency help?

[Airfoil](airfoil.md#hold-out-whole-wind-tunnel-settings) keeps all
readings from each wind-tunnel setting together. We used **887 / 307 /
309** training, validation and test rows across **64 / 21 / 21** sweeps.
Sweep RMSE gives each setting an equal vote: average the within-sweep
mean squared errors, then take the square root.

{{#include ../design/ramps-airfoil.md}}

**No.** Even Pad 9 raised mean test RMSE by **0.484 dB**. Ramp 9
recovered **0.076 dB** against that same-width control but still lost
to Scalar by **0.408 dB**. All three XGBoost designs returned identical
predictions on both splits.

The [earlier Raw recipe](airfoil.md#which-five-inputs) puts frequency
first. Here it comes last in every design. That changes which initialized
weights multiply each feature. Compare the ramps with **this** Scalar
row, even though the two recipes use the same five measurements.

<details>
<summary>Every seed · selected epoch or round and test RMSE change in dB ↓</summary>

Δ is each design minus Scalar for the same learner and seed. Negative is
better. The final column compares each ramp with its same-width pad.

{{#include ../design/ramps-airfoil-pairs.md}}

</details>

### Does splitting shell weight help?

For [Abalone](https://doi.org/10.24432/C55C7W), predict the number of
rings. Keep repeated inputs together. We used **2,440 / 453 / 664**
rows and left 620 calibration rows aside. The slider uses shell
weight as stored in the dataset.

{{#include ../design/ramps-abalone.md}}

TabRivet’s Ramp 9 beat Pad 9 by **0.0306 rings**. Against Scalar the
gain shrank to **0.0011 rings**, MAE rose and seed 7 got worse.

For XGBoost, five and nine ramps gave identical validation and test
predictions. The tie went to five. Test RMSE fell **2.17047 → 2.13761**
and MAE **1.54534 → 1.52264**. The tree predictions repeated across
seeds, so these are three copies of one result. Even after this gain,
the tree model had higher RMSE than TabRivet Scalar.

<details>
<summary>Every seed · selected epoch or round and test RMSE change in rings ↓</summary>

Negative Δ means less error than Scalar. The final column compares
each ramp with its same-width pad.

{{#include ../design/ramps-abalone-pairs.md}}

</details>

## What happens on later bank calls?

[Bank Marketing](bank.md) uses **24,712 / 8,238 / 8,238** contacts
in time order. We excluded call duration. Age ranged from **18 to 61**
in training. In test, 5 contacts were younger and 708 older. The ramps
cannot distinguish 65 from 75. The share of subscribers also rose from
**4.81%** in training to **30.83%** in test, so clipping is only one
possible reason for the change in errors.

<div class="tr-figures">
<img src="assets/benchmark-ramps-bank.svg" alt="Bank test log loss in nats, lower is better. TabRivet Scalar 0.917, Ramp 5 0.969 and Ramp 9 0.923.">
<img src="assets/benchmark-ramps-ap.svg" alt="Bank test average precision, higher is better. TabRivet Scalar 0.346 and Ramp 9 0.361. Ramp 5 fell to 0.321.">
</div>

**Log loss ↓** penalizes confident mistakes. **Brier ↓** measures
squared probability error. **Average precision (AP) ↑** rewards finding
subscribers early, keeping ties together. **ROC AUC ↑** measures how
often a subscriber ranks above a nonsubscriber, giving ties half credit.

{{#include ../design/ramps-bank.md}}

TabRivet’s validation choice, Ramp 5, raised test loss by **5.67%** and
lowered AP. Ramp 9 had better AP than Scalar but worse loss. XGBoost’s
three designs again agreed on every validation and test prediction.

<details>
<summary>Every seed · selected epoch or round and test log loss change in nats ↓</summary>

Negative Δ means lower loss than Scalar. The final column compares
each ramp with its same-width pad.

{{#include ../design/ramps-bank-pairs.md}}

</details>

## Time and peak RAM

### Train and export

For the recommended XGBoost change on Abalone, median fit time rose
from **50.84 to 64.60 ms**, peak RAM from **14.50 to 15.80 MiB** and
model size from **194,447 to 229,433 bytes**.

Training time depends on when validation stops improving. For example,
Airfoil’s seed-42 Scalar fit ran 131 epochs and Ramp 9 ran 42. Their
times do not measure the cost of a single update.

<details>
<summary>All 24 designs · median fit and test export costs</summary>

{{#include ../design/ramps-fit.md}}

</details>

TabRivet reads CSV and writes checkpoints. XGBoost starts with prepared
float32 matrices and saves the selected trees. Export loads the saved
model and writes a CSV in a separate process. We excluded compilation,
independent checks and adding the pad columns. Treat cross-learner time
comparisons with care because the input work differs.

### Score one encoded row

These timings predate the [width-32 CPU update](row-projection.md).
That comparison holds each of six models fixed and also measures batches.

<div class="tr-figures">
<img src="assets/benchmark-ramps-p95.svg" alt="Abalone encoded p95 latency in microseconds, lower is better. XGBoost Scalar 5.750, Ramp 5 6.083. TabRivet 0.292 throughout.">
<img src="assets/benchmark-ramps-ram.svg" alt="Abalone serving peak RAM, lower is better. XGBoost Scalar 7.281 MiB, Ramp 5 7.422. TabRivet Scalar and Ramp 5 were both 2.734 MiB.">
</div>

Each request passes one already transformed validation row. The clock
includes creating the output and, for XGBoost, a fresh `DMatrix`.
We excluded encoding, loading, the first call and 1,024 warm-ups.
We timed 16,384 calls in each of three new processes per design,
cycling through the entire split. All replayed validation predictions
matched the exports exactly.

<details>
<summary>All 24 designs · warm response time, throughput and peak RAM</summary>

{{#include ../design/ramps-serve.md}}

</details>

**p95 ↓** means 95% of calls finished in that time or less. We took the
median of the three process percentiles. Throughput uses the whole timed
loop. Peak RAM includes loading the model and validation matrix and
checking outputs. It measures the process through exit, not one request.

### What stays in memory?

Airfoil’s packed shuffle held **28,672 bytes** with Scalar, Ramp 5 and
Ramp 9. It stores each raw number once. Only the active batch expands:
**1,408 → 1,920 → 2,432 bytes**. Pads are real extra CSV columns, so
they also increase the shuffle. These are buffer sizes, not peak RAM.

<details>
<summary>TabRivet · fitted widths, trainable parameters and training buffers</summary>

{{#include ../design/ramps-buffers.md}}

</details>

### When the values spill to disk

The three studies fit in the [in-memory key buffers](scale.md#what-uses-memory).
For a separate check we repeated the 887 Airfoil training records 1,200
times, giving **1,064,400** frequencies. TabRivet found the same Ramp 9
knots as sorting the full column. This measures input preparation only.

| `check` ↓ | Scalar | Ramp 9 | Paired change |
| --- | ---: | ---: | ---: |
| Wall time | 229.23 ms | 246.93 ms | +15.65 ms |
| Peak RAM | 8.422 MiB | 8.781 MiB | +0.375 MiB |
| Temporary file payload | 0 bytes | 4,257,600 bytes | +4,257,600 bytes |

We discarded the first pair, alternated which ran first and measured
six more pairs. The median within-pair difference can differ from the
difference of the two medians.

## Reproduce the comparison

```sh
cargo xtask piecewise --archive
cargo xtask piecewise --archive --json
cargo xtask piecewise
cargo xtask piecewise --xgboost PATH --include-test
```

The first two commands verify the saved evidence offline. The third
fits native models on training and validation. For the full run, replace
`PATH` with the official XGBoost 3.4.1 shared library. These historical
splits have appeared in previous studies. The results describe these
recipes on these splits.

[Protocol and settings](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/b448996/benchmarks/piecewise-protocol.md)
· [Measurements, verification and hardware](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#numeric-ramps)
· [UCI dataset credits and licenses](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md)
· [Numerical feature embeddings by Gorishniy and colleagues](https://arxiv.org/abs/2203.05556)
