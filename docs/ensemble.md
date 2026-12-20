# Average three predictions

A microphone measured **117.195 dB**. Three networks predicted
**117.586**, **115.325** and **117.730 dB**. Their mean, **116.880 dB**,
was closer than any one of them. Would you keep all three networks?

<img class="tr-cover" src="assets/ensemble.webp" width="1200" height="400" alt="A kingfisher watches three pens trace a signal.">

**For these sound readings, we kept one.** Averaging reduced the impact
of some big misses but increased the average distance from the microphone
reading. For **handwritten digits** and **spam probabilities**, three
networks passed both of our quality checks. They cost more to run.

These results use **three independent fits**. To get three predictions
from one model file, [train three members together](#train-three-members-together).
Then [compare both designs](shared-ensemble.md) on the same sound,
spam and digit rows.

For classification, [combine three spam scores](ensemble-review.md).
Run `ensemble --group-by` and compare one review list with 81 smaller lists.
For a choice of labels on each row, [shortlist three handwritten digits](ensemble-review.md#shortlist-three-digits).

Have a list of candidates instead? [Average three ranking scores](#rank-the-mean-score)
and export a shortlist for each diner.

Would those results change if each wind-tunnel sweep or each class had
one vote? [Rescore these exact predictions](weighted-evaluation.md#compare-the-same-predictions).

## Try one reading

```sh
cargo notebooks ensemble
```

In [lesson 33](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/ensemble.ipynb),
change `row` in step 3 and rerun that cell. Count from 1 after the CSV
header. Open `reading.svg` if you used Cargo.

| Airfoil validation row | Seed 42 error ↓ | Mean prediction error ↓ | Closer |
| ---: | ---: | ---: | --- |
| 1 | 0.391 dB | 0.315 dB | Mean |
| 17 | 0.194 dB | 1.889 dB | Seed 42 |
| 171 | 14.543 dB | 12.494 dB | Mean |

Each network learned from the same rows. A **seed** changes the initial
weights and shuffle order. For each reading, add the three predictions in
dB and divide by three. This estimates a single sound level.

There are two different averages in `validation.svg` and the lesson output:

- **Average the scores**: compute RMSE for each of the three networks,
  then average those scores. Result: **2.4816 dB**.
- **Average the predictions**: make one prediction per reading, then
  compute RMSE over all 307 readings. Result: **2.3752 dB**.

RMSE ↓ squares each error before averaging and taking the square root.
MAE ↓ averages the absolute distances directly. Both are in dB; lower is
better. Compare row 171 with row 17. A 2 dB improvement on a large miss
matters much more to RMSE.

<div class="tr-figures">
<img src="assets/benchmark-ensemble-airfoil.svg" alt="Airfoil validation RMSE ↓ in dB. Seed 42 scored 2.45481. The mean improved to 2.37521. XGBoost scored 3.60769.">
<img src="assets/benchmark-ensemble-mae.svg" alt="Airfoil validation MAE ↓ in dB. Seed 42 scored 1.66598. The mean was worse at 1.70000. XGBoost scored 2.39463.">
</div>

<details>
<summary>Why can averaging help?</summary>

Suppose the true value is 10 and the predictions are 8, 10 and 12.
Their squared errors average to 8/3. The mean prediction is exactly
10, with zero error. If all three predicted 8, the mean would miss by
the same amount as each fit.

For three predictions, the squared error of the mean equals the average
of their squared errors **minus** the sum of the three squared pairwise
differences divided by nine. That comparison is with the average squared
error. A particular seed can still do better. See the
[integer identity and counterexample in Lean](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/11e0aa8/proofs/Ensemble.lean).

</details>

## Train three members together

Try one fit on the [Iris flowers](quickstart.md). Set
`model.shared_members: 3` in the recipe and keep the other settings.
All three members use the same hidden weights, but each learns how to
scale its inputs and how to turn the last hidden layer into a prediction.
To choose the number of members, [compare one and three on the same seeds](tuning.md#compare-one-network-with-three-shared-members).

```sh
{{#include ../design/start.txt:shared}}
cargo run --locked --no-default-features --example shared -- runs/petals
```

The [YAML recipe](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/iris/shared.yaml)
uses four measurements and their four missing-value flags. Open
`runs/petals/mean.csv` and `first.csv` side by side. To see the other
members, repeat the last `predict` command with `--member 1` or
`--member 2` and a fresh output path.

**Read `probability_2`** for two virginica flowers in the validation CSV.
Count data rows from one, skipping the header. These are the probabilities
from one native CPU run at seed 42, rounded here to eight decimal places.

| Flower | Member 0 | Member 1 | Member 2 | Mean | Single network |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.99991248 | 0.99998281 | 0.99999290 | 0.99996273 | 0.99997452 |
| 13 | 0.22637881 | 0.39341289 | 0.19408623 | 0.27129264 | 0.51577777 |

All three members chose versicolor for flower 13. Averaging kept that
mistake. The [single network](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/iris/multiclass.toml)
chose virginica. The two recipes use the same 90 training and 30 validation
flowers. The test flowers play no part in this exercise.

| Iris validation | Selected epoch | Correct ↑ | Log loss ↓ | Parameters | Best file, bytes ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single | 21 | 29 / 30 | 0.10076 | 1,443 | 6,876 |
| Three shared members | 17 | 28 / 30 | 0.13886 | 1,665 | 8,172 |

Lower log loss and fewer bytes are better. Here one network did better on
both. This tiny validation set illustrates the arithmetic; it cannot tell
you which architecture to choose for another dataset. In
[lesson 38 · Petals](shared-ensemble.md#try-two-flowers), check all 90
probabilities for each ensemble and compare their saved files.

Open `widths.svg`. [Find both misses by petal width](groups.md#two-missed-flowers)
and check how often the correct species was the **second** guess.
`evaluate --detailed` scores the mean probabilities. Add `--group-by`
for a breakdown or `--review-percent 5,10,20` for a binary review queue.

### Inspect a member in Rust

```rust
use tabrivet::{Backend, Predictor, Row};

fn inspect() -> anyhow::Result<()> {
    let model = Predictor::load("runs/petals/best.safetensors".as_ref(), Backend::Cpu)?;
    let flower = Row::new(&[Some(6.0), Some(2.2), Some(5.0), Some(1.5)], &[]);
    let first = model.predict_member_batch(0, &[flower])?;
    let mean = model.predict_mixed_batch(&[flower])?;
    println!("First: {first:?}\nMean: {mean:?}");
    Ok(())
}
```

The [runnable example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/shared.rs)
checks every probability against the ordered mean and verifies both CSVs
with the inference-only SDK. `predict_member_csv` exports one member;
`predict_csv`, `predict_transformed` and `predict_sparse` return the mean.
Use `predict --top-k` for the most likely classes after averaging.
In Rust, [request the same shortlist](classification.md#choose-a-shortlist-by-input)
from fitted dense inputs with `top_classes_transformed`, or from CSR
with `top_classes_sparse`.
To adjust the probabilities, [fit one temperature on the mean](classification.md#adjust-a-shared-classifier)
using a separate calibration file. Use `--temperature` when predicting
with all the members together. `--member` always shows the original head.

### What is shared?

1. Encode a row once. Multiply every encoded channel by a learned factor
   for this member. Each factor starts at either −1 or +1.
2. Run the common input projection and residual layers with this member’s
   scaled inputs. Apply its own output layer. Repeat for each member.
3. **During training**, average the individual losses. Combine the
   gradients, apply `clip_norm` once if configured and take one AdamW
   step per positive-weight batch. Each member gets its own dropout mask.
4. **During validation and prediction**, average the restored values or
   each class probability in member order in `f64`. Divide once. The
   smallest class ID wins an exact tie. Log loss floors the probability
   of the correct class at `1e-15`. The validation score of this mean
   selects **one epoch** for every member.

The hidden weights take space only once. Each row still passes through
them three times. With `d` encoded channels, width `w` and `o` outputs,
the extra parameters over one network are `3d + 2(w + 1)o`. For Iris
that is `3 × 8 + 2 × 33 × 3 = 222`.

Use **2–32 members** for point regression, binary or multiclass on
native CPU. The default `1` uses an ordinary network. Standard and
[weighted scores](weighted-evaluation.md), masking, permutation importance
and `benchmark` use the combined predictions. `recommend` ranks the
mean regression value or class-1 probability. Use a single network for
the LibTorch build, embeddings, conformal calibration, logit thresholds and grouped
cross-validation. Use `Predictor` directly
for a shared model; `Ensemble` takes separate single-network fits.

This design borrows the MiniEnsemble idea from Gorishniy, Kotelnikov
and Babenko’s [TabM paper](https://arxiv.org/abs/2410.24210) (ICLR 2025).
TabRivet uses its own residual layers, initialization and trainer.
The independent comparisons below use the ordinary single-network recipe.

## Use your own models

Start with the [Airfoil recipe](airfoil.md#which-five-inputs) and a grid
that changes only the seed. Choose a new run folder.

```yaml
{{#include ../examples/ensemble.yaml}}
```

```sh
cargo tabrivet tune examples/airfoil/regression.yaml \
  --grid examples/ensemble.yaml --run runs/sound
cargo tabrivet ensemble examples/airfoil/validation.csv \
  --model runs/sound/trial-001/seed-42/best.safetensors \
  --model runs/sound/trial-001/seed-7/best.safetensors \
  --model runs/sound/trial-001/seed-123/best.safetensors
```

The second command evaluates labeled rows. Add `-o runs/sound/mean.csv`
to write predictions to a new file instead. For export, the target column
is optional. `--batch-size` defaults to 512. Add `--stream` to
[reload each file once per batch](#keep-the-models-or-reload-them).

[Tuning](tuning.md) ranks recipes by the mean of their validation scores.
Its `selected_model` points to the first seed of the winning recipe.
`ensemble` uses the model paths you supply, in that order. For a larger
grid, take the paths from **one** trial’s `runs`.

### Rust SDK

```sh
cargo run --locked --release --no-default-features --example ensemble -- runs/sound
cargo doc --no-deps --lib
```

The [complete example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/ensemble.rs)
checks the feature order, recreates the first reading and prints
`Mean of 3 fits: 116.880 dB`. Here is the prediction step for model
paths `paths` and rows `inputs` in feature order:

```rust
use tabrivet::{Ensemble, Prediction};

fn predict(paths: &[&str], inputs: &[[Option<f32>; 5]]) -> anyhow::Result<Vec<Prediction>> {
    let models = Ensemble::load(paths)?;
    models.predict_batch(inputs)
}
```

Keep the loaded `Ensemble` between calls. Open
`target/doc/tabrivet/struct.Ensemble.html` for signatures.
For a working example with categories, [score two bank contacts](ensemble-inputs.md#score-two-bank-contacts).
The SDK encodes each raw batch once for all members.

| What you have | Method |
| --- | --- |
| Numbers, with `None` for missing | `predict_batch` |
| Numbers and original category strings | `predict_mixed_batch` with [`Row`](predict.md) |
| Dense or CSR inputs encoded with this exact profile | `predict_transformed` or `predict_sparse` |
| A CSV with named columns | `predict_csv` or `evaluate` |
| [Likely labels per row](ensemble-review.md#shortlist-three-digits) | `top_classes`, `top_classes_batch` or `top_classes_csv` |
| Likely labels from fitted inputs | `top_classes_transformed` or `top_classes_sparse` |
| [One borrowed shortlist per row](class-session.md#reuse-one-list-in-rust) | `class_session` on resident CPU classifiers |
| Labeled messages or images | [`classification_report`](ensemble-review.md#score-the-mean-in-rust) |
| Binary review budgets | `classification_report_with_review` |
| Overall and per-group classifier scores | `grouped_classification_report` |
| Several list lengths on labeled queries | `ranking_report` |
| One shortlist per group, labels optional | `recommend_csv` |
| A saved deployment record | Check `member_sha256()` in order and inspect `profile()` |

Supply **1–256 distinct** TabRivet CPU models. Each must have the same
fitted profile: feature order, scales, categories, numeric knots, target
and network shape. Use the same training split, units and class meanings.
An equal profile alone cannot verify those choices. A matching matrix
width alone cannot verify preprocessing.

Point regression averages predictions in the original target units.
Binary and multiclass classification average **each class probability**.
The highest mean probability wins; the lowest class ID breaks exact ties.
One member preserves its original label. Addition and division use `f64`.
Ranking uses raw scores. Quantile and Poisson models are outside this API.

## Rank the mean score

For each restaurant, add the three models’ scores and divide by three.
Then sort the restaurants for **one diner at a time**. Keep the original
row order for ties. A negative score can win: the largest score goes
first. Use models trained on the same task and scale. A model with
larger gaps between scores can have more influence on the final order.

Try the [restaurant recipe](ranking.md#rank-restaurants-for-new-diners).
The grid changes only the seed. These commands run from the checkout.

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml \
  --grid examples/ensemble.yaml --run runs/venues
cargo tabrivet ensemble examples/restaurants/validation.csv \
  --model runs/venues/trial-001/seed-42/best.safetensors \
  --model runs/venues/trial-001/seed-7/best.safetensors \
  --model runs/venues/trial-001/seed-123/best.safetensors \
  --top-k 1,3,5,10
```

Look in `metrics.at_k`. Validation **NDCG@10 ↑** rewards putting
highly rated venues first. Seed 42 scored **0.855710**. Averaging
the three separate metrics gives **0.865800**. Ranking the mean
scores gives **0.868701**. The same models appear in
[trial 10 of the extended search](tuning.md#does-a-better-mean-give-you-a-better-model).
See [which diners got a better recommendation](rank-ensemble.md#follow-a-restaurant)
and how the mean fared on test.

Change the last line to choose an output:

| Last line | Result |
| --- | --- |
| `--item venue --top-k 3 -o runs/venues/top3.csv` | Up to three venues per diner, best first |
| `-o runs/venues/scores.csv` | One `score` per input row, in the original order |

Use a new file each time. For the shortlist, `diner` comes from the
recipe. Keep IDs sorted in ascending UTF-8 order. A list can cross
batch boundaries. The first diner, `U1004`, gets `135106` first and
then two tied venues: `135028` before `135032`. The file has **84**
recommendations for **28** diners. Only **23** diners contribute to
the metrics: five gave every venue a zero.

To score a different CSV, keep the fitted features. Evaluation needs
the group and relevance columns. Export needs no labels. You can also
make shortlists for point regression or binary classification: supply
`--group` and `--item` to sort by mean prediction or mean probability
of class 1. Multiclass models have no single score for this operation.

### Try it in Rust

```sh
cargo run --locked --release --no-default-features --example rank_ensemble -- \
  runs/venues/trial-001 runs/venues/rust-top3.csv
```

```rust
{{#include ../examples/rank_ensemble.rs:rank}}
```

The [complete example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/rank_ensemble.rs)
uses `Ensemble::load` to keep the weights. Change it to `Ensemble::stream`
to reopen and verify each model per batch. Both share input encoding,
use `f64` for the mean and keep only the top candidates for each group.
Use `predict_batch` if you want each `Prediction::Ranking { score }` in memory.

### Serve one diner at a time

If your app already has a list of candidates, load the models once
and call `Ensemble::rank_session(3)`. Give each caller its own session.
The [Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/ensemble_session.rs)
uses the same 28 diners to simulate 28 requests:

```sh
cargo run --locked --no-default-features --example ensemble_session -- runs/venues/trial-001
```

Compare the output with `rust-top3.csv`. The **84 recommendations**
match, down to the last digit of every score. For `U1004`, **135028**
and **135032** both score **−0.4068978304664294**. The first one in the
input gets second place. The other gets third.

```rust
{{#include ../examples/ensemble_session.rs:session}}
```

Keep venue IDs beside the eight attributes. `hit.index` points into
**this diner’s input**. Filter out unavailable venues before scoring.
The result borrows the session until its next mutable use. Copy one
`RankedRow` or call `.to_vec()` to keep a list. A rejected query does
not affect the next call.

| What you have | Method on `EnsembleRankSession` |
| --- | --- |
| Raw numbers and categories in schema order | `rank(&rows)` |
| Fitted dense inputs | `rank_transformed(&dense)` |
| Fitted sparse inputs, including empty rows | `rank_sparse(&csr)` |
| Retained buffer capacity in bytes | `buffer_bytes()` |

`models.resident_members()` returns the predictors in scoring order
for `Ensemble::load`, and `None` for `Ensemble::stream`. Any resident
member can prepare the shared inputs with `transform_batch` or
`transform_sparse`. Hidden vectors belong to a particular model, so
the ensemble accepts the inputs **before** the hidden layers.

Pick `k` from 1 to 65,536. Each call takes one nonempty query within
the [batch limits](predict.md#use-the-rust-api). The CPU session reuses
one row of scratch space across members and keeps at most `k` results.
This example retained **304 bytes** on a 64-bit Mac. That excludes
weights, the caller’s rows, stack and allocator overhead. With `torch`,
overlapping sessions share a packed copy of uncached weights. LibTorch
batch calls may round close scores differently. For a streamed ensemble or a query larger than
one batch, use `recommend_csv`.

[Compare the two APIs on nine inputs](ensemble-session.md#compare-one-request)
to see the difference between retained buffers, allocations and peak RAM.

## Compare the three tasks

We [set the rule before implementing averaging](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/a5b4e06/benchmarks/ensemble-protocol.md).
Compare the mean with **seed 42**. Choose three fits on validation only if:

1. Primary loss drops by **at least 1%**: RMSE for sound, log loss for classes.
2. MAE for sound or Brier score for classes **does not rise**.

We saved every validation decision before preparing the test exports.
We recommend the extra fits for quality only where both checks also
passed on test. Test results cannot reverse a validation rejection.

<div class="tr-response tr-paired" data-ensemble role="group" aria-label="Compare single fits and their mean on a whole split and one example" hidden>
<template><!--
{{#include ../design/ensemble.json}}
--></template>
</div>

Try **Spambase → Test → Largest rise in error**. Message 548 was spam.
Seed 42 gave spam almost 100% probability. Both other networks gave it
less than 0.003%. The mean fell to **33.33%**, changing the label.
Switch to **Digits → Largest drop in error**. For image 1,573, both
predictions say 5. The probability on the true digit, 9, rose from
**0.0044% to 0.419%**. Log loss improves even though the label is still wrong.

The top bars share a scale across splits and engines for each measure.
The bottom bars compare one row at a time, from zero to the largest
error on that row. The examples with the largest changes illustrate
the extremes. The counts below cover **every** row.

### Did the mean pass?

These are TabRivet’s primary scores. **Δ vs 42** is the percentage
change in loss. **Lower / tied / higher** counts rows by absolute error
or true-class log loss versus seed 42. **Pass** applies the two checks
to that split alone.

{{#include ../design/ensemble-decisions.md}}

- **Airfoil: keep seed 42.** The mean missed by more on 164 of 307
  validation readings. MAE rose from **1.6660 to 1.7000 dB**. Even
  though test RMSE improved by 8.08%, the validation choice stands.
- **Spambase: use three for probabilities.** Test log loss fell by
  **1.82%** and Brier improved. At the ordinary class cutoff, mistakes
  increased from **62 to 66**. XGBoost had the lowest test log loss
  here, **0.155135**. For a limited review queue, [compare precision and recall](spam.md).
- **Digits: use three for quality.** Test log loss fell by **14.09%**.
  Mistakes fell from **78 to 64** on the 1,797 images from separate
  writers. Compare this with [asking three neighbors](digit-votes.md).

<div class="tr-figures">
<img src="assets/benchmark-ensemble-spam.svg" alt="Spambase test log loss ↓. Seed 42 scored 0.20207, the mean 0.19839 and XGBoost 0.15514.">
<img src="assets/benchmark-ensemble-digits.svg" alt="Digits test log loss ↓. Seed 42 scored 0.14461, the mean 0.12423 and XGBoost 0.13318.">
</div>

### Every seed and score

**Δ primary** is the loss of the mean minus that member’s loss, in
the original units. Negative favors the mean. XGBoost produced identical
prediction files across seeds on every split. **All four** covers
seeds 42, 7, 123 and their mean. These repeats provide one result.

<details>
<summary>Airfoil · RMSE, MAE and equal-sweep RMSE in dB ↓</summary>

Equal-sweep RMSE gives each wind-tunnel setting the same weight:
average the within-sweep mean squared errors, then take the square root.

{{#include ../design/ensemble-airfoil.md}}

</details>

<details>
<summary>Spambase · log loss and Brier ↓, accuracy and average precision ↑</summary>

The binary Brier score averages the squared errors of class 1
probabilities. Average precision (AP) keeps tied scores together.

{{#include ../design/ensemble-spam.md}}

</details>

<details>
<summary>Digits · log loss and Brier ↓, accuracy and macro F1 ↑</summary>

Sum the ten squared probability errors per image before averaging
for Brier. Macro F1 averages the F1 scores of all ten digits equally.

{{#include ../design/ensemble-digits.md}}

</details>

Log loss ↓ uses the negative natural log of the true-class probability.
For the benchmark, divide by the row’s probability sum and floor the
result at `f64::EPSILON`. Use the exported probabilities directly for
Brier and the original decimal sound readings for regression. The SDK’s
`Ensemble::evaluate` reads targets as `f32` and floors the averaged
probability at `1e-15` for the log. Last digits may differ.
[Metric definitions](metrics.md)

## Keep the models or reload them?

**Keep these small models in memory.** On 24,608 Digits rows, the
resident mean took **226.82 ms** and peaked at **9.812 MiB**. Reloading
took **260.69 ms** and peaked at **10.594 MiB**. It held just one set
of weights at a time, yet never reduced the process peak in **36**
paired comparisons across the three tasks.

<div class="tr-response tr-paired" data-ensemble-cost role="group" aria-label="Compare load time, prediction time, wall time and peak RAM for three serving modes" hidden>
<template><!--
{{#include ../design/ensemble-cost.json}}
--></template>
</div>

- **Single (S)**: `predict` with seed 42.
- **Resident (R)**: `Ensemble::load` verifies all three files once and
  keeps all three models ready.
- **Stream (D)**: `Ensemble::stream` verifies the files, keeps paths,
  content digests and one profile, and reopens each file for each
  batch. A content change fails the call. Keep the files available.

For 307 Airfoil readings, a batch size of 512 needs three reloads after
verification. Change it to 32 in lesson 33, step 5: ten batches now
need **30 reloads**. CSV prediction encodes each batch once in both
ensemble modes. It writes a new output file only after all rows succeed.

<div class="tr-figures">
<img src="assets/benchmark-ensemble-wall.svg" alt="Median wall time ↓ in ms for validation repeated 32 times. Resident versus single: Airfoil 27.656 vs 19.715, Spambase 97.476 vs 60.613, Digits 226.823 vs 108.894.">
<img src="assets/benchmark-ensemble-ram.svg" alt="Median peak RAM ↓ in MiB on repeated rows. Streaming used more than resident on each dataset: 9.125 vs 8.938, 9.750 vs 9.375, 10.594 vs 9.812.">
</div>

We used one CPU thread, batches of up to 512, the original validation
file and its records repeated 32 times under one header. Repetition tests
throughput; it adds no new quality evidence. Each mode ran in a fresh
process with a new output. After an excluded warm-up per mode, the
order was SRD, RSD, DSR, SDR, RDS, DRS. All 126 outputs matched the
expected CSV bytes.

<details>
<summary>Process medians · milliseconds, peak bytes and MiB ↓</summary>

Load includes initial verification. Predict covers CSV reads, scoring,
reloads and the atomic output write. Wall covers the whole process through
exit. Peak RAM is process-wide maximum resident memory through exit.
One MiB is 1,048,576 bytes.

{{#include ../design/ensemble-serving.md}}

</details>

<details>
<summary>Paired changes · milliseconds, peak bytes and MiB ↓</summary>

Subtract within each round, then take the median. For example, the two
Airfoil prediction medians for 307 rows are 7.328 and 7.300 ms, but
the median **paired** change from Single to Resident is **+0.137 ms**.
Negative values mean a saving.

{{#include ../design/ensemble-deltas.md}}

</details>

## Data, fitting and costs

All three UCI tables are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See [credits, converters and exact split rules](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md).
These were previously studied splits. The three seeds measure changes
in training on the same rows, not differences between samples.

| Data | Train / validation / test | Channels | Width × blocks | Batch | Epoch limit / patience | CPU threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Airfoil](https://doi.org/10.24432/C5VW2C) | 887 / 307 / 309 | 10 | 32 × 2 | 32 | 200 / 25 | 1 |
| [Spambase](https://doi.org/10.24432/C53G6X) | 2,871 / 875 / 855 | 114 | 48 × 1 | 64 | 30 / 5 | 1 |
| [Digits](https://doi.org/10.24432/C50P49) | 3,054 / 769 / 1,797 | 128 | 96 × 2 | 128 | 40 / 6 | 2 |

- **Airfoil** keeps all frequencies of a setting together, with 64, 21
  and 21 sweeps. Inputs are log frequency, angle in degrees, log chord,
  log speed and `ln(displacement thickness / chord)`.
- **Spambase** keeps identical input vectors together. Inputs are 48
  word percentages, six character percentages and three capital-letter
  statistics. Senders may overlap.
- **Digits** counts ink pixels in 64 blocks. Training and validation
  split by input hash. Only the original test set holds out writers.

Fit the means and population scales on training only. Add one missing
flag per feature. Both engines see the same float32 matrices. TabRivet
uses AdamW, learning rate 0.003 and weight decay 0.01. Spambase also
uses dropout 0.1 and gradient clipping at norm 1. Keep the earliest
strictly best validation epoch of each seed, including weaker fits.

The official **XGBoost 3.4.1** CPU reference uses `gbtree`, `hist`,
one thread, eta 0.05, boost from average, 2,000 rounds at most and
patience 50. It selects by validation RMSE or log loss. We average its
three exports separately. These are independent fits; a model such as
[TabM](https://arxiv.org/abs/2410.24210) trains members together.

### What do the three fits cost?

Sum saved model sizes and sequential fit wall times. Report the largest
of three fit peaks. Export cells show **wall ms / peak MiB** for one
fresh process writing the mean predictions. Lower is better. The tree
mean was computed offline, outside the export clock.

{{#include ../design/ensemble-totals.md}}

<details>
<summary>Each fit and export · selected epoch or round, bytes, ms / MiB ↓</summary>

**Best / ran** shows the selected step and the number completed.
The native fit includes CSV preparation and checkpoint writes. The
tree worker starts from prepared matrices for fitting and exporting.
The timing boundaries differ. Use the table to budget each workflow.

{{#include ../design/ensemble-fits.md}}

</details>

## Reproduce the comparison

Apple M5 Pro · macOS 26.4.1 · Rust 1.100.1 · release CPU workers.
After [setup](install.md), replay the bundled exports offline, or run
training and validation with native Rust only:

```sh
cargo xtask ensemble --archive
cargo xtask ensemble --archive --json
cargo xtask ensemble
```

To include the official tree reference and held-out exports, follow
the [XGBoost setup](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#live-xgboost).
Use the printed output folder in the last command.

```sh
cargo xtask ensemble --xgboost PATH --include-test
cargo xtask ensemble --archive runs/ensemble.YOUR_RUN
```

Replay rebuilds the fitted inputs, checks the saved validation choices
and recomputes every score. An independent Rust check matched all
**34,032 numeric fields** of the native mean exports, including class IDs.
[Methods](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/ca907a0/benchmarks/README.md#average-three-predictions)
· [Measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/ca907a0/benchmarks/results/native-ensemble.json)
· [Compressed predictions](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/ca907a0/benchmarks/results/ensemble.csv.gz)
