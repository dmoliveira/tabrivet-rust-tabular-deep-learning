# Which rows should count more?

Suppose you need **one duration** for a bell sound. Four recordings last
6, 6, 2 and 10 seconds. The first two are rehearsals. The sound designer
cares three times as much about matching the long take as the short one.
Should you choose **6 seconds** or **8**?

<img class="tr-cover" src="assets/row-weights.webp" width="1200" height="400" alt="A brass balance tips toward three orange cubes opposite a single cube.">

## Change one weight

The [invented training CSV](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/bells/train.csv)
uses `bell` as the only input. It is always 1, so the network has to
predict the same duration for every row.

```csv
{{#include ../examples/bells/train.csv}}
```

With squared error, the best constant is the mean. Give all four
recordings equal weight and you get **6 s**. Use `share` and you get
**8 s**: the 2 s take gets 25% of the weight and the 10 s take gets 75%.
The rehearsals contribute zero to the loss.

Try lowering the long take’s weight to **0.5**. Then set both weights to
zero. The calculator shows the exact answer for one full batch. It uses
two separate validation recordings, **3 and 9 s**, to check the answer.

<div class="tr-response" data-bells hidden></div>

At **6 s** both validation errors are 3 s. At **8 s** they are 5 s and
1 s. Validation **RMSE ↓** (lower is better) goes from **3.00** to
**√((25 + 1) / 2) ≈ 3.61 s**. The weighted training objective improved,
but the two validation recordings still count equally.

What if three people heard the longer recording and only one heard
the shorter one? [Give each listener one vote](weighted-evaluation.md)
when you evaluate the saved model. At 8 s the RMSE falls to **2.65 s**.

## Run the experiment

Run these commands once from the repository root with fresh output paths:

```sh
{{#include ../design/start.txt:bells}}
```

Open both `seconds.csv` files. The commands score `latest.safetensors`
to show where training ended. Here is what we measured with native Rust
on CPU, one thread, seed 42:

| Fit and file | Epoch | Prediction | Validation RMSE ↓ |
| --- | ---: | ---: | ---: |
| Equal · latest | 120 | 6.000 s | 3.000 s |
| Weighted · latest | 120 | 8.003 s | 3.607 s |
| Weighted · best | 1 | 6.211 s | 3.007 s |

The weighted run ended near the optimum we calculated. For deployment,
`best.safetensors` uses the **lowest unweighted validation error**. That
was the first epoch here. These six invented observations illustrate the
arithmetic; use a separate test set to estimate quality on real data.

<details>
<summary>See the complete weighted YAML</summary>

```yaml
{{#include ../examples/bells/weighted.yaml}}
```

`plain.yaml` omits `weight_column`. Both recipes use the same files and
turn off early stopping to show all 120 updates. A width of two with zero
residual blocks is enough for this example.

</details>

## Use your own CSV

1. Add a column such as `share` to **training only**. Use `0` or a value
   from `0.000001` through `1000000`. Every row needs a number and at least
   one row needs a positive weight. Rescale all weights together if needed.
2. Under `training`, set `weight_column: share` in YAML or
   `weight_column = "share"` in TOML. Keep the name out of your target and
   input lists. `init --infer --weight-column share` excludes it for you.
3. Run `check` and read `row_weights`. Review the zero count, smallest
   positive weight and maximum. For classification, `positive_by_class`
   counts rows with nonzero weight for each class ID. A class with zero
   here has no positive-weight examples to learn from.

`effective_rows` describes how concentrated the CSV weights are. Compute
`(sum of weights)² / sum of squared weights`. For the bell, that’s
`2² / (0.5² + 1.5²) = 1.6`. Equal positive weights give the number of
positive rows. This summary comes **before** class weighting and batching.
See how [balancing news sections](sections.md) brings 172,530 training
visitors down to about 47,275 effective rows.

### Rust SDK

Run `cargo run --locked --example row_weights` from the repository root.
It trains in a temporary directory and prints the final prediction for one bell.

```rust,ignore
{{#include ../examples/row_weights.rs:2:}}
```

Use `data::inspect_from` to check new rows against a frozen profile.
The column lives in `Training`, outside the prediction schema. The
exported model needs only the original inputs.

## What happens inside a batch?

**Multiply, then divide once.** Each row’s loss and gradient get the same
share: `row weight × class weight / sum of those products in the batch`.
An omitted factor is 1. For example, labels 0 and 1 with row weights
`[2, 0.5]` and [class weights](config.md#regularization-and-optimization)
`[1, 8]` give products `[2, 4]`. The two shares are **⅓ and ⅔**. The
original label picks the class weight even with label smoothing.

- **Batch size matters.** Multiplying all weights by 10 cancels in the
  fraction. So does any positive weight in a one-row batch. Two batches
  with different total weights still get one update each. Shuffling can
  change which rows meet.
- **Zero weight keeps the row.** All rows still determine numeric scales,
  categorical levels and the initial Poisson mean. In the bell example
  the fitted target standard deviation is **√8 s**. Removing the two
  rehearsals would change it to **4 s**. Zero-weight rows also occupy
  shuffle and dropout positions. Remove a row from the CSV if it should
  have no role at all.
- **Zero total skips an update.** In `skip.yaml`, batches have two rows
  and the shuffle block contains one batch. The two rehearsals form the
  first batch. The report shows **4 rows, 1 skipped batch, 1 update**.
  AdamW moments, decay, dropout and the learning-rate schedule advance
  only on the update. A completely zero-weight training file fails `check`.

Works with tabular `train`, `fit` and `tune` for squared error, Huber,
quantile, Poisson and binary or multiclass classification. A weight
changes the cost of an error. It does not adjust a Poisson rate for time
at risk. Ranking would need a rule for whole queries or pairs and rejects
this setting. Text classifiers and history counts use separate trainers.

[Resume a weighted run](training.md#pausing-work) ·
[Calculate memory use](scale.md#size-a-shuffle-block) ·
[Compare settings across seeds](tuning.md#design-your-own-grid)
