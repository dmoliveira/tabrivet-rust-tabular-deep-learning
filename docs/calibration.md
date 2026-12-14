# Prediction intervals and class sets

An Abalone model predicts **8.05 rings** for the first test row. How far
off might it be? Fit a radius on a separate labeled file. Add and subtract
that radius to get a prediction interval.

<figure class="tr-interval">
<figcaption>Abalone · first test row · actual count: 8 rings</figcaption>
<div class="tr-range" aria-hidden="true"></div>
<div class="tr-values"><span>4.70<br>Lower</span><strong>8.05<br>Prediction</strong><span>11.40<br>Upper</span></div>
</figure>

## Keep four splits

1. **Train** the model on `train.csv`.
2. Pick settings and the best epoch on `validation.csv`.
3. Freeze the model. Use `calibration.csv` once to set the cutoff.
4. Measure coverage on `test.csv`. Keep this file out of earlier decisions.

This method is called **split conformal prediction**. Choose a target such
as 90% before looking at the calibration labels. Under exchangeability
(roughly, calibration and future examples can trade places without changing
their joint distribution), coverage is at least the target on average over
calibration and new examples. A specific test set can fall below it.
The target does not apply separately to every row or subgroup. If the
population changes over time, measure coverage again on recent data.

## Predict a range

Run from the source checkout with the [CLI](install.md) on your PATH.
Use new run directories. If you started from the home page, continue
with `predict` after `calibrate`.

```sh
tabrivet train examples/abalone/regression.yaml --run runs/rings
tabrivet calibrate runs/rings/best.safetensors examples/abalone/calibration.csv \
  --coverage 90 -o runs/rings/radius.json
tabrivet predict runs/rings/best.safetensors examples/abalone/test.csv \
  --calibration runs/rings/radius.json -o runs/rings/regions.csv
tabrivet evaluate runs/rings/best.safetensors examples/abalone/test.csv \
  --calibration runs/rings/radius.json
```

The CSV has `prediction,lower,upper`. The bounds include both endpoints.
For each calibration row, the score is the absolute error in **rings**.
With 620 rows, the 559th smallest error gives a radius of about 3.35.
All intervals have the same width. You can also center them on a
[single quantile](recipes.md#estimate-a-percentile); the radius still
comes from absolute errors. For [Poisson counts](recipes.md#predict-a-count),
the lower bound stops at zero, so some intervals can be narrower.

## Vary the width by row

A small shell may have a more predictable ring count than a large one.
Train two models on the same rows: one for the 10th percentile and one
for the 90th. Then use the separate calibration split to reach a **90%
coverage target**. The raw percentiles alone describe the middle 80%.

```sh
cargo tabrivet train examples/abalone/lower.yaml --run runs/low
cargo tabrivet train examples/abalone/upper.yaml --run runs/high
cargo tabrivet calibrate runs/low/best.safetensors examples/abalone/calibration.csv \
  --upper-model runs/high/best.safetensors --coverage 90 -o runs/low/band.json
cargo tabrivet predict runs/low/best.safetensors examples/abalone/test.csv \
  --upper-model runs/high/best.safetensors --calibration runs/low/band.json -o runs/low/regions.csv
cargo tabrivet evaluate runs/low/best.safetensors examples/abalone/test.csv \
  --upper-model runs/high/best.safetensors --calibration runs/low/band.json
```

For each row TabRivet sorts the two estimates in case they cross.
The calibration score is the distance to that range: zero inside and
the distance to the nearest endpoint outside. The selected score expands
both ends by the same amount. It never shrinks a range.

| Abalone test row | Raw range | After adding 0.624 rings on each side | Actual |
| ---: | ---: | ---: | ---: |
| 1 | 6.80–9.70 | 6.17–10.32 | 8 |
| 2 | 8.66–12.78 | 8.03–13.40 | 10 |

`prediction` is the midpoint of the two estimates. It need not equal the
mean or median. Keep the lower model first in all three commands. The
models can have different network sizes, but must share the target, ordered
inputs and fitted preprocessing. The JSON records both model fingerprints.

In Rust, call `low.calibrate_quantiles(&high, path, 256, 90)?` and then
`low.calibrated_quantiles(&high, &cutoff)?`. Both models reuse one encoded
batch. The native CLI also shares one worker pool between them.

## Predict a set of classes

```sh
tabrivet train examples/banknote/classifier.yaml --run runs/notes
tabrivet calibrate runs/notes/best.safetensors examples/banknote/calibration.csv \
  --coverage 90 -o runs/notes/set.json
tabrivet predict runs/notes/best.safetensors examples/banknote/test.csv \
  --calibration runs/notes/set.json -o runs/notes/regions.csv
tabrivet evaluate runs/notes/best.safetensors examples/banknote/test.csv \
  --calibration runs/notes/set.json
```

For binary or multiclass data, the score is `1 − probability of the true
class`. Include each class whose score is at or below the cutoff. This
leaves the original probabilities alone. To adjust the probabilities
themselves, use [temperature scaling](classification.md#adjust-the-probabilities).
Read the three output columns:

- `prediction`: the single highest-probability class.
- `set_size`: how many classes pass the cutoff.
- `classes`: a JSON array of class IDs in ascending order. `[]` means no
  class cleared the cutoff. You might send that row for review. A set
  such as `[0,1]` leaves both answers open.

## Check coverage and size together

Check **coverage against the target** first. At similar coverage,
prefer a narrower interval or a smaller set. One native CPU run with
the bundled settings, seed 42 and a 90% target:

| Test split | Covered | Coverage | Size |
| --- | ---: | ---: | --- |
| Abalone · fixed width | 603 / 664 | 90.81% | Mean width 6.70 rings |
| Abalone · paired quantiles | 600 / 664 | 90.36% | Mean width 5.77 rings |
| Banknote | 187 / 203 | 92.12% | 187 singletons, 16 empty sets |
| [Letters](classification.md#shortlist-three-letters) | 2,718 / 3,010 | 90.30% | 2,750 singletons, 260 empty sets |

On Abalone the paired intervals were narrower on average and missed three
more rows. Serving them takes two forward passes per batch.
On Banknote the top class was correct on all 203 test rows, but 16 of
those probabilities fell short of the stricter set cutoff. This is why
accuracy and set coverage differ. Wide intervals or sets with many labels
can cover almost everything and still be hard to use.

## Use the same files in Rust

```rust,ignore
use tabrivet::{Calibration, Predictor, device::Backend};

fn main() -> anyhow::Result<()> {
    let model = Predictor::load("runs/rings/best.safetensors".as_ref(), Backend::Cpu)?;
    let radius = Calibration::load("runs/rings/radius.json".as_ref())?;
    let view = model.calibrated(&radius)?;
    let x = [0.51, 0.385, 0.145, 0.7665, 0.3985, 0.14, 0.1805].map(Some);
    println!("{:?}", view.predict_mixed(&x, &[Some("I")])?);
    Ok(())
}
```

To create the cutoff in Rust, use `model.calibrate(path, 256, 90)?`.
The calibrated view also supports `predict`, `predict_batch`,
`predict_mixed_batch`, `predict_csv` and `evaluate`. The
[inference-only build](install.md#standalone-cpu-prediction) supports all
of these. Ranking needs a different, group-level approach.

## Details for larger jobs

- The one-based rank is `ceil((n + 1) × coverage_percent / 100)`.
  Use a whole percentage from 1 to 99. If the rank exceeds `n`, add
  calibration examples or lower the target. For 90% you need at least
  nine rows. [Lean checks the index arithmetic](contributing.md#what-lean-checks).
- The CSV is read and scored once. Above 1,048,576 scores the exact
  selection uses a temporary file (8 bytes per row) and four scans of that
  file. The model and input batches have their own memory budgets.
- The JSON includes a checksum and the model and calibration fingerprints.
  A different model or reuse of the exact calibration CSV for coverage
  evaluation is rejected. A training checkpoint also remembers the train
  and validation hashes; a compact `best.safetensors` does not. Check for
  shared rows, entities and duplicates when making your splits.
