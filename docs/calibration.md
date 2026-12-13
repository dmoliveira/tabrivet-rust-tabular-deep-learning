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
leaves the original probabilities alone. Read the three output columns:

- `prediction`: the single highest-probability class.
- `set_size`: how many classes pass the cutoff.
- `classes`: a JSON array of class IDs in ascending order. `[]` means no
  class cleared the cutoff. You might send that row for review. A set
  such as `[0,1]` leaves both answers open.

## Check coverage and size together

One native CPU run with the bundled settings, seed 42 and a 90% target:

| Test split | Covered | Coverage | Size |
| --- | ---: | ---: | --- |
| Abalone | 603 / 664 | 90.81% | Mean width 6.70 rings |
| Banknote | 187 / 203 | 92.12% | 187 singletons, 16 empty sets |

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
