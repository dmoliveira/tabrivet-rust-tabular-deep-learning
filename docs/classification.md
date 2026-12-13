# Where did the classifier go wrong?

The [first classifier](quickstart.md) got 28 of 30 flowers right. Were
the two errors spread across species? Use `--detailed` to see the counts
behind the score.

```sh
tabrivet evaluate runs/flowers/best.safetensors examples/iris/test.csv --detailed
```

## Read the confusion matrix

In `confusion_matrix`, a **row is the true class** and a **column is the
predicted class**. Class IDs start at zero. Here is one native CPU result
with the bundled settings.

<figure class="tr-matrix">
<table>
<caption>Iris · 30 test flowers</caption>
<thead><tr><th scope="col">Actual ↓<br>Predicted →</th><th scope="col">Setosa</th><th scope="col">Versicolor</th><th scope="col">Virginica</th></tr></thead>
<tbody>
<tr><th scope="row">Setosa</th><td class="hit">10</td><td>0</td><td>0</td></tr>
<tr><th scope="row">Versicolor</th><td>0</td><td class="hit">8</td><td class="miss">2</td></tr>
<tr><th scope="row">Virginica</th><td>0</td><td>0</td><td class="hit">10</td></tr>
</tbody>
</table>
<figcaption>Correct answers are on the diagonal. Both mistakes were versicolor flowers labeled virginica.</figcaption>
</figure>

Read `per_class` for virginica (ID 2):

- **Support**: 10 flowers were actually virginica.
- **Recall**: we found all 10, so recall was 10/10 = 100%.
- **Precision**: only 10 of the 12 predicted virginicas were correct,
  so precision was 10/12 ≈ 83%.
- **F1** combines precision and recall. Macro F1 averages across all
  configured classes. A class with no examples or predictions gets zero F1.

Precision or recall is `null` when its denominator is zero.
`balanced_accuracy` averages recall over classes present in the CSV.
It gives a rare class the same weight as a common one.

## Check the order of binary scores

```sh
tabrivet train examples/iris/binary.toml --run runs/virginica
tabrivet evaluate runs/virginica/best.safetensors examples/iris/test.csv --detailed
```

Here, class 1 means virginica. On the 30 test rows, ROC AUC and average
precision both reached 1.0, yet the model still made two mistakes. All
positives ranked above all negatives, but two negatives also scored above
the 0.5 probability boundary. Decide on any custom boundary using validation
data, before scoring a test set.

| Field | What it measures | When it is `null` |
| --- | --- | --- |
| `roc_auc` | Fraction of positive–negative pairs in the right order. A tie gets half credit. | Either class is absent |
| `average_precision` | Precision at each distinct score, weighted by the increase in recall | No positive rows |

Both fields are `null` for multiclass models. The binary calculation orders
the raw scores before converting them to probabilities. This preserves
differences near 0 and 1. Ties enter the calculation together.

## Can you trust the probabilities?

Look at `confidence_bins`. For each row the highest probability is the
model’s confidence. In the binary run, 24 flowers had at least 90%
confidence. Their mean confidence was 98.6% and all 24 were correct.
Small bins are noisy; use more data before drawing conclusions.

- `expected_calibration_error` averages the absolute gap between confidence
  and accuracy across ten equal-width bands, weighted by row count. Only
  occupied bands appear. The final band includes 1.0.
- `brier_score` is the mean squared error of the class 1 probability.
  For multiclass it sums the squared errors of all probabilities per row
  before averaging. Lower is better for both metrics.

These numbers describe probability quality. To return several possible
answers per row, see [prediction sets](calibration.md#predict-a-set-of-classes).

## Use the report in Rust

```rust,ignore
use tabrivet::{Backend, Predictor};

fn main() -> anyhow::Result<()> {
    let model = Predictor::load("runs/flowers/best.safetensors".as_ref(), Backend::Cpu)?;
    let report = model.classification_report("examples/iris/test.csv".as_ref(), 256)?;
    for c in &report.per_class {
        println!("class {}: {} rows, F1 {:.3}", c.class, c.support, c.f1);
    }
    Ok(())
}
```

The report reads the CSV once. Binary ranking uses an 8 MiB score buffer
and merges sorted temporary files above 1,048,576 rows. Allow up to 16
bytes of temporary disk space per row during merges. Standard `evaluate`
and training use the smaller summary without sorting; validation still
selects the lowest log loss.
