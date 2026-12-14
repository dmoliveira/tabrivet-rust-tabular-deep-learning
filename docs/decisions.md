# When should a classifier raise an alert?

Only **24 of 1,250** test rows show a failure. Always saying “no failure”
would be 98.08% accurate and miss every failure. Suppose a miss costs
ten times as much as a false alarm. Which rule should we use?

<figure class="tr-alerts">
<figcaption>AI4I · 24 failures in the test split</figcaption>
<div><span>Default</span><span class="tr-track" aria-hidden="true"><i style="width:25%"></i></span><b>6 caught</b></div>
<div><span>Cost rule</span><span class="tr-track" aria-hidden="true"><i style="width:79.1667%"></i></span><b>19 caught</b></div>
<p>The new rule caught 13 more failures and raised 10 more false alarms.</p>
</figure>

Run `cargo notebooks decisions` to reproduce the comparison. The
[AI4I data](https://doi.org/10.24432/C5HS5C) simulates a manufacturing
process. We use current readings to detect a failure at the same moment.
This example does not predict how much time is left before a failure.

## 1. Train on the first 6,000 rows

Keep the original order: neighboring temperatures are related. Use five
measurements and the product type. The five failure-mode flags describe
the outcome, so we removed them along with both IDs.

```yaml
{{#include ../examples/maintenance/classifier.yaml}}
```

## 2. Compare class weights on 1,500 validation rows

**Weights change what the model learns.** Compare equal weights with a
fourfold weight for rows whose true class is 1. The [grid](tuning.md)
uses seeds 42, 123 and 7. Select the lowest mean validation log loss.

```yaml
{{#include ../examples/maintenance/grid.yaml}}
```

```sh
cargo tabrivet tune examples/maintenance/classifier.yaml --grid examples/maintenance/grid.yaml --run runs/weights
```

| Training weights | Mean log loss ↓ | Caught at seed 42 | False alarms at seed 42 |
| --- | ---: | ---: | ---: |
| `[1, 1]` | 0.0487 | 12 / 29 | 7 |
| `[1, 4]` | 0.0596 | 18 / 29 | 17 |

Extra weight caught more failures at the usual boundary, but mean log
loss got worse. Keep the equal-weight fit. `report.json` gives the
`selected_model` path for the first declared seed. The commands below
use that path from this native CPU run.

## 3. Set the rule on 1,250 decision rows

**A threshold changes the decision.** Keep the fitted probabilities.
Choose costs before inspecting this split. With these example costs,
minimize `false alarms + 10 × missed failures`.

```sh
cargo tabrivet threshold runs/weights/trial-001/seed-42/best.safetensors examples/maintenance/decision.csv --false-positive-cost 1 --false-negative-cost 10 -o runs/weights/threshold.json
```

Both costs are positive whole numbers and default to 1. The labeled
file must contain both classes. The command compares all distinct raw
scores, including the option of raising no alerts. Equal scores stay
together. Equal costs favor fewer alerts. It reuses the [exact sort](classification.md#check-the-order-of-binary-scores)
for large files.

The selected rule cost 110 units here, compared with 200 by default.
These are selection scores. Save the checksummed `threshold.json` with
its exact model. `min_logit` is an inclusive raw score boundary, **not**
a probability. A `null` boundary means always choose class 0.

## 4. Test once on the final 1,250 rows

```sh
cargo tabrivet evaluate runs/weights/trial-001/seed-42/best.safetensors examples/maintenance/test.csv --threshold runs/weights/threshold.json
cargo tabrivet predict runs/weights/trial-001/seed-42/best.safetensors examples/maintenance/test.csv --threshold runs/weights/threshold.json -o runs/weights/alerts.csv
```

**Precision ↑** asks how many alerts were real. **Recall ↑** asks how
many failures triggered an alert. **Total cost ↓** weighs both kinds of
mistakes at the prices we chose.

| Rule | Misses ↓ | False alarms ↓ | Precision ↑ | Recall ↑ | Total cost ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Never alert | 24 | 0 | — | 0% | 240 |
| Default | 18 | 3 | 66.7% | 25.0% | 183 |
| Selected | 5 | 13 | 59.4% | 79.2% | 63 |

The review queue grew from 9 alerts to 32. The lower cost depends on our
assumed prices and this small set of failures. Check capacity and try new
time windows before using a rule in practice.

`evaluate --threshold` rejects a byte-for-byte copy of the decision CSV.
Keep all splits disjoint yourself. `predict --threshold` accepts unlabeled
rows and writes `prediction,probability_0,probability_1`. A decision can
differ from the most probable class. Run `--detailed` separately to
inspect the original classifier.

## Use the rule in Rust

```rust,ignore
use tabrivet::{Backend, BinaryThreshold, Predictor, Row};

fn main() -> anyhow::Result<()> {
    let path = "runs/weights/trial-001/seed-42/best.safetensors";
    let model = Predictor::load(path.as_ref(), Backend::Cpu)?;
    let rule = BinaryThreshold::load("runs/weights/threshold.json".as_ref())?;
    let detector = model.thresholded(&rule)?;
    let readings = [298.1, 308.6, 1551., 42.8, 0.].map(Some);
    let result = detector.predict(Row::new(&readings, &[Some("M")]))?;
    println!("Alert: {} · p(1): {:.4}", result.prediction, result.probabilities[1]);
    Ok(())
}
```

Use `predict_batch` with a slice of `Row` values, or `predict_csv` for a
file. The [Rust notebook](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/decisions.ipynb)
calls `select_threshold` and `evaluate` directly.
