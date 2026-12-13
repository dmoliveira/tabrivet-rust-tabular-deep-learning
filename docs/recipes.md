# Dataset recipes

Seven datasets ship with the source. Run these commands from the repository
root. [Install the CLI](install.md) to use `tabrivet` below, or replace
`tabrivet` with `cargo run --locked --release --`.

## Try every task

```sh
cargo run --locked --release --example playbook
```

Each run creates a new `runs/playbook.*/` folder. Open a task folder for
`predictions.csv`, `metrics.jsonl`, and the best and latest model files.
The command reports **validation** scores. Add `-- --test` only after you
have chosen the settings. See the [sources, licenses and split code](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md).

| Config under `examples/` | Practice | Train / validation / test |
| --- | --- | --- |
| `iris/binary.toml` | Estimate the probability of virginica | 90 / 30 / 30 |
| `iris/multiclass.toml` | [Predict one of three species](quickstart.md) | 90 / 30 / 30 |
| `wine/classifier.yaml` | [Extract vectors from 13 measurements](embeddings.md) | 109 / 35 / 34 |
| `mpg/regression.yaml` | Predict city fuel economy | 280 / 58 / 60 |
| `mpg/quantile.yaml` | Estimate an upper percentile | 280 / 58 / 60 |
| `cars/classifier.yaml` | Classify categorical inputs | 1,152 / 288 / 288 |
| `cars/ranking.yaml` | [Order options within a search](ranking.md) | 32 / 8 / 8 queries |
| `shelf/recommend.yaml` | [Personalize a reading list](ranking.md#recommend-books) | 12 / 3 / 3 visits |

Two more recipes reserve a separate labeled split for calibration.
They also write `calibration.json` and `regions.csv`. With `--test` you
get a coverage report for each.

| Config under `examples/` | Practice | Train / validation / calibration / test |
| --- | --- | --- |
| `abalone/regression.yaml` | [Predict a range of ring counts](calibration.md) | 2,440 / 453 / 620 / 664 |
| `banknote/classifier.yaml` | [Find plausible classes](calibration.md#predict-a-set-of-classes) | 829 / 151 / 189 / 203 |

## Predict a number

The Auto MPG split uses model years 1970–78 for training, 1979–80 for
validation and 1981–82 for testing. Some cars lack a horsepower value.
`origin` is a code, so we treat it as a category.

```sh
tabrivet check examples/mpg/regression.yaml
tabrivet train examples/mpg/regression.yaml --run runs/economy
tabrivet evaluate runs/economy/best.safetensors examples/mpg/validation.csv
tabrivet importance runs/economy/best.safetensors examples/mpg/validation.csv
```

Use MAE for the average size of a miss in miles per gallon. RMSE gives
large misses more weight. Compare against always predicting the training
mean before adding more layers.

## Estimate a percentile

```sh
tabrivet train examples/mpg/quantile.yaml --run runs/upper
tabrivet evaluate runs/upper/best.safetensors examples/mpg/validation.csv
```

`quantile: 0.9` fits a conditional 90th percentile. A prediction of 30 mpg
should put about 90% of comparable observations at or below 30. Check
`coverage`, the fraction actually at or below the prediction. At 0.9, the
pinball loss charges 0.9 per unit of underprediction and 0.1 per unit of
overprediction. Lower loss selects the model.

On one native CPU run the test coverage was **51/60 (85%)**. Later cars
can differ from the training years. A target percentile is not a coverage
guarantee. For a lower bound, fit another model with a smaller quantile
and check whether the predictions cross.

## Classify text categories

```sh
tabrivet train examples/cars/classifier.yaml --run runs/grades
tabrivet predict runs/grades/best.safetensors examples/cars/validation.csv \
  --output runs/grades/probabilities.csv
```

All six inputs are categorical. Class IDs 0, 1, 2 and 3 stand for
unacceptable, acceptable, good and very good. Car Evaluation labels come
from a decision rule. Use `ranking.yaml` on the same split when order is
what matters.

## Go larger

Use `cargo xtask bike` to download and verify the [hourly Bike Sharing data](evaluation.md#reproduction-record).
For a controlled load test, [generate a million rows and verify a restart](scale.md).
