# 🚏 How long until the bus?

These are invented waits in minutes. Start at the repository root.
The `forecast` column always says **4 minutes**. It misses by **1** on
each of eight trips at Market and by **7** on the only trip at Hill.

```sh
cargo tabrivet score-predictions examples/stops/train.csv --target minutes --prediction forecast
cargo tabrivet score-predictions examples/stops/train.csv --target minutes --prediction forecast --weight-column share
```

| How do we combine errors? | RMSE ↓ in minutes |
| --- | ---: |
| Pool the nine trips | √((8 × 1² + 7²) / 9) ≈ 2.517 |
| Average the two stop RMSEs | (1 + 7) / 2 = 4 |
| Pool with total weight one per stop | √((1² + 7²) / 2) = 5 |

Now replace the fixed forecast with **two trained models**:

```sh
cargo tabrivet cross-validate examples/stops/wait.yaml --group stop --folds 2 --weight-column share --run runs/stops
cargo notebooks stops
```

Each model uses only `rain` (0 dry, 1 rainy). One trains at Hill and
predicts at Market; the other does the reverse. Both choose an epoch
using [Bridge](selection.csv). The `share` column affects only the
extra weighted scores. Compare `pooled`, `equal_fold` and
`weighted.pooled` in `runs/stops/report.json`.

With only one training row on one side, these fits illustrate the file
roles and the arithmetic. [Try a larger grouped example](../../docs/folds.md)
to measure performance on new people.
