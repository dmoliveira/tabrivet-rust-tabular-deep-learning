# Local comparison protocol

Freeze these settings before asking for test scores. This optional Python
script runs the competitors and calls the Rust CLI as a separate process.
Python is unnecessary for TabRivet training, inference and its required tests.

```sh
make bootstrap
make bike
uv run --python 3.12 benchmarks/bike_reference.py
```

Use the 13,003 training records and 2,208 validation records prepared by
`examples/bike.rs`. Run each estimator with seeds 7, 41 and 2026 on the same
61 input features, on CPU with one compute thread. All select by validation
RMSE. Each tree library has a ceiling of 2,000 rounds, learning rate 0.05
and early stopping after 50 rounds without improvement. Use its own remaining
defaults. TabRivet uses the checked-in 64-wide, one-block recipe with up to
80 epochs and patience 10. It standardizes columns from the training data
and adds a missing flag for each feature. Report each seed and median RMSE
and MAE on the original rental counts.

Once the settings are fixed, add `--include-test` to also score the final
2,168 rows. No estimator sees those labels during fitting. Treat this result
as one historical test period, not a tuning objective. Further tuning calls
for new validation windows or a different independent benchmark. This protocol
does not equalize training time or perform a hyperparameter sweep.

[Source, attribution and splits](../docs/evaluation.md)

## Native checks

- [Bike Sharing scores](results/bike-2026-12-13.csv) cover every seed,
  model, validation window and test window used above.
- [Inference timings](results/inference-2026-12-13.csv) record one row per
  process and batch size. Run the [latency example](../docs/predict.md#in-process-latency)
  three times, starting a fresh process each time. On macOS use
  `/usr/bin/time -l target/release/examples/latency MODEL --iterations 20000`
  to record peak process memory separately from the Rust timings.
