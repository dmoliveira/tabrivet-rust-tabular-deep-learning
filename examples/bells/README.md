# One bell, four training rows

These invented durations demonstrate **training-only row weights**.
The single input `bell` is constant. The squared-error optimum is **6 s**
with equal weights and **8 s** when the 10 s take counts three times as
much as the 2 s take. Both validation recordings count equally.

From the repository root:

```sh
cargo tabrivet check examples/bells/weighted.yaml
cargo tabrivet train examples/bells/weighted.yaml --run runs/bells
cargo tabrivet predict runs/bells/latest.safetensors examples/bells/validation.csv -o runs/bells/seconds.csv
```

Compare `last.rmse` with `best.metrics.rmse` (seconds, lower is better).
`plain.yaml` uses all rows equally. `skip.yaml` keeps the two zero-weight
rows together so the first batch consumes input without an optimizer step.

## Change who counts at evaluation

`listeners.csv` adds an invented audience of one for the short take
and three for the long one, and two fixed predictions, 6 and 8 seconds.
The same two validation errors now answer a different question.

```sh
cargo tabrivet score-predictions examples/bells/listeners.csv --target seconds --prediction long
cargo tabrivet score-predictions examples/bells/listeners.csv --target seconds --prediction long --weight-column listeners
cargo tabrivet evaluate runs/bells/latest.safetensors examples/bells/listeners.csv --weight-column listeners
```

For a fixed 8 seconds, RMSE ↓ falls from **√13 ≈ 3.606** seconds per take
to **√7 ≈ 2.646** per listener. Repeat the first two commands with
`--prediction short`: both scores are **3**. The model predicts about
8.003 s, so its weighted score differs slightly from the fixed example.

[Change the weights](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/row-weights.html)
or [read the arithmetic offline](../../docs/row-weights.md).
