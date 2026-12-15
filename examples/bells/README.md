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

[Change the weights](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/row-weights.html)
or [read the arithmetic offline](../../docs/row-weights.md).
