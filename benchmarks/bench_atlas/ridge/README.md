# Ridge regression for dense and sparse rows

[Eight-split results](scores.md) · [Protocol](protocol.md) · [Aggregate measurements](results.json)

Use a linear baseline when a continuous target may extrapolate beyond the
training groups. Ridge shrinks the slopes while leaving the intercept free.
Choose the penalty using training and validation data. `alpha` applies to
the **sum** of squared errors, so the same value means less shrinkage when
you double the number of rows.

```rust
use tabrivet::matrix::{CsrMatrix, DenseMatrix, ridge::Config};

// Three shoppers, two product columns. The first shopper has no purchases.
let purchases = CsrMatrix::from_triplets(3, 2, [(1, 0, 1.), (2, 1, 2.)])?;
let config = Config::new(1.);
let budget = config.fit_bytes(purchases.shape().1)?;
let fit = config.fit_sparse(&purchases, &[1., 3., 5.], budget)?;
let query = DenseMatrix::from_flat(2, vec![0., 0., 1., 2.])?;
let predictions = fit.model.predict(&query, 16)?;
assert_eq!(predictions[0], fit.model.intercept());
assert!(predictions[1] > predictions[0]);
```

* `Config::fit` and `fit_sparse` use float32 inputs and targets. They
  allocate five float64 vectors of feature width, including the returned
  coefficients. MovieLens’s 2,569 columns need 102,760 bytes of numeric
  buffers in addition to the input. No dense copy of the sparse matrix.
* Defaults: tolerance `1e-8`, at most 1,024 conjugate-gradient steps.
  `Fit::relative_residual` measures how close the solution is to satisfying
  the normal equations. A small residual does not imply low test error.
  The solver returns an error on non-convergence. Scale mismatched features
  using fit-only statistics before increasing the iteration limit.
* `Ridge::from_parameters(coefficients, intercept)` restores saved
  coefficients in their original feature order. `predict` and
  `predict_sparse` both return `Vec<f64>` and require eight bytes per
  output. Both work with `--no-default-features`.

## Repeat the comparison

Check the published tables without the datasets using
`python3 -B benchmarks/bench_atlas/ridge/summary.py`. The measured workers
ran on an Apple M5 Pro with 64 GiB of RAM, macOS 26.4.1 and Rust 1.100.1.
The [Rust solver](../../../src/matrix/ridge.rs) was introduced at `f0626dd`;
the [collector](replay.py) and [LSQR control](control.py) are from `92cfacb`.

Use the [pinned tools and data](../README.md#get-one-edition). Follow the
[worker build](../README.md#rebuild-the-workers) and define `study` as in
[Run and inspect](../README.md#run-and-inspect). Keep the encoded files
by omitting `--compact` for these splits. Run the comparison by itself
on a shared CPU host and use a new output directory.

```sh
study movies bike housing concrete mixtures energy_heat energy_cool ames
cargo build --locked --release -j1 --example atlas_ridge
"$PY" -B benchmarks/bench_atlas/ridge/replay.py runs/atlas/main \
  runs/atlas/ridge-replay target/release/examples/atlas_ridge
python3 -B benchmarks/bench_atlas/ridge/summary.py \
  --input runs/atlas/ridge-replay/results.json
```

The [protocol](protocol.md) fixes the schedules, tolerances and comparison
rules. The collector checks every input against the original study before
training. Only the aggregate JSON and generated report are public. Keep
the local files private, including per-row outputs and MovieLens data.
