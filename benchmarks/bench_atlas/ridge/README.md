# Ridge regression for dense and sparse rows

[Eight-split results](scores.md) · [Protocol](protocol.md) · [Aggregate measurements](results.json)

On macOS AArch64, dense fits with at least 128 columns process four rows
together. On Ames the median solve fell from **141.45 to 65.46 ms**, with
the same 299 steps and 5.20 MiB median process peak. All 84 pairs in the
[operator comparison](wide-scores.md) returned identical parameters and
predictions. This measures the Rust solver; the earlier LSQR comparison
used the scalar implementation.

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

## Reproduce the wide operator comparison

Run `python3 -B benchmarks/bench_atlas/ridge/wide.py` to check the
[84 pairs](wide.json) offline. For new measurements, keep the eight
encoded splits above. Use macOS AArch64, Rust 1.100.1 and the pinned
Python environment. Build both workers from `82c5d54`, replacing only
the candidate operator. Use new directories and run one build at a time.

```sh
set -e
builds="$PWD/runs/atlas/ridge-builds"
mkdir "$builds"
for arm in base four; do
  src="$builds/$arm"
  mkdir "$src"
  git archive 82c5d54 | tar -x -C "$src"
  if [ "$arm" = four ]; then
    git show 6b9c47b:src/matrix/ridge/fit.rs > "$src/src/matrix/ridge/fit.rs"
  fi
  cargo build --locked --release -j1 --manifest-path "$src/Cargo.toml" \
    --target-dir "$src/target" --example atlas_ridge
done
"$PY" -B benchmarks/bench_atlas/ridge/wide.py --study runs/atlas/main \
  --builds "$builds" --collect runs/atlas/ridge-wide
python3 -B benchmarks/bench_atlas/ridge/wide.py --input runs/atlas/ridge-wide/wide.json
```

The [protocol](wide.md) sets the threshold and the six alternating
pairs per workload. The collector checks both sources and the input
hashes, including the six synthetic matrices it generates. The narrow
and sparse cases check for slowdowns outside the optimized path.
