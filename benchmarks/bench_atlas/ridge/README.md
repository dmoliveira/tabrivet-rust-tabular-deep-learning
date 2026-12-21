# Ridge regression and classification for dense and sparse rows

[Four classification splits](classification-scores.md) · [Eight regression splits](scores.md) ·
[Regression protocol](protocol.md) · [Regression measurements](results.json)

## Classify a row

On [Cancer and HAR](classification-scores.md), native ridge beat the
scalar network and XGBoost. XGBoost led on Bank and ECG5000. Rust and
scikit-learn’s float64 ridge classifier chose the same class on every
test row. That includes all 22 examples of the last ECG class: neither
model caught any of them. The fit split had just one such example.

```rust
use tabrivet::matrix::{DenseMatrix, ridge::Config};

let x = DenseMatrix::from_flat(1, vec![-1., 1.])?;
let config = Config::new(2.);
let budget = config.classifier_bytes(1, 2)?;
let fit = config.fit_classifier(&x, &[0, 1], 2, budget)?;
let margins = fit.model.decision_function(&x, 32)?;
assert_eq!(margins, [0.5, -0.5, -0.5, 0.5]);
assert_eq!(fit.model.class(&margins[..2])?, 0);
```

* Use consecutive class IDs starting at zero. Each ID must occur in
  training. The largest margin wins, with ties going to the lower ID.
  Margins are uncalibrated. Binary output is `[-margin, margin]` from
  one fit. Multiclass output has one margin per one-vs-rest fit.
* `fit_classifier_sparse` and `decision_function_sparse` work on CSR
  rows directly. Empty rows use the intercepts. Reserve eight bytes
  per row per class for output, in row-major order.
* `classifier_bytes` includes returned models, diagnostics and solver
  buffers. Training generates signed targets as needed. On HAR, six
  classes and 1,122 columns needed **90,048 bytes** beyond the inputs.
  Process RSS also counts the inputs, runtime and other allocations.
* Save the coefficients and intercept of each entry in `models()` in
  order. Restore them with `Ridge::from_parameters` and
  [`RidgeClassifier::from_models`](../../../src/matrix/ridge/classifier.rs).
  Scoring works with `--no-default-features`.

## Predict a continuous target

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

## Repeat the classification comparison

Run `python3 -B benchmarks/bench_atlas/ridge/class_summary.py` to check
the [measurements](classification.json) and [tables](classification-scores.md)
offline. The [protocol](classification.md) fixes the four known holdouts,
solver tolerances, memory limit and decision rules. On HAR, Rust had lower
median fit RSS (52.66 vs 370.86 MiB) but a longer fit (28.38 vs 15.35 s)
and slower 64-row p95 (308.79 vs 44.75 µs). On Bank and ECG5000, Rust
finished training sooner overall even though LSQR spent less time in
the solver. The process clocks include Python startup.

For fresh measurements, use the [data](../README.md#get-one-edition),
[environment](../README.md#rebuild-the-workers) and `study` function from
[Run and inspect](../README.md#run-and-inspect). Keep all four study
folders without `--compact`. If you already compacted them, use a new
root in both `study` and `--study`. Set `TABRIVET_DATA_ROOT` to the
absolute data directory. The measured source was `2389c8c` plus the ten
files below from `d0698a2`. The HAR encoder came from pass 003.

```sh
set -e
study cancer har bank ecg
base="$PWD/runs/atlas"
src="$base/ridge-classes"
encoder="$base/ridge-encoder"
mkdir "$src" "$encoder"
git archive 2389c8c | tar -x -C "$src"
git archive d0698a2 -- src/matrix.rs src/matrix/ridge.rs \
  src/matrix/ridge/classifier.rs src/matrix/ridge/fit.rs src/matrix/ridge/tests.rs \
  benchmarks/native/bench_atlas/ridge.rs benchmarks/bench_atlas/request_clocks.py \
  benchmarks/bench_atlas/ridge/class_control.py benchmarks/bench_atlas/ridge/class_replay.py \
  benchmarks/bench_atlas/ridge/class_summary.py | tar -x -C "$src"
git archive c52ed6f | tar -x -C "$encoder"
cargo build --locked --release -j1 --manifest-path "$encoder/Cargo.toml" \
  --target-dir "$encoder/target" --example atlas_native
cargo build --locked --release -j1 --manifest-path "$src/Cargo.toml" \
  --target-dir "$src/target" --example atlas_ridge
ATLAS_BIN="$encoder/target/release" \
  "$PY" -B "$src/benchmarks/bench_atlas/ridge/class_replay.py" \
  --study "$base/main" --atlas "$BENCH_ATLAS" --data '@data/' \
  --worker "$src/target/release/examples/atlas_ridge" --collect "$base/ridge-pairs"
python3 -B benchmarks/bench_atlas/ridge/class_summary.py \
  --input "$base/ridge-pairs/classification.json"
```

The [collector](class_replay.py) rebuilds HAR from the raw archive and
the original seed-42 model. It checks all 28 input hashes, participant
order and the four old prediction files before comparison. Use fresh
output directories. Keep rows, models, individual predictions and
request traces private.

The first launch stopped at the resource check before testing. The second
passed eight training tests before host memory pressure stopped the
inference build (12.58 s, 190.98 MiB sampled peak). The third passed
eight training tests, two inference tests, two doctests and Clippy.
Cleanup stopped at an unmarked build cache. The fourth launch verified
those checks, built the release, checked both solvers against analytical
examples and matched 14 archived regression cases. All 24 measured fits
and all 15,360 timed requests came from that launch.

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
