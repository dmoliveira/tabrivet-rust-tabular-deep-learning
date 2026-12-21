# Predict an explicit rating in Rust

[MovieLens 100K results](scores.md) · [Protocol](protocol.md) · [Aggregate measurements](ratings.json)

Use `ranking::ratings` when you observe scores for some user–item pairs.
Start with zero factors to learn the fit mean and two biases. With factors,
the model also learns which items each user tends to rate more highly.
Missing pairs contribute no training examples. Repeated observations
each count once per epoch.

On the official MovieLens `u1.test`, 24 factors reduced mean RMSE from
**0.95779** with biases alone to **0.94383**. Median fit time rose
from **32.70 to 118.33 ms** and the saved model grew from 50 to 1,283 KiB.
The gain came from known movies. On the 36 ratings of unseen movies,
the factor model lost to biases alone on each seed.

```rust
use tabrivet::ranking::ratings::{Config, Model, Rating};

let train = [
    Rating { user: 0, item: 0, value: 5. },
    Rating { user: 0, item: 1, value: 3. },
    Rating { user: 1, item: 1, value: 1. },
];
let valid = [Rating { user: 1, item: 0, value: 3. }];
let cfg = Config::new(4, 42);
let bytes = cfg.fit_bytes((2, 2), train.len())?;
let fit = cfg.fit((2, 2), &train, &valid, bytes)?;
let (mean, factors, users, items) = fit.model.parameters();
let restored = Model::from_parameters(mean, factors, users.to_vec(), items.to_vec())?;
let score = restored.predict(1, 0)?;
assert_eq!(score, fit.model.predict(1, 0)?);
assert_eq!(restored.predict(u32::MAX, u32::MAX)?, 3.);
```

* Map external IDs to consecutive `u32` values using **training rows
  only**. Keep the two ID maps with the parameters. Pass `u32::MAX`
  for an unknown ID. A new user gets the fit mean plus the known
  item's bias. An unseen movie gets the mean plus the user's bias.
  Predictions are unbounded.
* `fit_bytes` budgets two copies of the parameter tables, the shuffle
  indices and validation history. It excludes input rows, spare capacity
  and runtime overhead. With 943 users, 1,622 movies, 68,000 ratings,
  40 epochs and 24 factors it requires **1,298,320 bytes**. The
  [trainer](../../../src/ranking/ratings/fit.rs) visits observed entries
  without allocating a user-by-movie matrix.
* Select `fit.best_epoch` on validation RMSE. Ties keep the earlier epoch.
  The [model](../../../src/ranking/ratings.rs) already contains that
  checkpoint. Its rows are stored as `[bias, factor_1, …, factor_k]`.
  Restoring and scoring work with `--no-default-features`.

## Repeat the MovieLens comparison

The first command checks the published report offline. For fresh fits use
the [pinned environment](../README.md#rebuild-the-workers) and the `study`
function from [Run and inspect](../README.md#run-and-inspect). Keep the
noncompact `movies` directory for the ordered CSVs, labels and all seven
baseline score files. If it already exists, skip `study movies`.

```sh
python3 -B benchmarks/bench_atlas/ratings/summary.py
study movies
cargo build --locked --release -j1 --example atlas_ratings
"$PY" -B benchmarks/bench_atlas/ratings/replay.py --study runs/atlas/main \
  --worker target/release/examples/atlas_ratings --collect runs/atlas/ratings
python3 -B benchmarks/bench_atlas/ratings/summary.py \
  --input runs/atlas/ratings/ratings.json
```

Use a new private output directory. If you ran the full schedule with
`--compact`, prepare `movies` in a fresh study directory by changing
`runs/atlas/main` in **both** the shell function and `--study`.
The [collector](replay.py) checks all
100,000 distinct pairs, builds fit-only maps, and passes only the fit and
validation labels to the [Rust worker](../../native/bench_atlas/ratings.rs).
The official `u1.test` contains ratings for 459 users. Its NDCG@10 compares
movies they rated in that test, so it cannot establish catalogue recall.
Keep the licensed data, identifiers, weights and individual scores local.

## Measurement record

The run used the [frozen protocol](protocol.md), the
[ratings SDK](../../../src/ranking/ratings.rs), Rust 1.100.1 and the
[worker and collector at `ff5b4bf`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/ff5b4bfb4a722f7fa77503633ccff64a895ee14b/benchmarks/bench_atlas/ratings).
The measurement checkout still carried the alpha.1 package version.
The alpha.2 release changed that version in the manifest and lockfile;
the SDK, worker and dependency versions match. The aggregate records the
exact executable hash. A local build may produce different bytes.

Two launches stopped before running any checks: the first at the resource
guard, the second when admission timed out. Six training tests, two
inference tests and a doctest passed on the third launch. Clippy then
flagged the worker's fixed-width chunk reader. After that fix, host
pressure stopped linting after 91.57 seconds. The final launch waited for
240 seconds of normal pressure, passed Clippy, built the release worker
and ran all six fresh fits. No earlier launch contributed a measurement.
