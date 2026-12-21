# Predict an explicit rating in Rust

[MovieLens 100K results](scores.md) · [Protocol](protocol.md) · [Aggregate measurements](ratings.json)

[Unseen movies](cold-items-scores.md) · [Whole-movie holdouts](cold-items.md) · [Genre measurements](cold-items.json)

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

## Estimate a rating before a movie has ratings

For an unseen movie, the factor model knows the viewer’s usual rating
but has no movie vector. `ColdItems` adds the viewer’s average offset for
the new movie’s tags. Use it only for missing items. Keep scoring known
items with the factor model.

Continue the two-viewer example above. The first movie has both tags,
the second has just tag 1. The new movie has only tag 0.

```rust
use tabrivet::ranking::ratings::ColdItems;

let tags: &[&[u32]] = &[&[0, 1], &[1]]; // training item order
let bytes = ColdItems::fit_bytes(2, 2)?;
let cold = ColdItems::fit(&fit.model, &train, tags, 2, 10., bytes)?;
let prediction = cold.predict(0, &[0])?;
assert_eq!(cold.predict(0, &[])?, fit.model.predict(0, u32::MAX)?);
let (tag_count, table) = cold.parameters();
let restored = ColdItems::from_parameters(tag_count, table.to_vec())?;
assert_eq!(restored.predict(0, &[0])?, prediction);
```

Use the original training ratings and sorted, distinct tag IDs. For each
tag, `10.` gives the overall offset the weight of ten ratings. If the
viewer has never rated that tag, the overall offset applies. To use the
overall offsets for every viewer, call `predict_global`. The user and tag
maps and saved table suffice for serving new items. For 943 users and
19 tags, fitting needs 226,560 bytes for the table and temporary counts.

**How much does it help?** In the [blocked comparison](cold-items-scores.md),
we removed whole movies from training and validation. Every one of the
20,000 official test ratings was a new-movie prediction once per seed.
Personal genres lowered mean pooled RMSE from **1.08158 to 1.04890**
against the viewer’s base alone. The pooled result hides individual
losses: 120–124 of 459 viewers had higher mean squared error per seed.
Building the table took a median 0.742 ms. Warm batch-64 p95 rose from
0.209 to 0.334 µs.

On the ordinary split, only 36 of 20,000 ratings needed a fallback.
Their mean RMSE fell from 1.25213 to 1.17290. Across the **whole test**,
the change was much smaller: 0.943831 to 0.943648. For each seed, replace
the 36 cold squared errors in the original total, divide by 20,000 and
take the square root before averaging the three RMSEs.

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

## Repeat the unseen-movie comparison

Reuse the noncompact `movies` directory above. Set `TABRIVET_DATA_ROOT`
to the absolute directory containing `raw/`. The first command checks the
published tables offline. The collector needs the original 4,924,029-byte
ZIP and a new private destination.

```sh
python3 -B benchmarks/bench_atlas/ratings/cold_summary.py
cargo build --locked --release -j1 --example atlas_ratings
"$PY" -B benchmarks/bench_atlas/ratings/cold_replay.py \
  --study runs/atlas/main --archive '@data/raw/movies/ml-100k/movies.zip' \
  --worker target/release/examples/atlas_ratings --collect runs/atlas/cold-items
python3 -B benchmarks/bench_atlas/ratings/cold_summary.py \
  --input runs/atlas/cold-items/cold-items.json
```

The run used Rust 1.100.1 at `e11c230` with the eight SDK, test, worker
and collector files from `ead417a` and `cf94b27`. To recreate those sources,
apply those two commits in order to a checkout of `e11c230`. The worker
ran with one thread, a 768 MiB collection limit and a 1,024 MiB disk
reserve. The [collector](cold_replay.py) checks all 18 selected fits
against separately reconstructed validation and test predictions. The
largest absolute error was below 6 × 10⁻¹⁵. All six models in the earlier
bias and factor comparison also reproduced byte for byte.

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
