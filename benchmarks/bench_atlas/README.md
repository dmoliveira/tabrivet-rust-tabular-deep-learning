# Bench Atlas · what changes the result?

[Interactive comparison](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/bench-atlas.html) ·
[Scores, time and RAM](scores.md) · [50 sources](scores.md#catalogue-coverage) ·
[Per-fit aggregates](results.json) · [In-place serving](direct.md) ·
[Width 64 on Apple silicon](width64/) · [32 vs 64 units](compact-scores.md) ·
[Wide batch protocol](panels/protocol.md) ·
[Test sample sensitivity](sensitivity-scores.md) · [IEEE-CIS fraud](ieee-scores.md) ·
[Olist deliveries](olist-scores.md) ·
[Four weeks for labels](olist-wait-scores.md) ·
[Fixed purchase dates](olist-controls-scores.md) ·
[Olist numeric ramps](olist-ramps-scores.md) ·
[Choosing the encoding on validation](encoding-choice-scores.md) ·
[Retraining across versions](refit-scores.md) · [Ramps on expanded inputs](combined-scores.md) ·
[Sparse text fit budgets and memory](sparse/scores.md) ·
[Ridge regression](ridge/scores.md) · [Ridge classification](ridge/classification-scores.md) ·
[Rust ridge examples](ridge/) ·
[Predict a rating in Rust](../../docs/ranking.md#predict-a-star-rating) ·
[MovieLens biases vs factors](ratings/scores.md) · [Unseen movies](ratings/cold-items-scores.md) ·
[Rust rating examples and replay](ratings/) ·
[ESC-50 training percentile protocol](percentiles/protocol.md) ·
[Notebook](compare.ipynb) · [Full pass reports and replay instructions](cycles/) ·
[TabRivet vs XGBoost and sklearn](cycles/engines.md) ·
[Warm batches vs full test exports](cycles/exports.md) ·
[Recommendation quality and time by route](cycles/recommendations.md) ·
[OTTO repeat and new-product hits](cycles/sessions.md) ·
[Recurring costs and prediction changes](cycles/trends.md)

Try **Forest Cover** first. Numeric ramps raised TabRivet accuracy from
85.99% to 90.32%, but increased median training time from 17.41 to 31.72 s.
On **Bank**, the gain was just 0.00309 average precision and trees still led.
The [paired changes](scores.md#paired-changes) show every attempted recipe,
including the ones that lost to a reference.

## Scope

* **28 sources, 34 supervised splits, 196 fits.** All twelve prepared
  exports, a second Concrete split, both Energy targets and all five ESC-50
  folds. Each split compares TabRivet `7ed8b30`, XGBoost 3.4.1 and
  scikit-learn 1.8.0. The [prepared](../bench-atlas-protocol.md) and
  [additional](extras.md) tracks use three seeds; the [scale](scale.md)
  and [sensor](sensors.md) screen uses one. The [follow-up](followup.md)
  adds 31 fits on five previously seen tests. They need fresh holdouts
  before deployment decisions. No pooled leaderboard across units or folds.
* **Eight further sources with native work.** [HIGGS](../atlas_higgs/)
  has a separate three-engine pilot and an [exploratory dense run](scores.md#higgs-dense-follow-up)
  on the same 11 million rows. See the [memory and disk replay](../atlas_higgs/memory-scores.md)
  and the [44.5% native worker memory saving](../atlas_higgs/layout-scores.md).
  [Amazon and RetailRocket](../atlas_events/) and their
  [cross-visit comparison](../atlas_events/history-scores.md),
  [OTTO](../atlas_temporal/session.md) and its [next-item replay](../atlas_temporal/successors-scores.md),
  [SciFact](../scifact/),
  [SIFT and GloVe](../atlas_vectors/) test retrieval and recommendations;
  [RCV1](../atlas_stream/native.md) tests inference on reference centroids.
* **Eight reference-only sources.** [Six specialist workloads](../atlas_special/),
  [Criteo Uplift](../atlas_stream/) and [M5](../atlas_temporal/) have different
  tasks and clocks. The HIGGS streaming control and RelBench logistic
  control reuse sources already counted. Digits includes an independent
  archive check of 240 initializations and a fresh reference replay.
* **Five parser checks and one missing archive.** [One Click Logs shard](../atlas_temporal/click.json)
  has 1,529,035 rows. [Four samples](samples.json) cover Camelyon17
  metadata, Speech Commands test PCM, COCO validation annotations and an
  MVTec bottle PNG/mask pair. MSLR-WEB10K was unavailable. None of these
  six contributes a quality score. “Full” here means the specified workload
  on the cached edition, not every optional table or a hidden competition test.

## Check the report without datasets

From this checkout, Python 3.11+ with the standard library is enough:

```sh
python3 -B benchmarks/bench_atlas/report.py
python3 -B benchmarks/bench_atlas/encoding_choice.py
python3 -B benchmarks/bench_atlas/width64/summary.py
python3 -B benchmarks/bench_atlas/compact_report.py
python3 -B benchmarks/bench_atlas/sensitivity_report.py
python3 -B benchmarks/bench_atlas/ieee_report.py
python3 -B benchmarks/bench_atlas/olist_report.py
python3 -B benchmarks/bench_atlas/label_audit.py
python3 -B benchmarks/bench_atlas/olist_wait_report.py
python3 -B benchmarks/bench_atlas/olist_controls_report.py
python3 -B benchmarks/bench_atlas/olist_ramps_report.py
python3 -B benchmarks/bench_atlas/refit_report.py
python3 -B benchmarks/bench_atlas/combined_report.py
python3 -B benchmarks/bench_atlas/sparse/summary.py
python3 -B benchmarks/bench_atlas/group_scoring.py
python3 -B benchmarks/bench_atlas/ridge/summary.py
python3 -B benchmarks/bench_atlas/ridge/class_summary.py
python3 -B benchmarks/bench_atlas/ridge/wide.py
python3 -B benchmarks/bench_atlas/ratings/summary.py
python3 -B benchmarks/bench_atlas/ratings/cold_summary.py
python3 -B benchmarks/bench_atlas/cycles/trends.py
python3 -B benchmarks/bench_atlas/cycles/bike.py
python3 -B benchmarks/bench_atlas/cycles/margin_replay.py
python3 -B benchmarks/bench_atlas/cycles/latency.py
python3 -B benchmarks/bench_atlas/cycles/homes.py
python3 -B benchmarks/bench_atlas/cycles/bike_serving.py
python3 -B benchmarks/bench_atlas/cycles/recurring.py
python3 -B benchmarks/bench_atlas/cycles/native_003.py
python3 -B benchmarks/bench_atlas/cycles/classifiers.py
python3 -B benchmarks/bench_atlas/cycles/checkpoints.py
python3 -B benchmarks/bench_atlas/cycles/esc_memory.py
python3 -B benchmarks/bench_atlas/cycles/fashion.py
python3 -B benchmarks/atlas_events/history.py
python3 -B benchmarks/atlas_higgs/memory.py
python3 -B benchmarks/atlas_higgs/layout.py
python3 -B benchmarks/atlas_higgs/format_study.py
python3 -B benchmarks/atlas_temporal/m5_memory.py
python3 -B benchmarks/atlas_temporal/successors.py
python3 -B benchmarks/atlas_temporal/shared.py
```

The checker validates protocol hashes, inventory, split structure, engine
and seed schedules, checkpoint ranges, confusion-derived scores, runtime
comparisons, timing order and the companion studies. It regenerates the
Markdown and chart in memory and checks the committed files. `--write` updates the generated
files. Only a replay with the inputs can independently verify row membership,
ranking scores, model outputs or timings. No raw rows, individual identifiers,
models or prediction vectors are in the report.

## Get one edition

Use [Bench Atlas at 0b742aa](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d)
and an existing absolute data directory. Point `TABRIVET_DATA_ROOT` at
the directory **containing** `raw/`, `prepared/` and `samples/`, on a local
or external drive. Set `BENCH_ATLAS` to the metadata checkout. For example,
from TabRivet with a sibling checkout:

```sh
export BENCH_ATLAS="$(cd ../BenchAtlas && pwd)"
export TABRIVET_DATA_ROOT="${TABRIVET_DATA_ROOT:-$BENCH_ATLAS/data}"
test -d "$TABRIVET_DATA_ROOT" || { echo "Check the dataset drive" >&2; exit 1; }
make -C "$BENCH_ATLAS" download ID=bike DATA_DIR="$TABRIVET_DATA_ROOT"
make -C "$BENCH_ATLAS" verify ID=bike DATA_DIR="$TABRIVET_DATA_ROOT"
make -C "$BENCH_ATLAS" prepare ID=bike DATA_DIR="$TABRIVET_DATA_ROOT"
```

`prepare` extracts `train.csv`, `test.csv` and their `.ids` files into
`prepared/bike/hour-2011-2012/`. HAR also needs `.groups`. Repeat for
the other prepared IDs. The raw adapters read pinned ZIP, gzip, Parquet
and other members directly. Use `make plan ID=…` to check size and access,
then set `MAX_MIB` as needed. Follow the [download and access guide](https://github.com/dmoliveira/bench-atlas/blob/0b742aab4769b17891922229da1ce40b525a969d/DOWNLOADS.md)
for competition receipts, restricted sources and `make sample`. Keep
GroupLens data local. Each catalogue link lists the provider and terms.

The complete snapshot used **60 files, 17,493,516,889 bytes** before
unpacking: 52 matched upstream pins and receipts, eight competition ZIPs
matched local receipts. The inventory also checked 13 sample outputs,
24 prepared CSVs, 24 ID files and two group files. It rejects drift,
duplicate row IDs within a split, shared IDs or groups across splits,
and unaccounted files.

For `inventory.py` and `samples.py`, `--data` takes precedence over
`TABRIVET_DATA_ROOT`. Both accept `--data '@data/'`. With neither setting
they use the checkout’s `data/` directory. A missing configured directory
stops the check. If the TabRivet recipes and Bench Atlas use separate
caches, pass the Atlas cache explicitly.

The [inventory](inventory.py) hashes large CSVs through a 256 KiB buffer.
It reads ID and group files in 64 KiB blocks, finishing the current line
before hashing and checking the rows. This takes six opens for two CSVs
with ID and group files, down from ten with separate hash and row checks.
It counts all three file types in a single directory walk. A macOS `._` file counts as
metadata only when its AppleDouble header and matching data file are present.
It checks one dataset at a time, using one byte per row to track split
membership. All 1,199,793 prepared IDs fit their dataset's row range.
The largest membership array is 581,012 bytes for Forest Cover. Signed
or out-of-range IDs use a separate dictionary. These sizes describe
the buffers, not process RSS. Run the inventory for the full snapshot:

```sh
mkdir -p runs/atlas
python3 -B benchmarks/bench_atlas/inventory.py "$BENCH_ATLAS" --data "$TABRIVET_DATA_ROOT" > runs/atlas/inventory.json
python3 -B benchmarks/bench_atlas/samples.py "$BENCH_ATLAS" --data "$TABRIVET_DATA_ROOT"
```

Specialist scripts take a checkout containing `docs/` and `data/`. For
external storage, supply a fresh local directory with symlinks named `docs`
and `data` to the metadata and cache respectively. Use the individual
guides above for their commands and dependencies.

## Rebuild the workers

Recorded on Apple M5 Pro, 64 GiB, macOS 26.4.1, Rust 1.100.1, Python
3.12.16. One compute thread per worker, concurrent processes on a shared
host. Event and search scripts also used Python 3.15.3. Use a fresh
environment for the supervised study:

```sh
mkdir -p runs/atlas
python3.12 -m venv runs/atlas/venv
PY="$PWD/runs/atlas/venv/bin/python"
"$PY" -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.18.1 scikit-learn==1.8.0 duckdb==1.4.4
"$PY" -m pip install --no-deps --target runs/atlas/old-xgb xgboost==3.2.0
"$PY" -m pip install --no-deps --target runs/atlas/xgb xgboost==3.4.1
export ATLAS_XGBOOST="$PWD/runs/atlas/xgb/xgboost/lib/libxgboost.dylib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
```

Use `libxgboost.so` on Linux. The recorded runtime library SHA-256 was
`5aef338ede7b84ae7d3405a306614de1d326ccaad033a2f14242aedd421359bc`.
The `xgb` Rust binding loads it at runtime. `ATLAS_BIN` selects the current
release directory (default `target/release`). To reproduce the historical
pair, build **both** versions with this checkout’s same stand-alone worker
source. Use a full history clone and fresh destinations. Run from the root:

```sh
set -e
for rev in 7ed8b30 5e70b7e; do
  dest="$PWD/runs/atlas/$rev"
  mkdir "$dest"
  git archive "$rev" | tar -x -C "$dest"
  mkdir -p "$dest/examples/atlas_native"
  cp benchmarks/native/bench_atlas/native.rs "$dest/examples/atlas_native/main.rs"
  cp benchmarks/native/bench_atlas/common.rs benchmarks/native/bench_atlas/sparse.rs \
    "$dest/examples/atlas_native/"
  cargo build --locked --release --manifest-path "$dest/Cargo.toml" --bin tabrivet --example atlas_native
done
cargo build --locked --release -p xtask --features external-xgb --example atlas_tree
export ATLAS_BIN="$PWD/runs/atlas/7ed8b30/target/release"
cp target/release/examples/atlas_tree "$ATLAS_BIN/examples/"
```

## Run and inspect

Use the same shell. The first command suffices for Bike alone. `@data/`
resolves against the external root; ordinary paths work too.

```sh
study() {
  "$PY" -B benchmarks/bench_atlas/study.py runs/atlas/main "$@" \
    --atlas "$BENCH_ATLAS" --data '@data/' \
    --previous runs/atlas/5e70b7e/target/release \
    --old-xgb runs/atlas/old-xgb --xgb runs/atlas/xgb
}
study bike
```

Inspect `runs/atlas/main/bike/results.json` or a generated seed YAML.
`splits.recipe` emits JSON mappings valid as YAML. To try the [piecewise
encoding](../../docs/config.md) on the local export, the relevant fields
in `ramps-42.yaml` are:

```yaml
schema:
  task: regression
  target: target
  features: [season, yr, mnth, hr, holiday, weekday, workingday]
  piecewise_bins: {season: 16, yr: 16, mnth: 16, hr: 16, holiday: 16, weekday: 16, workingday: 16}
```

Use `tabrivet check runs/atlas/main/bike/ramps-42.yaml` to check the
generated full recipe. In Rust, the matched workers use
`Predictor::transform_batch`, `predict_transformed`, `transform_sparse`,
`predict_sparse` and `matrix::classifier::Config`. See the [worker source](../native/bench_atlas/).

To complete the supervised schedule, keep the five follow-up inputs and
Cover (for the numerical diagnostic). `--compact` removes each other
task's scratch files after verification. Allow several GiB of free space.
For the optional [in-place C API measurements](direct.md) and
[width-64 worker comparison](width64/) omit `--compact` from the first
line that uses it, to retain the selected models and probes.
Completed destinations are skipped. An incomplete directory stops the run;
inspect its partial evidence before resuming any missing step.

```sh
study ecg housing concrete mixtures cover
study cancer bank fraud fashion har news imdb movies adult energy_heat energy_cool ames mol --compact
study credit santander porto ieee rossmann olist taxi rel cifar arxiv esc1 esc2 esc3 esc4 esc5 --compact
"$PY" -B benchmarks/bench_atlas/followup.py runs/atlas/main runs/atlas/followup \
  --previous runs/atlas/5e70b7e/target/release \
  --old-xgb runs/atlas/old-xgb --xgb runs/atlas/xgb
"$PY" -B benchmarks/bench_atlas/evidence.py runs/atlas/inventory.json \
  runs/atlas/main runs/atlas/followup runs/atlas/replay.json
```

The packer checks this edition’s snapshot and recorded agreements.
On a new host, inspect the supervised runs independently of the published
companion studies. Floating-point reductions, runtime builds and host load
can affect results.

```sh
python3 -B benchmarks/bench_atlas/report.py --input runs/atlas/replay.json --output runs/atlas/report
```

## Compare 32 and 64 hidden units

The [smaller-model study](compact.md) changes one YAML value:

```yaml
model: {width: 32, blocks: 1}
```

With 16-bin ramps on random Concrete, 32 units reduced test RMSE from
5.83 to 5.65 MPa and cut paired batch p95 by 55.66% in the optimized
block. Shrinking the scalar model raised RMSE from 6.34 to 6.85.
On unseen mixtures, the smaller ramp model scored 5.42 versus 5.20
for XGBoost 3.4.1. All three 32-unit recipes with better mean quality than
their wider counterparts won two seed pairs each. These tests were known.

It reuses the original three-seed fits for width 64 and trains 15 new
networks. To follow it, retain `cancer`, `concrete` and `mixtures` without
`--compact` when you run `study`. Inspect the generated full YAML in
`runs/atlas/widths/concrete/native-42.yaml` or `ramps-42.yaml` after
the run. The [tables](compact-scores.md) show the test scores, fit costs
and matched 64-row requests on validation inputs. See the [second serving
block](compact-serving.md) for the new Rust kernel.

Use the environment and `ATLAS_BIN` from [Rebuild the workers](#rebuild-the-workers),
the [C API header](direct.md#replay), and the isolated Fixed checkout
from the [Apple silicon experiment](width64/#repeat-on-a-compatible-host).
Use a new output directory. Run the clocks without other benchmark jobs.

```sh
fixed="$PWD/runs/atlas/build64/fixed"
cargo build --locked --release --manifest-path "$fixed/Cargo.toml" --example atlas_native
"$PY" -B benchmarks/bench_atlas/compact.py runs/atlas/main runs/atlas/widths \
  --previous runs/atlas/5e70b7e/target/release \
  --optimized "$fixed/target/release/examples/atlas_native" \
  --header /absolute/path/to/c_api.h --xgb runs/atlas/xgb
python3 -B benchmarks/bench_atlas/compact_report.py --input runs/atlas/widths/compact.json
```

The collector checks the original input, selected model, recipe and
runtime digests. `fits` includes the original protocol's test-probe
checks for each new network. The serving tables use `trials` instead:
`original` and `optimized` contain one object per rotation, in worker
order. Times ending in `_ns` are nanoseconds; `single_ns` and `batch_ns`
give p50, p95 and p99. The process wall time `wall_s` includes startup.
Only [aggregates](compact.json) belong in the repository.

Across the two blocks, **708 worker processes** made 453,120 timed
requests. All 30 neural checkpoints matched on all 3,882 validation
predictions between builds. We checked all 71,208 exported Rust
prediction rows and all 119,964 C API calls, including warm-ups. The
old and new blocks saw different machine load. For an estimate of the
code change alone, use the [fixed-width experiment](width64/).

## Check sensitivity to the test sample

The [paired ranges](sensitivity-scores.md) use the saved predictions on
the twelve prepared tests and grouped Concrete. Each draw resamples whole
[test units](sensitivity.md) such as a participant or a mixture. Compare
the original recipe with both references, then see whether the ramp,
width and input changes hold up under the same draws.

The random Concrete test contains 125 rows from mixtures seen during
fitting, 25 seen only in validation and 56 from new mixtures. The smaller
ramp network beat XGBoost 3.4.1 by 0.29 MPa overall but only 0.08 MPa on those
56 rows. For deployment to unfamiliar mixtures, start with the separate
195-row grouped test. Trees had a 0.22 MPa advantage there. Both full-test
ranges include zero.

Retain all thirteen prepared splits without `--compact`, plus `followup`
and `widths` from the commands above. Use the pinned NumPy version.
The collector requires the published score file digests. It reads local
targets, groups and scores, writes one aggregate file and runs no models.

```sh
"$PY" -B benchmarks/bench_atlas/sensitivity.py runs/atlas/main \
  runs/atlas/followup runs/atlas/widths runs/atlas/sensitivity.json
python3 -B benchmarks/bench_atlas/sensitivity_report.py --input runs/atlas/sensitivity.json
```

The offline checker recomputes all 47 mean differences and recovers
each complete Concrete RMSE from its slices. Regenerating the bootstrap
percentiles requires the local files.

## Replay IEEE-CIS

The [transaction study](ieee.md) asks what a model could know as each
transaction arrived. It extends the original one-seed IEEE-CIS screen,
then tests two changed input sets on the **same known holdout**. All
three engines use the same channels within each input set. The
[results](ieee-scores.md) include average precision and recall at a
fixed review budget alongside ROC-AUC, fit costs and paired serving times.

History raised TabRivet ROC-AUC by 0.00445 over the current row features
on average. But in a queue of 1,181 reviews the network caught **42, 6
and 35 fewer frauds** by seed. Use the actual review budget to judge
which change helps. These results are exploratory.

Use the [worker environment](#rebuild-the-workers) above and the
[3.4.1 header](direct.md#replay). Follow the [IEEE-CIS access instructions](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/ieee)
to acquire the labelled archive and receipt in `raw/ieee/kaggle/`.
`original` verifies the archive and reads `train_transaction.csv` and
`train_identity.csv` directly from the ZIP. Leave room for three sets
of local CSVs, encoded matrices and models. Use fresh destinations.

```sh
cargo build --locked --release --no-default-features --example atlas_prior
cargo build --locked --release --example atlas_native
ieee() {
  "$PY" -B benchmarks/bench_atlas/ieee.py runs/atlas/ieee "$@" \
    --previous runs/atlas/5e70b7e/target/release \
    --old-xgb runs/atlas/old-xgb --xgb runs/atlas/xgb
}
ieee original --data '@data/'
ieee current
ieee history --history target/release/examples/atlas_prior
"$PY" -B benchmarks/bench_atlas/ieee_serve.py runs/atlas/ieee runs/atlas/ieee-pairs \
  --optimized target/release/examples/atlas_native \
  --header /absolute/path/to/c_api.h --xgb runs/atlas/xgb
python3 -B benchmarks/bench_atlas/ieee_report.py --input runs/atlas/ieee-pairs/ieee.json
```

`ATLAS_BIN` points to the historical training workers. The two `cargo`
commands build the [history adapter](../native/bench_atlas/prior.rs)
and the optimized serving path in this checkout. The published timings
used the [Fixed build](width64/) of that path. Stop other benchmark jobs
before `ieee_serve.py`. It checks the six optimized networks against
every test score, then alternates native and in-place tree workers.

`original` adds seeds 7 and 123 to the archived seed-42 results, including
the original ridge control. The collector checks the regenerated inputs
against the published hashes. Both changed recipes restore event order
before making features, then reapply the fit permutation. The history
worker accepts **no target field**. It returns summaries from earlier
timestamps, checked independently via grouped sums. See
[`PriorEvents` in Rust](../../docs/features.md#use-only-earlier-events).
Training recipes are in each local `native-42.yaml` for the changed
inputs. Only [aggregate measurements](ieee.json) are published.

The offline checker compares the published Rust worker digests with the
width study. Local rebuilds can have different hashes; the private replay
requires distinct CLI binaries and consistent workers across input sets.
Use the listed revisions to make a cross-version claim.

## Replay Olist

**Which orders will arrive late?** [Route details](olist.md) raised
TabRivet average precision from 0.04651 to 0.06423. Adding the time
taken by prior deliveries brought it down to 0.05637. Original XGBoost
led on AP (0.07244), while Route ridge caught the most late orders in
96 reviews. [Read the results](olist-scores.md) or
[compare the seeds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/bench-atlas.html#which-orders-will-arrive-late).

Use the [data root](#get-one-edition), [worker environment](#rebuild-the-workers),
[`study` function](#run-and-inspect) and [3.4.1 header](direct.md#replay)
above. Follow the [Olist access terms](https://github.com/dmoliveira/bench-atlas/tree/0b742aab4769b17891922229da1ce40b525a969d/docs/datasets/olist).
The collector reads orders, customers, items and sellers directly from
`raw/olist/brazilian-ecommerce/olist.zip` (44,717,580 bytes) and verifies
the receipt. Keep the seed-42 screen **without** `--compact`. Use fresh
directories. The exact replay checks the recorded macOS wheel hashes
and original model and prediction identities.

```sh
make -C "$BENCH_ATLAS" download ID=olist DATA_DIR="$TABRIVET_DATA_ROOT"
make -C "$BENCH_ATLAS" verify ID=olist DATA_DIR="$TABRIVET_DATA_ROOT"
study olist
cargo build --locked --release --no-default-features --example atlas_deliveries
cargo build --locked --release --example atlas_native
fit_olist() {
  arm=$1
  shift
  "$PY" -B benchmarks/bench_atlas/olist.py fit "$arm" runs/atlas/olist "$@" \
    --data '@data/' --previous runs/atlas/5e70b7e/target/release \
    --old-xgb runs/atlas/old-xgb --xgb runs/atlas/xgb
}
fit_olist original
fit_olist route
fit_olist history --history target/release/examples/atlas_deliveries
```

`original` adds seeds 7 and 123. Its seed-42 and ridge results keep the
published costs after checking the local fits. The changed inputs use
all three seeds and one ridge control each. The validation window starts
at `2018-05-24 18:04:31`, test at `2018-07-18 10:33:46`. The earlier
the purchase, the more time an order has to arrive before the next cutoff.
The validation window had 165 eventual late deliveries but only **34**
available for checkpoint selection. We keep those boundaries for comparison.

Inspect `runs/atlas/olist/route/native-42.yaml`. The following excerpt
shows the two state columns and the numerical inputs. Training learns
normalization and category levels from the 74,850 fit orders only.

```yaml
schema:
  task: binary
  target: target
  features: [weekday, hour, promised_days, weekdays, items, price, freight, sellers, freight_share, local, near]
  categorical: [customer_state, seller_state]
```

The [Rust worker](../native/bench_atlas/deliveries.rs) queries histories
at purchase and updates them only on a fit delivery, using
[`PriorEvents::before`](../../docs/features.md#use-only-earlier-events).
The Python adapter checks every count and mean with a binary search
over sorted delivery times before shuffling fit rows. It never inserts
validation or test outcomes. Stop other benchmarks before timing:

```sh
pairs=runs/atlas/olist-pairs
"$PY" -B benchmarks/bench_atlas/olist.py serve runs/atlas/olist \
  --original runs/atlas/main/olist --output "$pairs" \
  --optimized target/release/examples/atlas_native \
  --header /absolute/path/to/c_api.h --xgb runs/atlas/xgb
"$PY" -B benchmarks/bench_atlas/olist.py audit runs/atlas/olist \
  --original runs/atlas/main/olist --input "$pairs/olist.json" \
  --output "$pairs/olist-coverage.json"
python3 -B benchmarks/bench_atlas/olist_report.py \
  --input "$pairs/olist.json" --coverage "$pairs/olist-coverage.json"
```

`serve` checks all six optimized networks on 9,695 test orders, then runs
48 sequential processes and pins their raw timing records in `timings.json`.
For the published run we created this receipt during the audit, after
collection. It protects the retained files from subsequent drift.
`audit` asks `tabrivet inspect` to verify the full tensor payloads,
compares shared route columns row by row, and checks predictions and
timing samples without re-timing. It also produces a **post-hoc**
seller diagnostic. No subgroup informed a fit or model choice.
The [original aggregate](olist.json) and [diagnostic](olist-coverage.json)
contain no individual purchases or seller IDs.

### Audit delayed labels

To check the cutoffs without fitting a model, use only the verified
[Olist archive and receipt](#replay-olist), Python 3.11+ with its standard
library and an inference-only CLI. Set the [data root](#get-one-edition)
first. Pick a fresh output directory and keep it private.

```sh
cargo build --release --locked --no-default-features --bin tabrivet --target-dir runs/atlas/auditor
bin=runs/atlas/auditor/release/tabrivet
out=runs/atlas/label-audit
python3 -B benchmarks/bench_atlas/label_audit.py collect "$bin" '@data/' "$out"
python3 -B benchmarks/bench_atlas/label_audit.py collect --audit "$bin" '@data/' "$out"
python3 -B benchmarks/bench_atlas/label_audit.py --input "$out/label-audit.json"
```

`collect` verifies the source, then projects purchase time, observed
arrival time and a late flag for all **99,441** orders, in archive order.
Both outcome fields are empty for the 2,971 purchases without an observed
delivery. The [protocol](label-audit.md) compares five fresh processes
with Python date arithmetic and the published Olist counts. `--audit`
rebuilds the expected CSV in memory and checks every retained report
without timing again. To inspect one Rust report directly:

```sh
"$bin" audit-labels "$out/labels.csv" --origin purchase --available arrival --target late \
  --validation-start '2018-05-24 18:04:31' --test-start '2018-07-18 10:33:46'
```

The [aggregate](label-audit.json) stores `[scan seconds, process wall
seconds, peak RSS bytes]` in launch order. The [table](../../design/bench-label-audit.md)
shows late / observed deliveries, then the costs on the [recorded host](#rebuild-the-workers).
Only **20.61%** of late validation deliveries were visible, compared with
**85.48%** of on-time deliveries. [Try the Rust API and compare windows](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/time-folds.html#which-labels-are-missing).

### Leave four weeks for deliveries

How many late orders would become visible if you waited four weeks?
In [the new validation window](olist-wait.md), **439 of 533** were
visible at its close and **505** by the first test purchase. Moving
the purchase window earlier changed which orders counted, too.
[Compare both schedules](olist-wait-scores.md) on identical test orders.

Use the verified [Olist archive](#replay-olist), the `bin` from
[the label audit](#audit-delayed-labels), and the original
[worker builds](#rebuild-the-workers) and Python environment. Use fresh
directories. All gap purchases stay out, including orders that arrived
quickly. The two recipes use the same ordered IDs and targets. No prior
deliveries enter either model.

```sh
cargo build --locked --release --example atlas_native
export RAYON_NUM_THREADS=1
wait_study=runs/atlas/olist-wait
wait_pairs=runs/atlas/olist-wait-pairs
wait_run() {
  "$PY" -B benchmarks/bench_atlas/olist_wait.py "$@" --data '@data/' --auditor "$bin"
}
for arm in original route; do
  wait_run fit "$arm" "$wait_study" --previous runs/atlas/5e70b7e/target/release \
    --old-xgb runs/atlas/old-xgb --xgb runs/atlas/xgb
done
wait_run serve "$wait_study" --output "$wait_pairs" --xgb runs/atlas/xgb \
  --optimized target/release/examples/atlas_native --header /absolute/path/to/c_api.h
wait_run audit "$wait_study" --input "$wait_pairs/olist-wait.json"
python3 -B benchmarks/bench_atlas/olist_wait_report.py --input "$wait_pairs/olist-wait.json"
```

`audit` reconstructs both tables from the ZIP, checks the time windows
against `audit-labels` and validates the retained checkpoints, test
predictions, queues and timing records. Keep `timings.json` beside the
private results. The [first-run receipt](olist-wait-receipt.json) pins the
[aggregate](olist-wait.json) and the private timing manifest. The report
rejects changes to the split or encoded inputs and lists any prediction
files that differ on replay. A process must allow enough time for all
512 single and 128 batch requests at its recorded percentiles.

The host was busy. Route TabRivet had lower batch p95 on two seeds and
XGBoost on the third. [Switch between seeds and schedules](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/bench-atlas.html#what-if-we-wait-four-weeks).

### Hold purchases fixed

**The Route winner changed when we waited for training labels.** In the
[fixed-date comparison](olist-controls-scores.md), XGBoost AP fell from
0.08480 to 0.06230. TabRivet moved from 0.06679 to 0.06665. The 2,026
extra validation labels changed none of the six Route TabRivet checkpoints.
[Compare each seed](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/bench-atlas.html#which-labels-changed-the-winner).

Use the same verified archive, `bin`, `PY`, single-threaded environment
and [worker builds](#rebuild-the-workers) as above. The [protocol](olist-controls.md)
retains the 14 published fits with both waits. Each additional schedule
changes only when we stop counting arrivals. Run in a fresh directory:

```sh
controls=runs/atlas/olist-controls
control() {
  "$PY" -B benchmarks/bench_atlas/olist_controls.py "$@" --data '@data/' --auditor "$bin"
}
for arm in original route; do
  for wait in close fit valid; do
    control fit "$arm" "$wait" "$controls" --previous runs/atlas/5e70b7e/target/release \
      --old-xgb runs/atlas/old-xgb --xgb runs/atlas/xgb
  done
done
control audit "$controls" --output "$controls/olist-controls.json"
control audit "$controls" --input "$controls/olist-controls.json"
python3 -B benchmarks/bench_atlas/olist_controls_report.py --input "$controls/olist-controls.json"
```

The same 87,955 purchases enter each Rust audit. Excluding the 11,486
purchases in the gaps first keeps the purchase groups fixed as the cutoffs move.
The replay checks raw partitions, encoded inputs, saved models, scores
and review queues. The report lists any prediction files that differ from
the first run. Changing validation alone must preserve ridge predictions
and, for unchanged checkpoints, the model and test predictions. This
includes comparisons with the retained run.

### Try numeric ramps on Olist

**Keep scalar inputs for TabRivet on this split.** With both four-week
waits fixed, [16 requested intervals per number](olist-ramps.md) lowered
average precision on every TabRivet seed. Route fell from 0.06665 to
0.05616. Original scalar XGBoost still led at 0.10982. If you can review
96 orders, the single Route ridge fit with ramps found the most late
deliveries: 16. [See the scores, fit costs and paired requests](olist-ramps-scores.md).

Use the [`wait_run` function](#leave-four-weeks-for-deliveries), workers,
archive and environment from above. Build `bin` from this checkout so
it supports both `audit-labels` and `audit-ramps`. Use new directories.
You can run the two fits concurrently. Stop other jobs before serving.

```sh
ramps=runs/atlas/olist-ramps
ramp_pairs=runs/atlas/olist-ramps-pairs
for arm in original route; do
  wait_run fit "$arm" "$ramps" --ramps --previous runs/atlas/5e70b7e/target/release \
    --old-xgb runs/atlas/old-xgb --xgb runs/atlas/xgb
done
wait_run serve "$ramps" --ramps --output "$ramp_pairs" --xgb runs/atlas/xgb \
  --optimized target/release/examples/atlas_native --header /absolute/path/to/c_api.h
wait_run audit "$ramps" --ramps --input "$ramp_pairs/olist-ramps.json" --ramp-auditor "$bin"
python3 -B benchmarks/bench_atlas/olist_ramps_report.py --input "$ramp_pairs/olist-ramps.json"
```

The Rust encoder fits knots on 63,661 training orders. Removing
`piecewise_bins` from each generated recipe must recover the exact
scalar recipe. NumPy checks all 17,064,699 ramp values and the knots in
the six saved networks. `--ramp-auditor` also checks the new CLI on all
three partitions. To see one report without re-running the study:

```sh
"$bin" audit-ramps "$ramps/route/native-42/best.safetensors" "$ramps/route/test.csv"
```

The [aggregate](olist-ramps.json) counts affected rows once and records
`[below, above]` per column. The [receipt](olist-ramps-receipt.json) pins
that file and the private `timings.json`. Keep the latter beside the
aggregate. The chart shows only the **new** paired timings. The scalar
fits ran under different host load. [Compare by seed](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/bench-atlas.html#do-ramps-help-on-olist).

## Replay version changes

**Would a fresh fit return the same answers?** In the [16-split study](refit-scores.md)
both Rust builds matched the original 61 fits each, including every epoch’s
validation loss. All 16 linear controls matched. XGBoost 3.2.0 and 3.4.1
gave the same answers for the same trees, but **all 46 pairs of fresh
fits produced different test predictions**. On the random Concrete split,
Ramps 32 beat 3.4.1 by 0.293 MPa yet trailed 3.2.0 by 0.038 MPa in mean
RMSE. Both tree versions beat the network on the grouped test.

To see the sampling difference with **no datasets**, use the [two
unpacked wheels](#rebuild-the-workers) above:

```sh
"$PY" -IB benchmarks/bench_atlas/refit_sampling.py runs/atlas/old-xgb
"$PY" -IB benchmarks/bench_atlas/refit_sampling.py runs/atlas/xgb
```

Look at `0.9 → cover`: the third entry counts rows used by the root of a
one-tree model trained on three rows. It was 2 on 3.2.0 and 3 on 3.4.1
here. With `1.0` both used all three. The [diagnostic](refit-scores.md#isolating-the-sampling-change)
also tests row and column sampling separately on validation data.

For the [full protocol](refit.md), follow [Rebuild the workers](#rebuild-the-workers)
and [Run and inspect](#run-and-inspect) first. Retain uncompressed study
directories for these tasks by omitting `--compact`: `cancer bank news
imdb movies bike housing concrete mixtures adult ecg energy_heat energy_cool
ames mol olist`. Start from a fresh directory if you previously discarded
the training inputs. This is a replay of the original host study: the
collector checks the archived input and test score digests before fitting.
Different hardware, compilers or dependencies can change those digests.
The scripts use local symlinks and a Unix-like host.

```sh
study cancer bank news imdb movies bike housing concrete mixtures adult ecg energy_heat energy_cool ames mol olist
ref="$PWD/runs/atlas/7ed8b30/target/release"
cur="$PWD/runs/atlas/6da4a14"
mkdir "$cur"
git archive 6da4a14 | tar -x -C "$cur"
cargo build --locked --release --manifest-path "$cur/Cargo.toml" --bin tabrivet --example atlas_native
"$PY" -m pip install --only-binary :all: --no-deps --target runs/atlas/sk172 scikit-learn==1.7.2
refit() {
  "$PY" -B benchmarks/bench_atlas/refit.py runs/atlas/main runs/atlas/refits "$@"
}
ATLAS_BIN="$PWD/runs/atlas/5e70b7e/target/release" refit previous --reference "$ref"
ATLAS_BIN="$cur/target/release" refit current --reference "$ref"
ATLAS_BIN="$PWD/target/release" refit tree --old-xgb runs/atlas/old-xgb --xgb runs/atlas/xgb
refit linear --sklearn runs/atlas/sk172
"$PY" -B benchmarks/bench_atlas/refit_compare.py runs/atlas/main runs/atlas/refits \
  --old-xgb runs/atlas/old-xgb --xgb runs/atlas/xgb --sklearn runs/atlas/sk172
python3 -B benchmarks/bench_atlas/refit_report.py --input runs/atlas/refits/refit.json
```

Each version owns a separate directory. `--tasks cancer bank` limits one
collector invocation; the comparison requires all 16 splits. After an
interruption, inspect the stopped worker’s folder. `--resume` archives
unfinished files in that folder and keeps complete `fit.json` records.
The comparison checks the selected models in fresh Python processes,
recreates each first boosting round with its declared seed and compares
test predictions across both library versions. `--published` on the
packer also requires the original binary hashes. Only [aggregate
evidence](refit.json) belongs in the repository.

## Combine ramps and domain features

**Do the two gains add up?** For unseen concrete mixtures, adding ramps
to the expanded recipe cut RMSE from 5.187 to 4.824 MPa on the known
test. Both tree versions stayed below 4.60. Error rose on random Concrete
and Housing. Compare [all seeds and serving costs](combined-scores.md)
or try the [interactive chart](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/bench-atlas.html#do-ramps-still-help-with-extra-features).

The only change to the network recipe is `schema.piecewise_bins` on the
eight original numeric features. For example, add this **under `schema`**
in the expanded Concrete YAML. Keep the seven added features in `features`.

```yaml
piecewise_bins:
  cement: 16
  slag: 16
  ash: 16
  water: 16
  plasticiser: 16
  coarse: 16
  fine: 16
  age: 16
```

For the [frozen study](combined.md), keep `housing`, `concrete` and
`mixtures` in `runs/atlas/main` and `runs/atlas/followup` from
[Run and inspect](#run-and-inspect). Use the historical `ATLAS_BIN`
from [Rebuild the workers](#rebuild-the-workers), the `6da4a14` build
from [Replay version changes](#replay-version-changes) and the
[C API header](direct.md#replay). Use a fresh output directory. The two
fit commands can run concurrently. Run the serving command alone.

```sh
out=runs/atlas/combined
current=runs/atlas/6da4a14/target/release
worker=target/release/examples/atlas_tree
ATLAS_BIN="$PWD/runs/atlas/7ed8b30/target/release" \
  "$PY" -B benchmarks/bench_atlas/combined.py runs/atlas/followup "$out" native runs/atlas/main "$current"
"$PY" -B benchmarks/bench_atlas/combined.py runs/atlas/followup "$out" tree \
  "$worker" runs/atlas/old-xgb runs/atlas/xgb
"$PY" -B benchmarks/bench_atlas/combined_serve.py runs/atlas/followup "$out" \
  --current "$current" --worker "$worker" --header /absolute/path/to/c_api.h \
  --old-xgb runs/atlas/old-xgb --xgb runs/atlas/xgb
python3 -B benchmarks/bench_atlas/combined_report.py --input "$out/combined.json"
```

The new `native/mixtures/native-42.yaml` is a complete training recipe.
The scripts compare the old and new tables by ordered split and target
digests and check the archived models. Only [summary records](combined.json)
are public. Tree test predictions matched on reload in both versions.
The 288 serving processes used the first 64 **validation** rows.
We checked 18,576 exported Rust values and 110,736 in-place tree calls,
including warm-ups for the C API.

For an interrupted job, stop its worker before passing `--resume` after
`"$out"`. The collectors keep completed fits and move unfinished files
into `interrupted-*` directories. Serving checks the saved probes, workers
and per-process records before using cached times. It also verifies
each selected tree’s round count and recomputes validation RMSE from
every checkpoint (relative tolerance `1e-12` for Rust, one float32 epsilon
for XGBoost). Keep all private artifacts together for these checks.

### Vary the expanded test sample

On grouped Concrete, the ramp network beat scalar TabRivet after every
single-mixture omission. But the middle 95% of the differences across
2,000 resamples of whole mixtures included zero. Both XGBoost versions
beat ramps on the complete test. Their own ordering reversed in five
of the 86 omissions. [Compare the three checks](combined-scores.md#how-much-does-the-test-mix-matter).

The [retrospective analysis](stability.md) reads the expanded CSVs,
test labels and 36 saved prediction files from the previous section.
Use NumPy 2.3.5 and the original score file hashes. No model is run.

```sh
"$PY" -B benchmarks/bench_atlas/stability.py runs/atlas/followup \
  runs/atlas/combined runs/atlas/stability.json
python3 -B benchmarks/bench_atlas/combined_report.py --stability runs/atlas/stability.json
```

The offline checker verifies the 15 mean differences, the omission
counts against their ranges and the three earlier scalar comparisons.
Recomputing percentiles and equal-unit errors requires the private files.
Only [aggregate numbers](stability.json) are published.

### Score the exports with equal group weights

To score your own predictions, keep the group IDs with the labels.
Use a unique row ID in both files and preserve the order:

```sh
cargo tabrivet score-predictions labels.csv --target target --scores predictions.csv \
  --prediction estimate --row-id id --equal-groups unit
```

To replay the [paired scoring study](group-scoring.md), use the same
private files as above and a new output directory. This measures CSV
scoring, including the extra scan to count groups. Use one host with
no other benchmarks running. The collector starts 144 processes in
sequence and verifies all 36 equal-unit RMSEs against `stability.json`.

```sh
cargo build --locked --release --no-default-features --bin tabrivet --target-dir runs/atlas/scorer
"$PY" -B benchmarks/bench_atlas/group_scoring.py collect runs/atlas/scorer/release/tabrivet \
  runs/atlas/followup runs/atlas/combined runs/atlas/scoring
"$PY" -B benchmarks/bench_atlas/group_scoring.py collect --audit runs/atlas/scorer/release/tabrivet \
  runs/atlas/followup runs/atlas/combined runs/atlas/scoring
python3 -B benchmarks/bench_atlas/group_scoring.py --input runs/atlas/scoring/group-scoring.json
```

`--audit` reconstructs the exports in memory and checks their bytes,
every group’s weight, all 144 private reports and the aggregate without
running the CLI. The offline checker uses the aggregate alone.

Keep the CSVs and individual reports private. [The aggregate](group-scoring.json)
stores each pair in execution order as `[scoring seconds, wall seconds,
peak RSS bytes]` for each mode. [Compare costs](../../design/bench-group-scoring.md)
from explicit to automatic weights. Δ is automatic minus explicit, paired
before aggregation. Each split uses the same rows across four models
and three seeds.

## How to compare versions and costs

* Only validation chose the earliest minimum log loss or RMSE. No refit
  on validation. Seeds in order: 42, 7, 123. Cost summaries use medians;
  quality uses means and population SD. The scale screen has no seed
  spread. The linear control is one deterministic fit per input set.
* The adapters check IDs at preparation. `verify.py` checks label order,
  finite scores, probability mass, independent metric formulas and checkpoint
  minima. It compares **the same saved model** across TabRivet `7ed8b30` and `5e70b7e`:
  byte-identical CSV with batch size 512 or identical sparse output.
  Then it compares raw and encoded routes. `inplace.py` checks the same
  selected UBJ trees against two XGBoost runtimes with in-place prediction.
  For fresh training, see the [separate refits](#replay-version-changes).
* Fit wall includes startup, reading input and saving. Dense TabRivet
  scans CSV, fits preprocessing and writes checkpoints. CSR and reference
  fits start from encoded files. RSS covers the individual process up to
  its last reading, including libraries, inputs and working buffers. The
  training and serving processes are separate. A smaller artifact need
  not imply less peak RAM.
* Serving uses the first 64 encoded test rows in memory. Record load, one
  cold prediction, then 64 warm-ups per batch size and 512 single or 128
  64-row requests. Report nearest-rank p50/p95/p99 per **request**. A
  fresh DMatrix is built for each main XGBoost call. sklearn includes Python
  and its runtime. These local measurements exclude networks and queues.
* The [second request study](scores.md#in-place-requests) times the C API
  without constructing a DMatrix. Across 78 processes, all **59,982 calls**
  agreed exactly, including the cold calls and warm-ups. TabRivet had lower
  median single-row p95 and serving RSS on all 13 prepared splits including
  grouped Concrete. At 64 rows XGBoost 3.4.1 had lower p95 on Cancer and
  random Concrete. The two studies ran under different host loads.

### Discrepancies and failed attempts

The Olist ramp preflight found the original training executable in the
default serving path. We verified the separate optimized worker against
its earlier digest before timing and kept the first 48 processes.

The first combined-input run stopped before Housing CSV verification:
the new directory lacked `split.json`. We restored that metadata from
the checked split and recipe and continued with all three original
Housing fits and prediction files. Serving had not started.

The saved-model TabRivet and XGBoost replays were exact. One Forest Cover
ridge margin exceeded `1e-6 + 1e-5 × |reference|` by the test criterion:
the absolute difference was 0.00000225007534. No class changed. Repeating
the same row with the same float32 coefficients produced the discrepancy
at batch sizes 8, 16 and 64 but not 1, 2 or 4 on this host. The float64
calculation lay within 0.000002 of both. The largest absolute linear
difference on Housing was $0.03125, within tolerance. No speed win is
inferred from the flagged measurement. Reproduce the minimal batch check
locally with `"$PY" -B benchmarks/bench_atlas/margins.py runs/atlas/main/cover`.

The [full Forest Cover check](cycles/margins-scores.md) compared one-row
and 64-row requests on all 116,203 test rows. In float32, 4,086 of 813,421
margins exceeded tolerance. **No predicted class changed.** The 64-row
path matched the full export exactly. Widening the same inputs and weights
to float64 brought the single-versus-batch differences within tolerance.
Each widened path still had 34 margins outside tolerance against the
original float32 export.

An early inventory reader assumed all sample receipts had the same keys.
The corrected reader verified all output files. A RelBench relation lost
its DuckDB connection before evaluation; the reader now owns the connection.
The streaming uplift control first encountered an empty treatment arm in a
block; it now skips empty updates and checks total arm counts. The first
RCV1 index rejected empty centroids; inactive output columns are retained
as negative. Event replay initially used a wrong executable path. All
these attempts stopped before a valid score. No successful measurement was
replaced.

During the width study, `native_only` initially collected scalar
predictions but skipped the native ramp networks. The missing ramp record
stopped preparation before either paired timing block. We fixed the
filter, kept all nine completed fits and their available results, then
collected the missing ramp predictions and finished the schedule. The
collector now checks the recipe count before preparing requests.

During the IEEE-CIS extension, a time limit interrupted the supervisor
for the original seed-123 tree. The child saved the tree but had no
complete timing record. The host then ran out of disk space during a
retry, a worker build and a partial Current row CSV export. After
recovery we kept every completed fit and repeated only the incomplete
steps. The fully recorded tree was byte-identical to the interrupted
worker’s saved model. Training wall times reflect widely varying host
load, including swapping. The paired serving run was separate.
