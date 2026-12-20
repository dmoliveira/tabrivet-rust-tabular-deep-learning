# Atlas temporal controls

Frozen before measurement. Independent Python references; one pass per workload,
no tuning, warm-up or speed comparisons. Reject incomplete splits, invalid scales,
or mismatched counts. Only aggregate results leave memory.

* **OTTO**: stream labelled train only, reserve one final event per session
  with at least two events. Fit global event counts by type on all remaining
  events (including singleton history). Rank descending, smaller item first on
  ties. Each nonempty suffix has exactly one relevant item for its type;
  micro Recall@20 weighted 0.10 clicks / 0.30 carts / 0.60 orders. Session-local
  chronology, not a common calendar cutoff or the hidden competition split.
* **M5**: repeat days 1907–1913 four times for validation days 1914–1941.
  Sum bottom forecasts to all 12 levels. Scale by mean squared first differences
  starting at first nonzero sale through 1913, weight by dollars over days
  1886–1913 within each level, average the 12 weighted RMSSEs equally.
* **RelBench Amazon user-churn**: official 91-day task tables. Train only on
  train labels. Logistic regression (L2, C=1, lbfgs) on log1p lifetime and
  trailing 91-day review counts, log1p days since last review (zero if absent)
  and no-history flag. Strictly earlier reviews only. Score ROC-AUC on test
  if labelled, otherwise validation. No selection on validation.
* **Criteo Click Logs**: parse every column in the one supplied shard, check
  schema, labels, missingness and RAM. No dictionary, classifier or log loss.

## Finding new products on OTTO

On the same 12,899,779 session endings, **weighted Recall@20 rose from
0.867053 to 0.900179**. Keep the 20 most recent distinct products. When
there's room, try the products most often seen next after the last one,
then fall back to popularity for the action. The index uses adjacent
product changes within training prefixes only.

Both methods kept all 5,145,937 recent-item hits. On products unseen in
that session, the new lists gained 1,460,703 hits and lost 27,632.
They found **1,703 of 15,488** new-product orders, up from **80**. The
tradeoff was 98.99 MiB of retained index storage and lower throughput:
3.75 → 1.87 million sessions/s for three lists per session. These were
known targets with a session-local cutoff. A later session can contribute
training events after an earlier session's target.

[Action scores and costs](successors-scores.md) · [Protocol](successors.md) ·
[Aggregate](successors.json) · [Rust example](../../src/ranking/next.rs)

`NextItems::fit` takes chronological item IDs and session offsets. Set the
allocation limit with `NextItems::fit_bytes`. For one action, pass
`next.after(last_item)` and the action's popularity list to
`RecentItems::fill_from` in that order.

Verify the archived measurements or run the full guarded comparison with
Python 3.11+ on macOS or Linux. The replay needs the local OTTO archive
and a new output directory. The guard limits sampled group RSS to 4,608 MiB
and reserves 1,024 MiB of disk. The worker budgets 1 GiB for index building.

```sh
python3 -B benchmarks/atlas_temporal/successors.py
cargo build --locked --release -j1 --example atlas_successors
mkdir -p runs
python3 -B benchmarks/atlas_temporal/successors.py --atlas "${BENCH_ATLAS:-../BenchAtlas}" \
  --collect runs/otto-next --worker target/release/examples/atlas_successors
```

### Reuse the same products across actions

For several actions, add the shared suggestions once. Each `fill` replaces
only the previous action's popularity choices. Consume the borrowed list
before the next call. `set_history` resets the entire prefix.

```rust
use tabrivet::ranking::RecentItems;

let mut shelf = RecentItems::new(4)?;
shelf.set_history(&[2, 5]);
shelf.extend_prefix(&[5, 7]); // usually next.after(5)
assert_eq!(shelf.fill(&[2, 3]), [5, 2, 7, 3]); // clicks
assert_eq!(shelf.fill(&[7, 9]), [5, 2, 7, 9]); // orders
```

In [four paired replays](shared-scores.md), sharing reduced median paired
generation time by **31.2%** and block p95 by **25.4%**. Every position
matched for all three actions. History and successors filled the entire
list for 94.37% of sessions. A shorter shared list may save less work.
Compare only within each pair: the earlier discovery run measured quality
against a different baseline. Both paths share an index and run in the
same process, so the memory measurement covers both.

Use the same archive and worker build as above. The [protocol](shared.md)
fixes the timing boundaries and target checks. The first command checks the
[aggregate](shared.json) offline. The second runs the four fresh processes.

```sh
python3 -B benchmarks/atlas_temporal/shared.py
python3 -B benchmarks/atlas_temporal/shared.py --atlas "${BENCH_ATLAS:-../BenchAtlas}" \
  --collect runs/otto-shared --worker target/release/examples/atlas_successors
```

## Lower-memory M5 evaluation

Scoring up to 512 groups at a time reduced median peak RSS by **79.67%**
and median wall time by **86.05%**. The 42,840 series gave exactly the
same 12 level scores and WRMSSE (0.8697007023310611). This measures the
complete Python evaluation after archive verification. The forecast still
repeats the last seven days four times.

| Pair · first process | Original peak MiB | Blocked peak MiB | Original wall s | Blocked wall s |
|---|---:|---:|---:|---:|
| 1 · original | 3,332.73 | 677.20 | 27.691 | 4.670 |
| 2 · blocked | 3,245.47 | 680.52 | 33.977 | 4.740 |
| 3 · original | 3,332.17 | 677.30 | 36.397 | 6.140 |

The row-major panel took longer to load and price: median **2.801 → 3.608 s**.
Copying the final week also took longer (0.122 → 0.815 ms). Tiling it took
0.461 → 0.376 ms. Most of the savings came after prediction, when computing
the hierarchy scores. [Protocol](m5-memory.md) · [Six measurements](m5-memory.json)

Verify the measurements offline with `python3 -B benchmarks/atlas_temporal/m5_memory.py`.
To replay on macOS or Linux, use the pinned environment, a full Git checkout
and a fresh directory. Run from the revision containing this comparison:

```sh
mkdir runs/m5-replay
git show 8698905:benchmarks/atlas_temporal/run.py > runs/m5-replay/original.py
python -B benchmarks/atlas_temporal/m5_memory.py --atlas ../BenchAtlas \
  --original runs/m5-replay/original.py --collect runs/m5-replay/pairs
```

## Reproduction

See also the [three-list Rust session replay](session.md) on the same
OTTO suffixes, and the [matched churn comparison](../bench_atlas/scale.md).

From the repository root, with the sibling Atlas checkout and its local raw
files present (or pass `--atlas` pointing at its root), install DuckDB
1.4.4, pandas, NumPy and scikit-learn into your Python environment:

```sh
for task in otto m5 rel click; do
  python -B benchmarks/atlas_temporal/run.py "$task" || exit 1
done
```

Each invocation emits one JSON document, corresponding to `<task>.json` here.
Before timing the workload, verify file sizes and SHA-256 against Atlas metadata
(RelBench, Criteo) or local Kaggle receipts (OTTO, M5). This reads the inputs
once and may warm caches. ZIP members are streamed without extraction. DuckDB
1.4.4 uses one thread, a 1 GB memory limit and zero spill; numerical libraries
are requested to use one thread. No temporary dataset files.

`wall_s` includes loading, preparation, scoring and checks after verification;
`peak_rss_mib` is the process high-water mark including verification. One
observed run per task on a shared host. `load1_start_end` records the host's
one-minute load averages before verification and after scoring; these are
descriptive, not process CPU usage. No isolated timing or variability estimate.

* OTTO fit includes decoding, splitting and ranking. Equal timestamps follow
  file order. Throughput measures batched top-20 membership scoring, with hits
  cross-checked by summing held-out frequencies after ranks are fixed.
* M5 loading includes the price join. Fit copies the last week; inference
  only tiles the bottom forecasts. Use wall time for the full 42,840-series
  evaluation. Checks cover priced sales, seasonal indexing, group counts,
  residual reconciliation, positive scales and normalized weights.
* RelBench v3 (Atlas pin in JSON): index time includes split inspection and
  sorting historical review keys. Only review customer and time are needed;
  customer and product tables are checksum-verified only. Sorted range lookups
  use `[cutoff − 91 days, cutoff)` for recent activity and exclude exact-cutoff
  reviews even when those reviews established eligibility in the supplied task.
  Fit includes training features; inference includes query checks, feature
  lookup and probability computation. Split dates and label horizons are checked.
* Criteo throughput covers decoding and aggregating all 40 columns. Nulls
  are counted separately from empty strings. The 24-day evaluation requires
  additional data.
