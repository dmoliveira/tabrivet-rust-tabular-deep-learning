# Bench Atlas · full passes

[Explore the passes on GitHub Pages](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/benchmarks/).
Pick a pass, switch reference engines or follow one of the 34 main splits
through training, serving and scoring. The pass totals include all 58 jobs.

[History across passes](trends.md) tracks changes in models, checkpoints and
predictions. Compare [TabRivet with each reference engine](engines.md),
[model sizes, loading and first predictions](startup.md),
[single versus batch cost per row](#time-per-row),
[full test exports and fit + export](exports.md),
[cosine search with popularity fallback](recommendations.md),
[OTTO repeat and new-product hits](sessions.md),
[time by job and processing step](durations.md),
[training wall time and worker CPU](fit-clocks-scores.md),
[saving every five epochs](checkpoints-scores.md),
[HIGGS and temporal timings](durations.md#inside-the-companion-jobs),
[p50, p95 and p99 on flagged requests](serving.md),
[peak group samples](memory.svg) and
[preparation versus training](trends.md#preparation-versus-training).
A flag recurs when the same track, split, engine and cost cross both
thresholds in consecutive passes.

| Pass · UTC | Rust release | Jobs | Changed supervised scores | Changed companion primary values | Cost flags |
|---|---|---:|---:|---:|---:|
| [001 · 20 Dec 2026](001.md) · [JSON](001.json) | `81a7af8` | 58/58 | 0/227 | 0/33 | [12](001.md#cost-increases-to-investigate) |
| [002 · 20 Dec 2026](002.md) · [JSON](002.json) | `82c5d54` | 58/58 | 0/227 | 0/33 | [40](002.md#cost-increases-to-investigate) |
| [003 · 20 Dec 2026](003.md) · [JSON](003.json) | `c52ed6f` | 58/58 | 0/227 | 0/33 | [49](003.md#cost-increases-to-investigate) |
| [004 · 20 Dec 2026](004.md) · [JSON](004.json) | `3128ce0` | 58/58 | 0/227 | 0/33 | [46](004.md#cost-increases-to-investigate) |
| [005 · 21 Dec 2026](005.md) · [JSON](005.json) | `d02c0e8` | 58/58 | 0/227 | 0/33 | [41](005.md#cost-increases-to-investigate) |
| [006 · 21 Dec 2026](006.md) · [JSON](006.json) | `7763b03` | 58/58 | 0/227 | 0/33 | [7](006.md#cost-increases-to-investigate) |

**Pass 006.** All 58 jobs finished on the first attempt. All 227 fits
matched the original models, selected checkpoints, predictions and scalar
scores. All 33 companion values matched. The Forest Cover ridge probe
again differed on one margin without changing any decision. TabRivet
led [on mean test score](engines.md) on 14 of 34 main splits against
XGBoost and 25 against sklearn. Its warm single-row p95 was lower than
both on all 34. For batches of 64 it beat XGBoost on all 34 and sklearn
on four.

* **Memory.** The [bounded inventory](../inventory.py) returned the same
  50 entries as 005. Its highest group sample fell from 107.44 to
  21.58 MiB. Porto Seguro had the [largest workload sample](trends.md#resource-intensive-jobs),
  3,566.6 MiB against a 4,608 MiB limit. No pressure stops occurred.
* **HIGGS.** The [online worker](durations.md#higgs) switched from CSR
  to dense rows. Its peak fell from 2,411.05 to 1,338.12 MiB, but the
  whole pilot’s group sample rose from 3,315.12 to 3,544.39 MiB. All
  three engines matched their ROC-AUC, accuracy and log loss. The
  [paired study](../../atlas_higgs/layout-scores.md) checked individual
  probabilities. The original 006 reporter still labeled the worker
  CSR. We verified the binary, corrected the label and added a note
  in [the report](006.md), preserving the aggregate bytes.
  For the separate four-epoch trainer, CSV preparation fell from
  210.46 to 151.54 s, fit rose from 93.06 to 102.04 s and batch p95
  rose from 24.750 to 40.292 µs.
* **Training.** The [58 jobs](durations.md) took 3,670.85 s, down
  523.36 s from 005. Across [227 supervised fits](fit-clocks-scores.md),
  elapsed time fell 124.12 s and worker CPU fell 111.48 s. All 121 groups
  matched on work. Both clocks fell past the thresholds in 30 groups
  and rose past them in none. These separate runs on a shared host
  cannot establish a release speedup.
* **Cost flags.** All [seven flags](006.md#cost-increases-to-investigate)
  were on reference engines. Three recurred: XGBoost fit RSS on ESC-50
  folds 2 and 3, and sklearn single-row p95 on Housing. None of the
  three native batch flags from 005 recurred. Energy cooling batch p95
  fell from 136.583 to 20.792 µs. Its [batch cost per row](batch/006.md)
  fell from 153.5% to 81.0% of the single-row cost. Only IMDb cost more
  per row in batches in 006, at 106.5% on the median seed.

**Pass 005.** All 227 models, selected checkpoints, prediction files
and scalar scores matched the original study, as did all 33 companion
values. One Forest Cover ridge margin again exceeded the probe tolerance
with no decision change. TabRivet beat XGBoost on mean test score on
14 of 34 main splits and on [batch-64 p95](engines.md) on all 34.
Against sklearn the counts were 25 and five.

* **Training.** The [58 jobs](durations.md) took 4,194.21 s, down
  749.98 s from 004. The first [adjacent comparison of worker CPU](fit-clocks-scores.md)
  matched every fit. Fit wall fell 410.69 s: 246.58 s less CPU and
  a 164.11 s smaller gap between the clocks. XGBoost accounted for 392.04 s
  of the wall decrease. On Forest Cover, both wall and CPU increased
  for TabRivet with and without ramps. Separate runs on a shared host
  cannot attribute these changes to the release.
* **Batch latency.** Housing, grouped Concrete and Energy cooling crossed
  the [native p95 limits](005.md#cost-increases-to-investigate) on two
  of three seeds each. Of those three, only Energy cooling cost more
  [per row](batch/005.md) in batches. Its slowest seven of 128 batches
  accounted for 49.8% of batch time (median across seeds). All 16
  recurring flags were on the reference engines. The [paired replay
  protocol](native-005.md) covers the three native flags on all nine
  saved models.
* **Memory.** Host pressure stopped the inventory twice before training,
  at 12.60 s (78.27 MiB sampled) and 20.24 s (100.39 MiB). After 240
  consecutive seconds of normal pressure, inventory completed in 23.00 s.
  All 58 workloads finished on their first attempt. Porto Seguro had the
  [largest group sample](trends.md#resource-intensive-jobs), 3,568.2 MiB
  against a 4,608 MiB limit.

**Pass 004.** All 227 fits reproduced the original models, selected
checkpoints, predictions and scalar scores. All 33 companion values
matched. The Forest Cover ridge probe again had one margin outside
tolerance with no decision change. The largest group sample was
**3,175.3 MiB** on the HIGGS pilot. All jobs finished on the first try.

* **Batch latency.** TabRivet had lower batch-64 p95 than the XGBoost
  DMatrix path on [31 of 34 splits](engines.md#how-often-did-tabrivet-lead),
  down from 34. On ECG5000, Home Credit and IEEE-CIS, native batch p95
  exceeded the tree result even though native p50 fell relative to the
  original study. On [ECG5000](004.md#cost-increases-to-investigate), p50 fell from 146.208 to
  89.208 µs while p95 rose from 170.375 to 780.583 µs. The fourth native
  batch flag was 20 Newsgroups. In the [paired replay](native-004-scores.md),
  none of the five native flags or three reversals against XGBoost
  reproduced. None of the five native flags recurred from pass 003.
  Of the 41 reference flags, 22 recurred.
* **Training.** Home Credit was the only native fit flag: 21.397 → 29.458 s
  wall, with [17.952 CPU seconds](004.md#where-did-the-fit-time-go) on
  the new run. Earlier passes lack worker CPU clocks. Compared with
  pass 003, [XGBoost fits](004.md#scores-latency-and-ram) added
  205.02 s on Fashion-MNIST and 166.25 s on 20 Newsgroups. The 58 jobs
  took 535.22 s longer overall. These clocks do not identify the cause.
* **Report recovery.** The original reporter stopped after all 58 jobs
  when mixing elapsed and UTC clocks projected a 16.623 ms overlap.
  The [run log](004.md#run-log) shows the Fashion-MNIST receipt preceded
  Forest Cover's start. We verified all 57 handoffs on the original
  volume and rebuilt the report with `c34ee23` from the same receipts.

**Pass 003.** All 58 jobs finished on the first attempt. All 227 model,
checkpoint, prediction and metric comparisons matched the original study
and pass 002. The Forest Cover ridge probe again had one out-of-tolerance
margin with no class change. The highest group sample was **3,878.9 MiB**
on the HIGGS pilot, up from 3,033.1 MiB. Both used the standard allocator.

With the [block reader](fashion-scores.md), Fashion-MNIST's group peak
fell from 4,337.8 to 2,522.0 MiB. Wall time rose from 655.85 to 712.85 s.
[Preparation](trends.md#preparation-versus-training) accounted for 3.28 s
of the increase. Native and XGBoost fits added 20.07 and 36.36 s
respectively. These are separate runs on a shared host.

* **Four new native flags.** Fit wall rose from 22.64 to 49.32 s on
  Santander and 26.47 to 39.36 s on IEEE-CIS versus the original study.
  Compared with pass 002, the full Santander job took 133.23 s longer:
  preparation added 26.82 s, the TabRivet fit 41.18 s and the XGBoost
  fit 50.09 s. Batch p95 crossed the limits
  on Housing with ramps and ESC-50 fold 3. Their median batch times
  fell from 65.792 to 63.834 µs and 288.292 to 190.792 µs respectively.
  None of the four increases met the [paired rule](native-003.md) in
  [36 back-to-back comparisons](native-003-scores.md). Santander's median
  fit time fell from 22.86 to 18.26 s. IEEE-CIS rose from 20.05 to
  21.04 s, below both limits. The replay does not explain the original peaks.
* **18 recurring flags.** The [Bike](bike-serving-scores.md) and
  [seven-split](recurring-scores.md) replays covered all 17 recurring
  serving flags. None reproduced on both pass builds across 396 processes
  and 253,440 timed requests. XGBoost fit RSS on
  [ESC-50 fold 2](esc-memory-scores.md) crossed both thresholds in all
  three passes, as did XGBoost batch p95 on Ames and Housing and single-row
  p95 on Housing. The paired replays do not explain those earlier peaks.
* **Largest relative increase.** On the [expanded Bike split](003.md#exploratory-follow-up--known-tests),
  sklearn batch p95 rose from 31.875 to 852.208 µs versus the original.
  Its median rose from 31.041 to 49.958 µs. This flag was absent in
  pass 002, which used the same script, model and probe. None of the
  [18 Bike ridge replays](expanded-scores.md#bike-ridge--slow-batches)
  reached 852.208 µs. The cause of the earlier delay remains open.

**Pass 002.** Every model, checkpoint and prediction digest matched both
the original study and pass 001. Seven of the 40 cost flags recurred:
six serving measurements on the reference engines and XGBoost training
RSS on ESC-50 fold 2. The two new native flags were fit time on Bank
with ramps and HAR. In [24 alternating serving pairs](latency-scores.md),
neither the Cancer nor Fashion-MNIST single-row flag reproduced.
[48 fresh native fits](classifiers-scores.md) also fell short of the
training slowdown thresholds. Median fit time went from 1.718 to 1.795 s
on Bank and 3.077 to 3.168 s on HAR. None of the four remaining
serving flags reproduced in [42 Housing and Ames pairs](homes-scores.md).
The training RSS increase on ESC-50 fold 2 did not reproduce in
[six alternating pairs](esc-memory-scores.md).

All workloads finished on their first attempt with the standard allocator.
The highest group sample was **4,337.8 MiB** on Fashion-MNIST. Dense
HIGGS went from 2,551.2 to 1,205.4 MiB, but the job took 371.03 s
versus 295.91 s. Preparation alone grew from 152.80 to 228.68 s;
the [faster CSV writer](../../atlas_higgs/format-scores.md) missed its
memory limit. The [Fashion-MNIST reader](fashion-scores.md) cut median
split-preparation peak from 2,267 to 601 MiB. Pass 003 used
the checked byte reader and the pandas HIGGS writer.
The [run log](002.md#run-log) starts after setup. An initial Cargo build
exited 101 because the source snapshot omitted eight example files.
Restoring the exact files from `82c5d54` fixed the build before collection.
Use the complete checkout at that revision for a replay.

**Pass 001.** All 227 model and test-output digests matched. The reference
ridge model on Forest Cover again had one probe margin outside tolerance.
The [full holdout replay](margins-scores.md) found 4,086 float32 margins
outside tolerance across request sizes, with no class changes.
Both native training flags were on Bike Sharing.
Neither met the [predeclared rule](bike.md) on the [24 paired replays](bike-scores.md):
median fit was 1.530 → 1.421 s for scalar inputs and 1.509 → 1.474 s
for ramps. That leaves the cause of the first slowdown unresolved.
The [run log](001.md#run-log)
includes the dense HIGGS disk stop and the pilot memory stop. The pilot
retry used the listed macOS allocator settings. The highest successful
group sample was 3,817.4 MiB. The [bounded HIGGS replay](../../atlas_higgs/memory-scores.md)
finished both jobs with the standard allocator.

To reproduce that pass, use the workers and dataset drivers at `81a7af8`
with `cycle.py` and `cycle_guard.py` from `8698905`. That version of the
pass fingerprint covers the workload scripts and excludes the supervisor.
Later passes pin the supervisor as well. Use the current reporting scripts
to verify archived results.

**Decision before cycle 001.** Can we reproduce the published quality at the
current Rust revision, find changed predictions and reduce measured resource
costs? Retain the first valid observation, including slow ones. Investigate
disagreements before claiming an improvement. A cheaper result with missing
rows, different targets, changed decisions or an unverified model is not a
speedup. Keep the cache read-only. Publish aggregates only.

## What counts as a pass?

* Recheck the [pinned catalogue](../README.md#get-one-edition) and its 50
  entries for every pass. Compare against the [original results](../results.json)
  on the same edition, ordered partitions, encodings, threads, seed lists and
  checkpoint rules. These tests are already known. No recipe selection on them.
* Refit all [34 main splits](../../bench-atlas-protocol.md) (196 fits) and
  [five separate follow-ups](../followup.md) (31 fits). Keep the
  [extra](../extras.md) and [scale](../scale.md) schedules, including the
  five ESC folds and their single seed. Compare fresh prediction digests by
  split, engine and seed. Separately reload new native models with `5e70b7e`
  and new XGBoost 3.4.1 models with both 3.2.0 and 3.4.1. This checks
  saved-model compatibility; it is not retraining under both runtimes.
* Run all six [specialists](../../atlas_special/), the
  [streaming controls and native RCV1](../../atlas_stream/),
  [temporal controls and both OTTO variants](../../atlas_temporal/),
  [event](../../atlas_events/) and [vector](../../atlas_vectors/) retrieval,
  [direct SciFact](../../scifact/direct.md), and the
  [three-way HIGGS pilot and dense follow-up](../../atlas_higgs/).
  These tracks have distinct metrics, splits and budgets. The dense HIGGS
  and streaming reference training counts differ by 500,000 rows.
* Report **44** full-data sources (36 with native results, eight independent
  references only). Keep Criteo's one click shard and the four partial
  samples as parser checks. MSLR-WEB10K lacks a verified archive. Include
  failures and missing work in the report, never substitute old measurements.
  Historical ablations and isolated microbenchmarks are separate studies.

## Reading the clocks

One benchmark job at a time, one compute thread per worker except the two
callers in the vector protocol. The shared host can have other workloads.
Report supervised primary test means and population SD over the scheduled
seeds. Report median fit wall and warm p95 per request (512 single rows;
128 batches of 64), with training and serving process high-water RSS
separately. XGBoost constructs a fresh DMatrix; see the distinct
[in-place study](../direct.md). scikit-learn includes the Python boundary.
For specialist tracks keep their own clocks and units. Process-group RSS
samples are **guardrails**, not the worker's high-water RSS: they can miss
short spikes and double-count shared pages. Do not turn successive passes
into paired latency claims. For an optimization, compare matched inputs in
alternating fresh processes; require unchanged quality and disclose costs
that got worse.

The offline checker rebuilds each of the **23 companion receipts** from
the full job result, process record and pass manifest. This binds scores
and timings to the recorded workers even in a partial report. Recreate each
file as compact JSON in its original key order with a final newline.
The receipt keys are `job`, `pass`, `process`, `result`; before
`request_hashes`, `result` came before `process`. The last three values
are file digests. Exclude `receipt` and the separate `allocator` and
`handoff` notes from the process file. Supervised fits have reduced public
records and still need private inputs to rebuild their receipts.

**HIGGS.** The [pilot table](durations.md#higgs) shows the input layout of
the one-epoch online classifier alongside each worker’s peak RSS. For
earlier workers, match `workers.atlas_higgs` to the binary built from the
reviewed [pilot source](../../atlas_higgs/main.rs) at the pass revision.
The driver invokes that binary without arguments. An unknown binary with
no layout record gets no layout label. The [four-epoch CSV trainer](../../atlas_higgs/#dense-follow-up)
is a separate job, with a different model and serving protocol.

**SciFact.** The [direct BM25 worker](../../scifact/direct.md) checks
all 300 top-100 lists against a separate scan. Each pass must reproduce
the [direct ranking digest](../../scifact/direct.json) (IDs and score
bits) and all four quality metrics. The 5,183 documents yield 35,948
terms, 276,425 UTF-8 term bytes and 633,949 distinct term/document
pairs. With 64-bit offsets and 24-byte string headers the logical index
uses 6,498,361 bytes. Worker peak RSS also includes construction and
query buffers. The query percentiles cover three timed rounds after one
warm-up round. The checker bounds build time plus the minimum time for
900 serial calls by the job wall. It does not infer a mean from p95.

**Streaming references.** For [HIGGS, RCV1 and Criteo uplift](../../atlas_stream/),
check each compressed size and digest in filename order and match the
runtime to the pass. Fit and prediction must fit inside the workload
clock. RCV1 threshold selection is part of fitting. For Criteo, recompute
the 80% and 90% split boundaries within each treatment × conversion
group. On each holdout, random AUUC is half the conversion-rate difference.
Ranking treated conversions first and control conversions last gives the
upper limit on area. Reversing that order gives the lower limit.

**RCV1 topic replay.** The [Rust worker](../../atlas_stream/native.md)
compares all 781,265 × 103 decisions to SciPy at 0.18. Check zero differences,
the label counts and both F1 scores. The 101 active centroids have 49,885
postings, a 778,188-byte index and 4,848 bytes of session buffers. With 98
blocks the reported ranks are 49, 94 and 98. They bound the total time
from both sides, since p99 is the maximum. The rate must recover an integer
nanosecond total that fits alongside index construction in the job wall.

When the manifest includes `request_hashes`, each supervised job seals its
fit, export and serving records before the next job starts. Compare the
whole fit record with the result, allowing for model hashes added at export.
For tree and sparse fits, recheck the loss at every round and the earliest
minimum before reducing the curve. Resume and report collection check the
records against that receipt. In each split,
`clocks.requests` follows fit order. Each pair contains SHA-256 digests of
the 512 single-row times and the 128 batch times, in that order. Hash each
array of integer nanoseconds as compact JSON in call order. The offline
checker rejects a repeated series within or across passes that include
these hashes. Earlier reports have one combined clock digest per split.

The [score process](export.md) writes a row count and wall time. Only the
sklearn worker also records its export peak RSS. On private replay, check
each record against the test split. The five inputs needed for follow-ups
keep their prediction files in both tracks. Recheck the exact Float64
byte count and SHA-256 of those files. Compact jobs keep the score record
and the digest from the original export after scratch cleanup.

The full-pass workers require positive request times. The offline wall
check counts at least 1 ns for each request below the median rank: 255
singles and 63 batches. It uses the recorded p50, p95 and p99 as lower
bounds from each rank onward, then adds load and first-call time.

### Time per row

Starting at pass 005, [four-pass windows](batch/README.md) track
mean time per row and the share spent in the slowest requests. Each
window advances one pass. A change of model, training length or
predictions excludes that group from the repeated comparisons.

| Passes | Report | Native splits with lower batch cost on every seed | Repeated increases, all engines |
|---|---|---:|---:|
| 001–004 | [First study](batch-cost-scores.md) | 25/34 | 0/121 |
| 002–005 | [Pass 005](batch/005.md) | 26/34 | 0/121 |
| 003–006 | [Pass 006](batch/006.md) | 24/34 | 0/121 |

After adding a complete numbered pair, collect the latest totals into
a new private pair. Use the same number as the pass. Review the files,
add them to `cycles/batch/` and run the last command to check the
whole history offline.

```sh
bench=benchmarks/bench_atlas
python3 -B "$bench/cycles/rolling_batch.py" --collect "$pass" --publish "$pass/005.json"
python3 -B "$bench/cycles/rolling_batch.py"
```

In [passes 001–004](batch-cost-scores.md), batching the same 64 inputs
reduced mean time per row for every seed in every pass on 25 of 34 main
TabRivet splits, 33 for XGBoost and 34 for sklearn. MovieLens took
24.5–25.8% as much time per row in batches on the native path. In pass
004, ECG5000, Home Credit and Santander cost more per row in batches.
No split met the [repeat threshold](batch-cost.md) for higher batch cost.
The workers always measured singles first.

Run `python3 -B benchmarks/bench_atlas/cycles/batch_cost.py` offline to
check the report against the four archives, including each serving wall
and the bounds implied by p50, p95 and p99. In [the JSON](batch-cost.json)
each model has two `[total_ns, tail_ns, sha256]` records: singles, then
batches. The tail sums the slowest 26 singles or seven batches. Only the
original private pass directories contain every interval. With those
directories, check the job receipts and recompute the totals and hashes
in a new directory:

```sh
python3 -B benchmarks/bench_atlas/cycles/batch_cost.py \
  --runs runs/atlas-cycle-001 runs/atlas-cycle-002 runs/atlas-cycle-003 runs/atlas-cycle-004 \
  --collect runs/batch-cost
cmp runs/batch-cost/batch-cost.json benchmarks/bench_atlas/cycles/batch-cost.json
```

### Elapsed time and UTC order

`wall_s` measures elapsed time on a monotonic clock. A UTC clock can
advance at a different rate. With `process_clock: utc-bounds-v1`, the
supervisor records UTC before launch and after the worker returns, including
scratch cleanup. Stopped workers also retain both times in their process
records. Every finish must precede or equal the next start. The interval
must agree with elapsed time within 50 ms plus 0.1% of job wall, except
that a resource stop during a `--compact` job may leave extra scratch
cleanup outside the elapsed timer. The [duration table](durations.md)
shows the difference separately from gaps and measured costs.

Earlier passes estimated finish as UTC start plus elapsed time. If that
estimate crosses the next start, verify the supervisor log and retain the
original process files. For adjacent successful jobs, a reviewed
`tasks/JOB/handoff-NNN.json` may document the earlier job’s process,
result and receipt write times and the next directory’s creation time.
Use `cycle_timeline.observe_handoff` on the original attempt directories;
collection rechecks those filesystem times and both result hashes. The
offline report reconstructs both receipt hashes from the manifest,
process records and result hashes. It requires all three writes in order
before the next directory was created. The process write is an upper
bound on finish, not a replacement duration. Missing evidence, failed
attempts and overlaps between passes cannot use that bound.

### CPU time in supervised fits

Passes with `fit_cpu` in the manifest also report user and system CPU
seconds for each supervised fit. The serial driver reads
`getrusage(RUSAGE_CHILDREN)` immediately before launching the worker and
after waiting for it. This includes worker startup, reading inputs, training,
validation and writing the model. It excludes split preparation, serving
and the parent driver's own CPU time. One worker is reaped in each interval.
The reported CPU time includes all its threads.

Each report sums the two counters by model and shows the median per-fit
CPU seconds beside each flagged fit wall time. The [cost screen](#cost-screen)
still uses wall time. A wall/CPU gap alone cannot distinguish I/O waits,
scheduling or other causes. Passes without this clock have no CPU estimate.

The [fit comparison](fit-clocks-scores.md) adds up elapsed and CPU seconds
for all 227 supervised fits. For adjacent passes with both clocks, the
[matched-work screen](fit-clocks.md) asks whether the same seeds took
longer **and** used more CPU. Run `python3 -B benchmarks/bench_atlas/cycles/trends.py`
to check these tables offline.

### Cost screen

For each supervised split and engine, compare to the same seeds in the
original study. Flag an increase only if the median and a strict majority
of individual seeds clear **both** limits:

| Cost | Relative increase | Absolute increase |
|---|---:|---:|
| Fit wall | 25% | 1 s |
| Training peak RSS | 10% | 16 MiB |
| Serving peak RSS | 10% | 4 MiB |
| Warm single p95 | 25% | 1 µs |
| Warm batch-64 p95 | 25% | 10 µs |

These are review thresholds, chosen during the first pass to surface
material changes without ranking fractions of a microsecond. A 1/1 flag
has no replication. Keep all observations in the tables, including those
below the thresholds. Use a new alternating comparison to investigate a
flag before attributing it to a version.

## Replay

Use macOS or Linux, Python 3.12, and the [pinned environments and previous
worker](../README.md#rebuild-the-workers). Add `h5py==3.15.1` to the Python
environment. Point `BENCH_ATLAS` at the metadata checkout containing `data/`
or a directory with `docs` and `data` symlinks to the respective roots.
Prepare the 12 exports first. Use a new output directory per pass.

```sh
set -e
base="$PWD/runs/atlas"
pass="$base/cycle-001"
mkdir -m 700 "$pass"
bench=benchmarks/bench_atlas
python3 -B "$bench/inventory.py" "$BENCH_ATLAS" --data "$BENCH_ATLAS/data" > "$pass/inventory.json"
python3 -B "$bench/samples.py" "$BENCH_ATLAS" --data "$BENCH_ATLAS/data" > "$pass/samples.json"

rev=$(git rev-parse HEAD)
export ATLAS_BIN="$base/$rev/release"
cargo build --locked --release -j2 --target-dir "$base/$rev" -p tabrivet -p xtask \
  --features xtask/external-xgb --bin tabrivet --example atlas_native --example atlas_tree \
  --example atlas_higgs --example atlas_topics --example atlas_sessions --example atlas_events \
  --example atlas_vectors --example scifact_direct
export PYTHONPATH="$base/xgb${PYTHONPATH:+:$PYTHONPATH}"
run() {
  "$PY" -B "$bench/cycle.py" "$pass" --revision "$rev" --atlas "$BENCH_ATLAS" \
    --previous "$base/5e70b7e/target/release" --old-xgb "$base/old-xgb" --xgb "$base/xgb" "$@"
}
run --jobs cancer
run
```

The second call skips the verified Cancer job. The runner checks the pass
identity, including driver and executable hashes, on resume. Keep the code
and releases fixed during collection. `--jobs` accepts a subset in the given
order. Run ECG, Bike, Concrete, grouped Concrete (`mixtures`) and Housing
before `followup`. Those five keep their private split files; other supervised
jobs discard scratch after verification. Never publish the run directory.

Plan for at least 6 GiB free for scratch, in addition to the build and datasets.
Dense HIGGS needs about 2.9 GiB of temporary CSV. The runner requires
4 GiB above the disk reserve before it starts this job. The [HIGGS pilot](../../atlas_higgs/memory.md)
requires 1.5 GiB above the reserve for its temporary file. The runner owns the compact
scratch directory, so a stopped worker can leave its receipts and logs
without stranding gigabytes of partial temporary inputs.
The runner takes an exclusive lock on the pass and samples group RSS, host
pressure and free space about once per second. It stops the isolated job on
pressure, at `--rss-mib 4608`, below `--reserve-mib 1024` or after `--timeout
5400` seconds per job. These are sampling limits, not OS allocation caps.
On Linux the pressure check uses available host memory, not container limits.
On failure inspect `tasks/JOB/attempt-*/stderr`, `stdout` and `process.json`.
After resolving the cause, use `run --jobs JOB --retry`; this creates another
attempt and preserves the earlier one. A complete receipt is never replaced.
Keep the entire numbered sequence, including failed and interrupted attempts.
Both resume and report collection reject missing attempt numbers, extra
attempts after a receipt, and receipts pointing to a failed process.
If a Darwin retry uses special allocator settings, record the environment
before launching it in `tasks/JOB/allocator-NNN.json`, using the attempt
number. The reporter accepts only `MallocLargeCache`, `MallocAggressiveMadvise`
and `MallocSpaceEfficient` with string values `"0"` or `"1"`. It lists the
settings alongside successful and failed attempts. This file documents the
environment; set the variables separately when running the command.

### Measure checkpoint overhead

Run `python3 -B benchmarks/bench_atlas/cycles/checkpoints.py` to check the
[48 matched pairs](checkpoints-scores.md) against the
[measurements](checkpoints.json), without loading the datasets.

To rerun the [protocol](checkpoints.md), use the pinned Python environment
and the retained, noncompact Cancer, grouped Concrete (`mixtures`), Bike
and Bank folders from the [original study](../README.md#run-and-inspect).
Build the checkpoint-capable CLI and scorer from the same checkout. Set
`STUDY` to the root containing the four original folders.

```sh
cargo build --locked --release --bin tabrivet --example atlas_native
"$PY" -B benchmarks/bench_atlas/cycles/checkpoints.py \
  --study "$STUDY" --release target/release --collect runs/checkpoint-pairs
```

Each pair saves the same best model. A longer interval is useful when
saving takes a substantial share of fit time and the extra work after
a hard stop is acceptable. The default is still one epoch.

## Measure Fashion-MNIST preparation

Check the [eight preparations](fashion-scores.md) offline with
`python3 -B benchmarks/bench_atlas/cycles/fashion.py`. The [protocol](fashion.md)
compares Python process peaks through split preparation. Four alternating
pairs include source checks and writing the identical input files. The
median paired wall increase was 2.8% of the original median.

Use the pinned exports and Python environment from [Replay](#replay).
Extract both readers into an existing private parent so later changes
to the working checkout do not affect the comparison.

```sh
set -e
git show 82c5d54:benchmarks/bench_atlas/splits.py > runs/atlas/original.py
git show 8a74ca2:benchmarks/bench_atlas/splits.py > runs/atlas/byte.py
"$PY" -B benchmarks/bench_atlas/cycles/fashion.py --atlas "$BENCH_ATLAS" \
  --original runs/atlas/original.py --candidate runs/atlas/byte.py \
  --collect runs/atlas/fashion-pairs
python3 -B benchmarks/bench_atlas/cycles/fashion.py --input runs/atlas/fashion-pairs/fashion.json
```

## Recheck Forest Cover margins

Run `python3 -B benchmarks/bench_atlas/cycles/margin_replay.py` to check the
[aggregate](margins.json) offline. To recompute it, keep the original
noncompact Forest Cover split, including the sklearn model and score files.
Use the [pinned Python environment](../README.md#rebuild-the-workers).
The measured NumPy build used Apple Accelerate on macOS AArch64.
`threadpoolctl` listed no managed BLAS libraries; the worker set the
single-thread environment before importing NumPy.

```sh
"$PY" -B benchmarks/bench_atlas/cycles/margin_replay.py \
  --cover runs/atlas/main/cover --output runs/atlas/cover-margins.json
```

The [protocol](margins.md) fixes the tolerance and requests. The original
[repeated-row diagnostic](../margins.py) compares repeated copies against
one row. This replay compares **different contiguous rows** against a full
export. On the 64 probes, batches of 8, 16 and 64 matched that export, but
32 did not. There is no single size above which all calls agreed.

## Replay recurring single-row flags

Verify the [results](latency-scores.md) without data using
`python3 -B benchmarks/bench_atlas/cycles/latency.py`. The
[paired latency protocol](latency.md) fixes six blocks, both process
orders and two serving paths. Keep the original Cancer and Fashion-MNIST
models from a [noncompact study](../README.md#run-and-inspect) and use
the [pinned environment](../README.md#rebuild-the-workers), including
`ATLAS_XGBOOST` for 3.4.1. With a full Git checkout, create two private
worker directories and a new output directory:

```sh
set -e
for rev in 5b3449c 82c5d54; do
  dest="runs/atlas/serving-$rev"
  mkdir "$dest"
  git archive "$rev" | tar -x -C "$dest"
  cargo build --locked --release -j1 --manifest-path "$dest/Cargo.toml" \
    -p xtask --features external-xgb --example atlas_tree
  cp "$dest/target/release/examples/atlas_tree" "$dest/"
  cp "$dest/benchmarks/bench_atlas/linear.py" "$dest/"
done
"$PY" -B benchmarks/bench_atlas/cycles/latency.py \
  --study runs/atlas/main --collect runs/atlas/latency-pairs \
  --original runs/atlas/serving-5b3449c --current runs/atlas/serving-82c5d54
python3 -B benchmarks/bench_atlas/cycles/latency.py --input runs/atlas/latency-pairs/latency.json
```

The release hashes can differ in a new build. Keep the library, model,
probe and score files fixed. Run alone on the benchmark host. Compare
within pairs: these estimates do not time a library upgrade.

## Replay Housing and Ames serving

The [regression replay](homes-scores.md) uses the two worker directories
and environment above. Keep **Housing and Ames** from the original
noncompact study. The [four checks](homes.md) use the same seven models
and 64-row probes in both orders, including the original Ames ridge
rounding difference against a full export.

```sh
python3 -B benchmarks/bench_atlas/cycles/homes.py
"$PY" -B benchmarks/bench_atlas/cycles/homes.py \
  --study runs/atlas/main --collect runs/atlas/homes-pairs \
  --original runs/atlas/serving-5b3449c --current runs/atlas/serving-82c5d54
python3 -B benchmarks/bench_atlas/cycles/homes.py --input runs/atlas/homes-pairs/homes.json
```

The first command checks the published tables offline. In this replay,
XGBoost batch p95 on Ames rose from 294 to 352 µs, below the 25% threshold.
Two of nine pairs in each order crossed both limits.

## Replay three serving builds

None of the three main Bike Sharing flags reproduced in the
[24 triples](bike-serving-scores.md). Median XGBoost single-row p95 was
19.771 → 18.334 → 18.375 µs (original → 002 → 003). Ridge single-row p95
rose between the two pass builds even though they ran identical Python
code. Only one of three 002-first pairs crossed both limits, so this
contrast also missed the [decision rule](bike-serving.md). This comparison
uses the original 14 channels, not the expanded follow-up's 111.

Check the results offline with `python3 -B benchmarks/bench_atlas/cycles/bike_serving.py`.
To repeat the measurement, keep the original noncompact main Bike split,
including the three tree models, ridge coefficients and score files.
Use the [two serving builds](#replay-recurring-single-row-flags) and
repeat the build loop for `c52ed6f` to add a third directory. From this
checkout, in the same environment with `ATLAS_XGBOOST` set:

```sh
serve_three() {
  "$PY" -B "benchmarks/bench_atlas/cycles/$1.py" \
    --study runs/atlas/main --collect "runs/atlas/$2" \
    --original runs/atlas/serving-5b3449c --current runs/atlas/serving-82c5d54 \
    --third runs/atlas/serving-c52ed6f
}
serve_three bike_serving bike-serving
python3 -B benchmarks/bench_atlas/cycles/bike_serving.py \
  --input runs/atlas/bike-serving/bike-serving.json
```

The first launch stopped at the host pressure check before starting
any workers. All 72 fresh processes ran after pressure returned to normal.
The sampled group peak was 183.45 MiB under a 768 MiB ceiling.

### Expanded inputs

None of the five flags met the paired rule in the [30 triples](expanded-scores.md).
Bike ridge batch p95 went from 13.896 to 28.000 µs, but just one of
three pairs in each order crossed both limits. The only increase to
meet the rule in the ten diagnostic comparisons was Bike ridge single-row
p95 between 002 and 003, which ran identical Python scripts.

Verify the [measurements](expanded.json) without downloading the data:

```sh
python3 -B benchmarks/bench_atlas/cycles/expanded.py
```

The [five additional flags](expanded.md) use 111 channels for Bike and
30 for Concrete. Keep the saved [follow-up](../followup.md) models, test
scores, probes and served outputs. Use the same three serving directories
and environment as above. To run all 30 triples from scratch:

```sh
"$PY" -B benchmarks/bench_atlas/cycles/expanded.py --fresh \
  --study runs/atlas/followup --collect runs/atlas/expanded \
  --original runs/atlas/serving-5b3449c --current runs/atlas/serving-82c5d54 \
  --third runs/atlas/serving-c52ed6f
python3 -B benchmarks/bench_atlas/cycles/expanded.py --fresh \
  --input runs/atlas/expanded/expanded.json
```

The first launch timed out during admission. Host pressure stopped the
second before it recorded any outputs and the third after three complete
Bike tree triples. Its next worker wrote predictions but no timings.
The fourth launch retained the nine completed processes and ran 81 more
in 35.45 s, with a sampled group peak of 183.00 MiB under a 768 MiB limit.
Batch p95 exceeded 1 ms in all nine retained tree processes and none of
the 45 later tree processes. All 54 count in the comparison.

To resume that collection, replace `--fresh` with `--recover STOPPED
--reviewed SHA256` and choose a new destination. `STOPPED` is the original
measurement directory. Hash the sorted compact JSON map of relative file
names to their SHA-256 digests, including incomplete output. The
[collector](serving_recovery.py) checks this inventory, the original
workers and all retained clocks against the reviewed prefix. It copies
whole triples in schedule order and restarts the first incomplete triple.
The offline published check requires that exact prefix.

### Seven more splits

Of the [other 14 recurring flags](recurring-scores.md), only ridge on
Energy heating crossed the [paired thresholds](recurring.md) against
either build. Its single-row p95 was 20.188 → 43.750 → 21.730 µs.
Build 002 crossed in two of three pairs in each order. Build 003, using
the same script, crossed in one of three original-first pairs and none
of the reverse pairs. Housing's XGBoost batch p95, flagged in three full
passes, stayed between 230 and 233 µs across the three replay medians.

Run the first command offline. To measure, use `serve_three` above with
the original MovieLens, Housing, grouped Concrete, Energy heating and
cooling, Ames and ECG5000 directories. MovieLens needs all three CSR
probe files: `probe.ptr`, `probe.col` and `probe.f32`. Keep all saved
models, full test scores and probe outputs in place.

```sh
python3 -B benchmarks/bench_atlas/cycles/recurring.py
serve_three recurring recurring
python3 -B benchmarks/bench_atlas/cycles/recurring.py \
  --input runs/atlas/recurring/recurring.json
```

Host pressure blocked the first launch before measurement. The retry
ran all 324 processes in 170.62 s. Sampled group RSS peaked at 183.33 MiB
under a 768 MiB ceiling. The tables use each worker's high-water RSS.

## Replay the four native pass 003 flags

Check the [paired results](native-003-scores.md) and
[measurements](native-003.json) without datasets:

```sh
python3 -B benchmarks/bench_atlas/cycles/native_003.py
```

The 72 fits matched the original selected models, test predictions and
scores. Both builds also agreed on all six validation curves. None of the
six seed medians crossed both cost limits. Three individual pairs did:
one each on Santander, IEEE-CIS and Housing. All 46,080 timed requests
are from complete pairs.

Host memory pressure stopped the first four attempts. Group RSS is the
highest one-second sample, distinct from the worker peaks in the tables.

| Attempt | Wall s | Group MiB | Evidence used |
|---|---:|---:|---|
| 1 | 47.95 | 2,441.30 | 16 verified Santander and IEEE-CIS input files, no fits |
| 2 | 6.43 | 425.19 | None. No input export finished. |
| 3 | 49.40 | 1,597.52 | None. The Santander validation CSV was incomplete. |
| 4 | 658.89 | 213.83 | 19 complete pairs with their original clocks |
| 5 | 224.16 | 260.66 | 17 fresh pairs, starting with both sides of IEEE-CIS in block 4 |

In attempt 4 the unmatched original IEEE-CIS fit and serving process
took 41.37 s together. The other build finished two epochs. We excluded
that entire pair, including the original's 640 timed calls. The
comparison uses the restart from seed 42. The last attempt's wall
excludes time spent on the retained work.

## Recover the pass 003 training inputs

Use the [original environment and workers](../README.md#rebuild-the-workers)
at `7ed8b30`. Build `tabrivet` and `atlas_native` at `c52ed6f` as in the
[full pass](#replay). For a new run from raw archives, omit
`--recover-tables` below. Give every collection its own directory.

The [paired training replay](native-003.md) can use source exports from
a pressure stop **before the first fit**. If the stopped directory
contains only the guard logs and complete `santander` and `ieee` folders,
pass it to `--recover-tables`. Choose a fresh destination. The driver
checks the split, row order, labels, CSVs and recipes, copies the inputs,
and verifies them again. It prepares ESC-50 fold 3 and Housing from
source. All 72 fits and all serving calls run fresh.

```sh
rev=$(git rev-parse c52ed6f)
"$PY" -B benchmarks/bench_atlas/cycles/native_003.py \
  --collect runs/atlas/native-003-retry --atlas "$BENCH_ATLAS" \
  --original runs/atlas/7ed8b30/target/release --current "runs/atlas/$rev/release" \
  --recover-tables runs/atlas/native-003-stopped
```

The earlier preparation's peak and wall are reported separately from
the new run. To inspect the fresh report, run:

```sh
python3 -B benchmarks/bench_atlas/cycles/native_003.py \
  --input runs/atlas/native-003-retry/native-003.json
```

**If pressure stops the second fit in a pair:** keep that attempt in
place, including the partial checkpoint. Check the release hashes,
guard record, split files and consecutive `verified` lines. Fingerprint
the directory after review:

```sh
python3 -B benchmarks/bench_atlas/cycles/batch_recovery.py runs/atlas/native-003-retry
```

Run the collection command again with a fresh destination. Keep
`--recover-tables` if the interrupted run used it. Add `--recover-pairs
runs/atlas/native-003-retry --reviewed SHA256` with the reviewed digest.
This needs the original release binaries and at least one complete pair.
The collector checks each selected model, epoch history, test and probe
export and request series. It copies only the inputs and complete pairs,
then reruns both sides of the interrupted pair from the scheduled seed.
The first side's completed measurement stays in the stopped directory.
Its time, the partial training loop and the retained pairs count against
the earlier process wall. Only complete back-to-back pairs enter the
comparison.

## Replay the pass 004 batch reversals

On ECG5000, Home Credit and IEEE-CIS, the pass 004 native worker had
lower batch p95 than the tree worker in **30 of 30** matched comparisons.
XGBoost had the better test score on all three splits. None of the 48
native 004 serving processes reached its split's [pass 004 cutoff](native-004.md).
On 20 Newsgroups, seven of 18 pairs crossed both slowdown limits against
the original worker, but no seed median did.

Home Credit fit wall went from 34.118 to 25.133 s at the median.
The new worker finished first in only three of six pairs. Fit CPU
medians were much closer: 18.316 and 17.903 s. The [results](native-004-scores.md)
do not establish a training speedup or explain the earlier delays.

Host pressure stopped the first two attempts. The third copied the
first attempt's two prepared tables and five complete pairs. All three
attempts used the same workers and 4,608 MiB group limit.

| Attempt | Wall s | Group sample MiB | Work retained |
|---|---:|---:|---|
| 1 | 429.76 | 1,888.36 | Five training pairs. Excluded four epochs of the next fit. |
| 2 | 27.16 | 184.52 | None. Stopped after two epochs of that fit. |
| 3 | 104.76 | 1,756.88 | Sixth pair from scratch, missing models, all exports and 48 serving triples. |

Check the [published measurements](native-004.json) offline:

```sh
python3 -B benchmarks/bench_atlas/cycles/native_004.py
```

The [protocol](native-004.md) checks four native batch flags, three
comparisons with XGBoost and one training flag. Use the [original
releases and environment](../README.md#rebuild-the-workers) at `7ed8b30`
and [build the pass workers](#replay) at `3128ce0`. Set `ATLAS_XGBOOST`
to the 3.4.1 library. Keep `ecg` and `news` from the original study,
including their split metadata, model files, rows, subset mask, test
predictions and probe outputs. The collector rebuilds Home Credit and
IEEE-CIS from their pinned archives. Each table reader exits before
training starts.

```sh
rev=$(git rev-parse 3128ce0)
"$PY" -B benchmarks/bench_atlas/cycles/native_004.py \
  --collect runs/atlas/native-004 --atlas "$BENCH_ATLAS" --study runs/atlas/main \
  --original runs/atlas/7ed8b30/target/release --current "runs/atlas/$rev/release"
python3 -B benchmarks/bench_atlas/cycles/native_004.py \
  --input runs/atlas/native-004/native-004.json
```

Use an empty destination name and at least 8 GiB free. Add `--data
'@data/'` for a separate `TABRIVET_DATA_ROOT`. Keep the per-worker files
private. The second command checks the aggregate and prints the report.

**If pressure interrupts the first fit of a new Home Credit pair:**
keep the stopped directory intact. Check the original worker hashes,
the guard record and the completed pairs in the log. The inventory
command hashes all files, including the interrupted checkpoint:

```sh
python3 -B benchmarks/bench_atlas/cycles/batch_recovery.py runs/atlas/native-004
```

Use a new `--collect` destination and add `--recover-fits
runs/atlas/native-004 --reviewed SHA256` with the reviewed digest.
The collector rechecks both tables and the completed pairs, copies
their input files, logs, fit records and selected weights, then starts
the interrupted pair from seed 42. It verifies all test exports before
timing any requests. The report charges the retained fit times to the
stopped process group. This recovery path requires at least one complete
pair and a partial epoch history for the next fit. It rejects a completed
first fit in that next pair, or any existing prediction or serving data.

## Recheck ESC-50 training memory

Fold 2 reported a 74.00 MiB XGBoost worker peak in the original study
and 112.67, 114.56 and 112.23 MiB in passes 001–003. In the
[paired replay](esc-memory-scores.md) the original worker itself peaked
at 111.94–114.67 MiB. Median peaks were 112.96 MiB for the original and
112.33 MiB for the pass 002 worker. None of the six pairs crossed the
[two memory thresholds](esc-memory.md). The replay does not explain the
earlier 74.00 MiB observation.

The first command checks the published comparison offline. To rerun it,
use the [two serving builds](#replay-recurring-single-row-flags) and
XGBoost 3.4.1. Set `ATLAS_BIN` to the pass 002 release built as in
[Replay](#replay). Its native CLI and encoder recreate the seven input
files from the [ESC-50 archive](../sensors.md) before the 12 tree fits.

```sh
python3 -B benchmarks/bench_atlas/cycles/esc_memory.py
rev=$(git rev-parse 82c5d54)
ATLAS_BIN="$PWD/runs/atlas/$rev/release" \
  "$PY" -B benchmarks/bench_atlas/cycles/esc_memory.py \
    --data "$BENCH_ATLAS/data" --collect runs/atlas/esc-memory \
    --original runs/atlas/serving-5b3449c/atlas_tree \
    --current runs/atlas/serving-82c5d54/atlas_tree
python3 -B benchmarks/bench_atlas/cycles/esc_memory.py \
  --input runs/atlas/esc-memory/esc-memory.json
```

The collector accepts `--data '@data/'` and requires a fresh private
directory. Its sampled group ceiling is 1,536 MiB, with a 1,024 MiB disk
reserve and 2,400 s wall limit. The comparison uses each training
process's own high-water RSS.

## Recheck classifier training

Verify the [fit table](classifiers-scores.md) offline with
`python3 -B benchmarks/bench_atlas/cycles/classifiers.py`.
The [Bank and HAR protocol](classifiers.md) uses the original
[worker build and Python environment](../README.md#rebuild-the-workers)
and the pass 002 release at `82c5d54`. Build the latter using the
[pass instructions](#replay) in a checkout of that revision. Run from
this checkout, with `BENCH_ATLAS` set to the pinned metadata and data
root. The collector recreates all six recipes and both splits from the
verified exports. It needs a new private destination.

```sh
rev=$(git rev-parse 82c5d54)
"$PY" -B benchmarks/bench_atlas/cycles/classifiers.py \
  --collect runs/atlas/classifier-pairs --atlas "$BENCH_ATLAS" \
  --original runs/atlas/7ed8b30/target/release --current "runs/atlas/$rev/release"
python3 -B benchmarks/bench_atlas/cycles/classifiers.py \
  --input runs/atlas/classifier-pairs/classifiers.json
```

Use `--data '@data/'` if the exports are under `TABRIVET_DATA_ROOT`.
Encoding, scoring and serving use each fit’s own selected model. The
temporary test matrices are discarded after their digests and scores
are checked. Keep the raw training and timing logs for independent review.

## Generate and verify a report

From the same shell, preview the verified jobs or write the first full report
to a private review directory. Use a fresh three-digit number for every pass.

```sh
python3 -B "$bench/cycle_report.py" --collect "$pass"
mkdir "$pass/report"
python3 -B "$bench/cycle_report.py" --collect "$pass" --publish "$pass/report/001.json"
python3 -B "$bench/cycle_report.py" --input "$pass/report/001.json"
```

`--publish` writes the local JSON and Markdown pair only after all 58 jobs
pass. The number counts 34 main jobs, one five-task follow-up and 23 other
jobs. It checks every input digest, recomputes nearest-rank percentiles from
the 640 timed requests per supervised fit, checks wall times, and rechecks
the two runtime comparisons. The six partial or unavailable entries still
appear in the report. Only the resulting pair belongs in this directory.
Keep the first report and its failed-attempt history when a later pass
changes an answer.

With no arguments, `cycle_report.py` checks all archived pairs offline using
only standard-library Python 3.11+. It rejects reused job receipts, duplicate
split-clock digests and overlapping pass intervals. Matching XGBoost or
sklearn file hashes must have matching byte counts. TabRivet records a
content hash, which does not cover the entire file. Each split digest covers
the private fit, score and serving records for all its models.

Even when predictions change, the [holdout checks](holdout_scores.py)
require an integer number of correct classifications. On binary tasks
some split of those hits between the two classes must give the reported
macro-F1. AUC must be possible with half credit for ties. For probability
outputs, each mistake puts a lower bound on log loss and, for binary
tasks, on the Brier score. For regression on *n* rows, RMSE must lie
between MAE and √*n* × MAE. Rossmann's percentage error always uses
the same 40,282 positive sales.

The checker also rejects unexpected fields in runtime and supervised
records before publication. It cross-checks schedules, quality and resource
limits. For Amazon and RetailRocket it checks that requests with a known
last product and requests served by popularity add up to the full replay.
Recall and NDCG use the number of timestamp groups as weights. The worker
clock includes five index builds and both serving methods. Building the
index includes popularity, so those build times count once.

For [SIFT and GloVe](../../atlas_vectors/), the checker distinguishes
missing neighbors from queries with misses. It verifies the cutoff ties,
SciPy audit, index size and throughput. The 1,250 timed batches share
two callers, so the minimum total implied by their p50, p95 and p99
must fit **twice** the search wall. The job includes one build and one
search wall, plus transfer and verification.

All three HIGGS jobs must agree on the 500,000 test labels (264,507
positives). The streaming fit includes all 265,111 validation positives
as well. The [offline checker](higgs_replay.py) checks the seven AUCs
against the number of positive–negative pairs, allowing half credit for
ties. It also checks the pilot's 20-round patience, the dense model's
earliest validation minimum and whether the reported errors are possible
at the stated log loss. These checks apply to partial passes too.

The [temporal checks](temporal_replay.py) verify the series count at
each M5 level and recompute WRMSSE as the equal-weight mean of the 12
level scores. For RelBench churn they match the split sizes to the
supervised task, check that the 91-day outcomes do not overlap and test
ROC-AUC against the 138,485 negatives and 213,400 positives. Criteo
Click Logs contributes one parser check: 1,529,035 rows, 49,044 positive
labels, 13 numeric and 26 categorical fields. Nulls and empty strings
have separate counts. This shard contributes no fit or log loss.

For HIGGS and the six temporal jobs, the measured phases must fit their
enclosing timers. The checker recomputes
OTTO recall from clicks, carts and orders and reconciles popularity,
recent hits and repeat counts across workers. For OTTO list generation,
the total time must also cover the minimum implied by the block p50,
p95 and p99. It then regenerates the Markdown and its SHA-256
link to the aggregate. Rechecking raw scores, request samples or row order
requires the private run or a new replay.

After reviewing and adding a new pair here, run
`python3 -B benchmarks/bench_atlas/cycles/trends.py --write` to rebuild
the history, job durations, serving percentiles, [engine comparisons](engines.md),
[loading and first predictions](startup.md), [test exports](exports.md),
[recommendation routes](recommendations.md), [session results](sessions.md) and charts.
With no arguments this checks every pair and all summaries
offline. Number reports in time order, starting at `001` without gaps.

### Rebuild the interactive charts

Run `python3 -B benchmarks/bench_atlas/cycles/progress.py --write` after adding
a pass. Commit the [Pages data](../../../docs/benchmarks/progress.json) and
any changes to the [paired memory chart](../../../docs/assets/atlas-memory.svg)
with the report. The default check (omit `--write`) runs in CI and before a Pages
deployment. It verifies the numbered reports and regenerates the public
summary without accessing datasets, individual predictions or private logs.

The comparison uses the same unrounded test means and median costs as
[engines.md](engines.md). CPU is the median of each fit’s user plus system
seconds, available from 004. Missing CPU and unsampled process groups stay
null. A ratio on the dashboard is **reference cost divided by TabRivet
cost**, the reciprocal of the percentages in the report. A ratio above 1
favors TabRivet. Quality uses the direction of each split’s primary metric.
