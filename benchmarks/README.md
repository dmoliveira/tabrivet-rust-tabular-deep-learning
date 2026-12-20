# Reproducible CPU comparisons

[Benchmark charts](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/evaluation.html) · [Interactive timings](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/latency.html) · [Metric definitions](../docs/metrics.md)

**↓ Lower is better** for error, latency and memory. **↑ Higher is better**
for accuracy, F1 and throughput. Compare only the same task, data split and
batch size.

## Bench Atlas

[Explore 50 catalogue entries](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/bench-atlas.html)
or open the [score and cost tables](bench_atlas/scores.md). The
[replay guide](bench_atlas/) covers external data, the Rust workers,
Python references and version checks. Check the aggregates offline with
`python3 -B benchmarks/bench_atlas/report.py`. For the two batch-latency
gaps, see [the same model on two Rust builds](bench_atlas/width64/)
and [32 vs 64 hidden units](bench_atlas/compact-scores.md).

## Reproduce a report

The built-in comparisons use Rust commands and workers. From the
repository root, start with the offline Iris example:

```sh
cargo xtask verify
cargo xtask compare --task binary
```

`verify` checks the published process records, summaries, chart files and historical
container results. `compare` fits TabRivet, checks predictions and creates
a new `runs/compare.*/` directory. Open its `report.html` offline. Without
`--xgboost`, the quality chart and table label the archived XGBoost scores
from `native-response-2026-12-13`. Only locally timed workers appear on
the latency chart. Only fresh fits appear in the training RAM chart.
Validation inputs must match the archived SHA-256.

Already have predictions? [Rescore 15 saved runs](#rescore-saved-folds)
with the inference build. The examples include both whole-group folds
and forecasts that start partway through the original table.
For class recommendations, [replay three networks and XGBoost](#class-shortlist-sessions),
then [compare time and RAM for owned and borrowed results](#class-shortlist-latency).

### Export paired timings as JSON

Use these commands to read the same measurements as the interactive
charts. They check the archives offline and print one JSON document each.
To read your own measurement, put its directory after `--archive`.

```sh
cargo xtask ensemble-inputs --archive --json > inputs.json
cargo xtask row-projection --archive --json > rows.json
cargo xtask rank-inputs --archive --json > ranking.json
cargo xtask rank-projection --archive --json > queries.json
cargo xtask rank-session --archive --json > sessions.json
cargo xtask class-speed --archive --json > class-speed.json
cargo xtask row-groups --archive --json > row-groups.json
```

In `inputs.json`, find the entry in `workloads` with `primary: true`.
It describes Bank Ramp 9, `raw`, up to 64 rows. Read `metrics.warm_ns`
for the time per request ↓: **66,303.3 → 52,235.8 ns**. Read
`metrics.rows_per_second` for the rate ↑: **963,176 → 1,222,543**.
The final short batch counts as one request with 46 rows.

| Field | How to read it |
| --- | --- |
| `sides` | Order of every pair: previous/current builds, or batch/session in `sessions.json`. |
| `metrics.*.pairs` | Six measured rounds, excluding warm-ups. `previous` and `current` are the two medians. |
| `paired_delta`, `wins` inside a measure | Median of second minus first within rounds, and how often the second side did strictly better. Lower time and RAM or higher throughput wins. |
| `metrics.peak_bytes`, `metrics.peak_mib` | Exact process peaks in pairs, then a paired MiB summary. Missing readings stay `null` and suppress the summary and speed recommendation. |
| `heap`, `calls_per_probe` | Allocations, resizes, frees and bytes for one full warmed pass on each side, plus the number of calls in that pass. |
| `metrics.session_buffer_bytes` in `ranking.json` | Previous and current retained capacities per session. Both sides can allocate zero bytes inside the loop and still differ here. |
| `metrics.criteria`, `decision.adopt` | Per-workload checks and whole-build decision. `rank-session` instead reports `recommend_session` on each workload. |

For request sizes and timing boundaries see [shared inputs](#shared-ensemble-inputs),
[single-model scoring](#cpu-projection-at-width-32) and
[ranking](#cpu-projection-at-width-16), including [categorical inputs](#cpu-ranking-with-categorical-inputs). The JSON retains the separate
histogram clock's p50, p95 and p99 per round. The compressed archives
also include the full histograms and excluded warm-ups.

## Dataset atlas

```sh
cargo xtask atlas --archive --only motion
cargo xtask atlas --only energy
cargo xtask atlas
```

The first command verifies the [published run](results/native-atlas.json)
offline and prints one dataset. The other two fit just Energy or **all
20 bundled datasets** and score validation. Each fit uses its recipe's
seed and CPU settings. No search, calibration, voting at prediction time
or class threshold selection is part of the atlas. On Microsoft Web,
`votes.yaml` is a separate training recipe with a peer-vote input.

To reproduce all **27 fits** including the hourly Bike Sharing table and
final test scores, run:

```sh
cargo xtask bike
cargo xtask atlas --hourly --include-test
```

Look in `runs/atlas.*/` for the combined manifest. Each recipe folder
has its own `atlas.json`, configuration, epoch log and checkpoints.
For each split the report pairs a [no-feature reference](../docs/analysis.md#set-a-baseline-before-fitting)
with `evaluate` on the same rows. Ranking uses expected random-order
NDCG@10, with the same positive-gain queries as the learned ranker.
`training`, `scan` and `evaluate` each measure one fresh release process
including startup and I/O, with wall seconds and peak RSS bytes. A scan
reads training and comparison data; evaluation loads the best model and
scores only the comparison CSV. `fit_seconds` is the inner training
timer. Build, candidate generation and checkpoint inspection are outside
the timings. The archived run used Rust 1.100.1 on an Apple M5 Pro with
macOS 26.4.1. Other processes were active. These are single-run costs.
All 26 fits repeated from the [previous atlas](results/native-atlas-review.json)
matched their original model content hashes, split profiles, references
and scores exactly. Times and memory come from the new run. Airfoil matches
the seed-42 logged network in [the paired study](#airfoil-self-noise).
The [first atlas](results/native-atlas-signals.json) contains 24 fits.

To inspect generated candidates without fitting, choose new directories:

```sh
cargo playbook --only retail --prepare retail-rows
cargo playbook --peer-votes --prepare web-rows
cargo tabrivet baseline web-rows/ranking.yaml
cargo tabrivet baseline web-rows/votes.yaml
```

`--test` also writes test candidates. The wider Web tables support both
recipes. For source attribution, split rules and candidate construction,
see the [example data notes](../examples/README.md).

## Live XGBoost

For a model comparison always include the official **XGBoost gbtree**
baseline. Supply its 3.4.1 shared library (`libxgboost.so`,
`libxgboost.dylib` or `xgboost.dll`) and make its runtime dependencies
available to the loader. The optional `xgb` Rust binding needs libclang
at build time. Only the separate `trees` worker loads that library.
Replace `PATH` with the library filename.

```sh
cargo xtask compare --xgboost PATH --trials 3 --batches 1x20000 32x5000 512x2000
cargo xtask verify runs/compare.EXAMPLE
```

The first run prepares and verifies [Bike Sharing](../docs/evaluation.md)
unless you select `--task binary` or `--task multiclass`. Use
`--task regression` for Bike alone. Run on a quiet host and record the
CPU (`--cpu "Apple M5 Pro"`), OS, toolchain and revision. The driver
checks the runtime version, hashes the library, rotates the worker order
and checks the raw samples before producing an interactive report.

| Option | Use |
| --- | --- |
| `--quality-only` | Select and score models, recording peak RAM for fresh fits. Skip inference timing. |
| `--include-test` | Also score the reserved split after selection. Requires fresh fits with `--xgboost`. |
| `--reuse runs/compare.EXAMPLE/pairs` | Validate and reuse frozen inputs, models and references. Use pairs fitted with `--xgboost` for live comparisons. |
| `--standalone` | Time the inference-only build on the same model. |
| `--previous PATH` | Also time a previous Rust `response` executable saved outside the build tree. |
| `--batches 1x10000 32x5000` | Pass rows per call × timed calls. Use 1–1024 rows and 1,000–1,000,000 calls. |
| `--output NEW_DIRECTORY` | Keep all results in a named fresh directory. |

For the held-out quality comparison, train fresh models and omit timings:

```sh
cargo xtask compare --xgboost PATH --quality-only --include-test
```

The report shows test and validation separately. For each metric, read
the median of three seeds, then check the range below it. The **same**
Iris accuracy can hide different log loss because the probability assigned
to a true label matters even when both models guess correctly.

For example, build an earlier `response` with `cargo build --locked
--release --example response`, save that executable and record its revision.
After a change, run:

```sh
cargo xtask compare --xgboost PATH --reuse runs/compare.EXAMPLE/pairs --previous /path/to/old-response
```

Reuse is for inference changes. Retrain to compare learning or selection.
Use trusted workers and fixtures. The reader accepts the original NPY v1
float64 references from the December runs as well as new CSV and JSON files.

## Cost of a group breakdown

[Walkthrough and charts](../docs/groups.md#what-does-grouping-cost) ·
[Raw trials](results/native-group-costs.json) · [Grouped vs overall](../design/group-costs.md) ·
[Overall-only control](../design/group-control.md)

How much does `--group-by` add to a detailed report? Compare three
fresh CLI processes: overall at `0c6fc8c`, overall at `5c3d7ec`, then
overall **and** each group at `5c3d7ec`. After one warm-up per mode,
run all six permutations of those three jobs. Every mode scores the
same file with the same frozen seed-42 model.

| Recipe | Evaluation file | Rows | Group | Groups |
| --- | --- | ---: | --- | ---: |
| [Bank Marketing](../examples/bank/classifier.yaml) | Validation | 8,238 | `day_of_week` | 5 |
| [Smartphone HAR](../examples/motion/classifier.yaml) | Validation | 1,390 | `subject` | 4 |
| [MSNBC](../examples/msnbc/next.yaml) | Reused test | 37,276 | `lag1` | 17 |
| [Invented reviews](../examples/reviews/triples.yaml) | `grouped.csv` | 6 | `focus` | 2 |
| Bank × 128 | 128 copies of validation, one header | 1,054,464 | `day_of_week` | 5 |

The [driver](../xtask/src/compare/group_costs/collect.rs) fits training
CSVs and selects checkpoints on validation before measurement. Both
inference-only builds use one CPU thread. Tabular evaluation uses
`--detailed --batch-size 512`; text uses `text evaluate --batch-size 128`.
Both binary tasks include `--review-percent 10,25,50`. No SVG output.
All 105 processes must reproduce the same detailed overall scores for
their input. The seven grouped reports per input must also agree in full.
As an independent check, filter the four original files by group, keep
row order and run the previous CLI on each subset. At batch size one, all
28 groups and four pooled reports matched exactly.

Measure wall time ↓ from launch through JSON output and exit, and peak
resident RAM ↓ at exit, in bytes (1 MiB = 1,048,576 bytes). Keep missing
peaks as `null`. Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, other processes
active, no cache flush. Compare the medians and the median of within-round
differences separately. On Bank × 128 the extra weekday reports cost
**+23.809 ms** and **+0.094 MiB** paired. Overall-only evaluation also
regressed against the prior CLI by **+12.305 ms** and **+0.102 MiB**.
This repeated input exercises a spill after 1,048,576 binary scores.
It supplies no independent evidence about predictive quality.

```sh
cargo xtask group-costs --archive
cargo xtask group-costs --previous /path/to/0c6fc8c/target/inference/tabrivet
cargo xtask group-costs --archive runs/group-costs.EXAMPLE
```

For the second command, build the old executable in a separate checkout
with `cargo build --locked --profile inference --no-default-features --bin tabrivet`.
The driver builds the current CLI and writes a new directory with the
four fits, filtered CSVs, stress input, reports and trials. Allow about
100 MiB of temporary disk space. The first command checks the published
manifest, recipes, source inputs and balanced schedule offline. The third
also verifies the five local reports against their recorded hashes.

## Binary report speed

[Plan before implementation](report-speed-protocol.md) ·
[Illustrated results](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/groups.html#when-does-a-report-need-disk) ·
[Complete comparison](../design/report-speed.md) ·
[Raw trials](results/native-report-speed.json)

The first grouped build (`5c3d7ec`) slowed down overall evaluation
on Bank × 128. We measured two changes to that workflow:

- **Binary scoring:** keep the positive-class weight and the denominator
  in scalars. For logits, dividing the positive weight directly preserves
  small probabilities even if the class-0 probability rounds to one.
  For probabilities, read both columns as supplied.
- **Block reads:** if the final merge has only one file, read its
  descending scores in blocks of up to 64 KiB. Merge the in-memory tail
  with this stream. The same tie counter spans reads, groups and files.
  Multiple sorted files still use a heap.

**Primary check: `5c3d7ec` → both changes.** Per-column medians of six
fresh processes, one caller, Apple M5 Pro, macOS 26.4.1, Rust 1.100.1.
Wall time includes startup, model loading, CSV parsing, scoring, sorting,
JSON and exit. Peak RAM is process-wide maximum resident memory at exit.
Subtract each control from its candidate before taking the median Δ.

| Validation input | Report | Wall ms ↓ | Paired Δ ms | Faster | Peak MiB ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| 1,054,464 rows · one spill | Overall | 548.162 → 537.822 | −9.733 | 6/6 | 14.50 → 14.45 |
| Same | With weekdays | 580.946 → 564.563 | −17.132 | 5/6 | 14.58 → 14.48 |
| 1,046,226 rows · no spill | Overall | 542.041 → 528.941 | −7.777 | 5/6 | 14.46 → 14.44 |
| Same | With weekdays | 566.883 → 557.083 | −9.799 | 4/6 | 14.53 → 14.45 |

Both files repeat the same 8,238 contacts in order, with one header.
This stresses equal scores. It measures resource use, not model quality.
On the smaller original inputs, results were mixed. The largest paired
slowdown was **+0.269 ms** for MSNBC overall; its grouped call saved
**0.675 ms**. The two repeated files differ in size, so their difference
does not isolate disk cost.

**Exploration:** against `042e22a`, which still used the original report
paths, measure [scoring](results/native-report-scalar.json),
[block reads](results/native-report-spill.json) and
[both](results/native-report-both.json) separately. Each comparison
uses the same [two sizes](../design/report-stages.md) and four original
inputs. Block reads alone were inconsistent: with a spill, overall saved
2.632 ms but grouped took 5.450 ms longer per pair at the median. The
combination won 22 of the 24 pairs on the two repeated files. These
whole-process results do not attribute the earlier slowdown to one cause.

**Follow-up after selection:** [rerun the original three-way schedule](results/native-report-history.json)
with `0c6fc8c` and the retained binary. On Bank × 128, the revised
overall report beat the pre-group CLI in all six pairs, **550.910 →
536.278 ms**, paired **−12.088 ms** and **+0.078 MiB**. The five
weekday reports added a paired **29.570 ms** to the revised overall
request. [All five controls](../design/report-history.md).

The four two-build studies used the same verified `group-costs` directory
and the [same commands and seeds](#cost-of-a-group-breakdown).
Each measured six inputs × two report types × two CLIs × seven processes.
The first pair warmed up each case. The next six alternated order.
During collection the driver checked all **672** score payloads,
including every group's review budgets, confidence bins, ROC AUC and
average precision where applicable. It saved one shared report per file
per comparison. An independent Rust check matched all 24 saved reports
by input, verified the schedules and recomputed the paired changes.
The follow-up refitted the recipes. The verified model content and full
report hashes matched the original study across its five inputs.

```sh
cargo xtask report-speed --archive
cargo xtask report-speed --fixtures runs/group-costs.EXAMPLE --previous /path/to/5c3d7ec/tabrivet
cargo xtask report-speed --archive runs/report-speed.EXAMPLE
```

For fresh measurements, use a local `group-costs` directory as above.
The [driver](../xtask/src/compare/group_costs/speed.rs) builds the
candidate unless given `--candidate PATH`. To isolate either change,
build `042e22a` with just the revised `src/metrics/report.rs` or
`src/metrics/curves.rs`. All CLIs use the same inference profile.
Allow an extra 90 MiB temporarily for Bank × 127. Local replay checks
the saved reports, inputs and schedules. Published replay also checks
the five pinned archives against the original builds, models and scores.

## CSV reader speed

[Plan before implementation](csv-speed-protocol.md) ·
[Compare six rounds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/analysis.html#compare-the-same-csv-twice) ·
[Scans](../design/csv-scans.md) · [All 15 comparisons](../design/csv-costs.md) ·
[Raw timings, fingerprints and scan reports](results/native-csv-speed.json)

**Keep the borrowed reader.** On the primary Bank × 127 overall report,
wall time ↓ fell from **530.216 to 492.688 ms** (7.08% at the medians).
Throughput ↑ went from **1,973,208 to 2,123,506 rows/s**. Reuse finished
sooner in **6/6** rounds, with a median paired change of **−36.349 ms**.
Peak RSS ↓ went from 15,171,584 to 15,122,432 bytes (14.469 → 14.422 MiB,
paired −40,960 bytes). Treat the small RAM differences as variation.

`48b8d49` rechecked UTF-8 on each field lookup. The [reader in `da03104`](../src/data/csv.rs)
borrows the validated record and checks the field boundaries. Tabular
values still get trimmed. Documents, group IDs and fold exports use
the raw decoded fields. No new per-row allocation. Only the reader and
its callers changed in the timed inference build. The archive identifies
the two executables by SHA-256.

- `describe` read training and validation without charts or correlations.
  Scan time ↓ fell **8.746 → 7.115 ms** on Motion, **9.762 → 7.736 ms**
  on Bank and **41.489 → 35.411 ms** on MSNBC. Each was faster in all
  six pairs. Motion has 36 numeric features. Bank has 3 numeric and 8
  categorical. MSNBC has 4 numeric and 5 categorical.
- The other 12 jobs repeated the [fixed evaluation calls](#cost-of-a-group-breakdown)
  with the original seed-42 models, adding Bank × 127. On Bank × 128,
  with one spill, the paired changes were **−35.120 ms** overall and
  **−41.283 ms** grouped. Keep the two sizes separate. Repetition tests
  speed, and the six invented reviews mostly measure startup.
- Across all 15 jobs, 84/90 measured pairs finished sooner. No job met
  either investigation threshold. The largest median paired peak increase
  was **32,768 bytes** (0.03125 MiB) on the Bank and MSNBC scans.

Apple M5 Pro, macOS 26.4.1, Rust 1.100.1. One CPU caller, one process
at a time, no cache flush. For each job warm each build once, then
alternate which runs first for six pairs. Wall time and peak RSS cover
the entire process through exit. Scan time starts after parsing the recipe
and stops before JSON output. Rows/s uses median wall time. Paired Δ is
the median of the six within-round changes, Reuse minus Before.

The [driver](../xtask/src/compare/group_costs/speed/csv.rs) compared all
**210** results, warm-ups included, excluding only elapsed time and memory
fields. Every scan matched in full. All pooled and grouped scores agreed
with the [earlier report fingerprints](results/native-report-speed.json).
A separate Rust check matched 15 schedules, all three scans in both builds
and six saved reports covering 44 populations. The 180 measured processes
read **54,541,020** data rows in total, counting repeated reads.

```sh
cargo xtask csv-speed --archive
cargo xtask csv-speed --fixtures runs/group-costs.EXAMPLE --previous /path/to/48b8d49/tabrivet
cargo xtask csv-speed --archive runs/csv-speed.EXAMPLE
```

The first command verifies the published archive offline. For new timings,
prepare a [group-costs directory](#cost-of-a-group-breakdown) and build
the control in a separate checkout with `cargo build --locked --profile
inference --no-default-features --bin tabrivet`. The second command builds
the current reader or accepts `--candidate PATH`. Allow about 90 MiB of
extra temporary space. The last command checks a local run, including
the saved reports.

## Hashing shopper and product keys

[Compare each seed, response time and memory](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/hash-buckets.html#compare-the-same-pairs)
· [Rust notebook](../notebooks/buckets.ipynb)

[Frozen plan](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/4f363ad/benchmarks/hash-buckets-protocol.md)
· [Run one model](../examples/README.md#predict-a-repeat-purchase)
· [24 fits, hashes, scores and process costs](results/native-hash-buckets.json)
· [Predictions](results/hash-buckets.csv.gz)
· [Encoded requests](results/hash-buckets-calls.jsonl.gz)

```sh
cargo xtask hash-buckets --archive
cargo xtask hash-buckets
cargo xtask hash-buckets --xgboost PATH --include-test
cargo xtask hash-buckets --archive runs/hash-buckets.EXAMPLE
```

1. Check the published results offline. Rust rebuilds every split from the
   event log and recomputes metrics, selection and serving statistics.
2. Train 15 TabRivet models on the bundled data. Stop at validation.
3. Pass the official XGBoost 3.4.1 CPU **shared library** as `PATH` to add
   nine tree models. `--include-test` creates the last window after saving
   `selected.json`. For the legacy controls, also pass `--previous` and
   the path to a release CLI built from `991529f`. This checks exact
   profiles, input identities, buffer sizes and dictionary rejection.
4. Replace `EXAMPLE` with the printed suffix to check local model files,
   recipes, matrix bytes, labels, prediction CSVs and the selection lock.

**Question.** Did a shopper buy an earlier product again within 61 days?
At days 121, 182, 243 and 304 of [Online Retail](../examples/README.md#predict-a-repeat-purchase)
we used **every previous pair** in the frozen 128-product catalog, including
shoppers who never returned. This is binary classification. Each pair gets
one vote at each cutoff. Train: 8,049 positives in 44,884 rows. Validation:
5,739/30,946. Test: 6,779/37,060. The same pairs can appear in later months.
These historical months have been used for other comparisons.

**Inputs.** Base standardizes purchase-day count and days since last
purchase from training only, then adds their missing flags. Add the raw
`shopper:item` key with 256 or 1,024 hash buckets. All buckets were
occupied; including missing and rare slots gives widths of **4, 262 and
1,030**. An exact dictionary rejected 25,844 keys at both `min_frequency`
1 and 3. Pooling occurs after the vocabulary limit. With 256 buckets
there were 25,588 additional distinct keys sharing buckets, up to 127
keys per bucket; at 1,024 there were 24,820, up to 44 per bucket.

**Selection.** Each learner chose the lowest mean validation log loss
across seeds 42, 7 and 123. [Settings and timing boundaries](hash-buckets-protocol.md#models).
All test scores below are means of metrics computed on separate prediction
files. AP includes whole ties; ROC AUC gives half credit for ties.

| Learner | Input | Validation loss ↓ | Test loss ↓ | Test AP ↑ | Test ROC AUC ↑ | Test Brier ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TabRivet | Base | 0.430029 | 0.451841 | 0.419983 | 0.706095 | 0.133031 |
| TabRivet | **Hash 256** | **0.424038** | 0.429211 | 0.421462 | 0.711196 | 0.132198 |
| TabRivet | Hash 1,024 | 0.425419 | 0.430613 | 0.420407 | 0.708998 | 0.132419 |
| XGBoost | Base | 0.425231 | 0.427026 | 0.404138 | 0.705039 | 0.132047 |
| XGBoost | Hash 256 | 0.424205 | 0.426598 | 0.406289 | 0.707393 | 0.131889 |
| XGBoost | **Hash 1,024** | **0.424084** | 0.426816 | 0.404412 | 0.706429 | 0.131993 |

Both selected designs lowered test log loss at all three seeds and
improved mean AP. XGBoost gave identical predictions across seeds for
each width, so those are repetitions of one result. Hash 256 scored
better on test for XGBoost, but stayed unselected. This comparison
changes the width and initialization along with the key. It cannot
isolate how much useful information the key contains.

**Controls.** The [external preprocessor](native/retail_key.rs) writes a
zero-padded bucket name for an ordinary categorical model. Its transformed
f32 inputs and both prediction CSVs matched native hashing at both widths.
The selected epochs and full validation histories matched on all six pairs.
The audit checks the seed-42 dense and CSR matrices against a separate
reconstruction and verifies each seed’s fitted profile. XGBoost reads the
same dense f32 matrices, including explicit zeros.

**Costs.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, one CPU thread.
TabRivet Base → Hash 256 median fit wall time was 213.40 → 274.56 ms,
peak 10.48 → 12.89 MiB. XGBoost Base → Hash 1,024 took 147.54 →
6,688.39 ms, peak 16.27 → 1,219.83 MiB. Compare changes **within**
each learner: TabRivet includes CSV preprocessing and recovery checkpoints;
the tree worker starts with exported matrices. Exit peak is resident
memory for the whole process. No compilation or common row generation.

The serving archive contains 24 JSON lines in one gzip member. Each
includes warm timings in integer nanoseconds and one output check on
each of the first 4,096 validation rows. All matched the saved CSVs.
The prediction archive concatenates exact CSV bytes, once per distinct
SHA-256, walking fits in collection order and validation before test.
Use `csv_bytes` to delimit each file. The manifest pins both archives
and the validation lock. [Source data](https://doi.org/10.24432/C5BW33):
D. Chen (2015), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Balancing news sections

[Interactive comparison](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/sections.html) · [Plan recorded before fitting](sections-protocol.md)
· [Validation histories, hashes, scores and costs](results/native-sections.json) · [Prediction trace](results/sections.bin.gz)

```sh
cargo xtask sections --archive --by-section
cargo xtask sections
cargo xtask sections --xgboost PATH --include-test
cargo xtask sections --archive runs/sections.EXAMPLE
```

1. Replay the published results offline. Omit `--by-section` for the
   per-fit totals only.
2. Train seven native models on the bundled [MSNBC examples](../examples/README.md#predict-the-next-news-section).
   This scores validation only. Read the generated YAML and `train.csv`
   in the printed run directory.
3. Replace `PATH` with the [XGBoost 3.4.1 library](#live-xgboost) to
   reproduce all 14 fits. This command explicitly enables the test split.
4. Replace `runs/sections.EXAMPLE` with either run directory to verify
   the full local files. Keep the files together.

**Question.** A visitor has opened five pages. If the fifth section is
rare, does giving the visitor more training weight improve the forecast
of the sixth section? We compare the same 37,276 test visitors with each
section weighted equally (primary) and each visitor weighted equally.
The [protocol at db611d7](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/db611d7/benchmarks/sections-protocol.md)
predates these fits. The split had already been used for earlier models.

**Matched inputs.** The [Rust driver](../xtask/src/compare/paired/sections/collect.rs)
checks the original file hashes and reconstructs all four counts from
each five-click history. Fit the means, population SDs and five
vocabularies on 172,530 training visitors. The 103 float32 channels
comprise four standardized counts, four missing flags and five one-hot
blocks of 19 slots. Compare the CLI transform to a second implementation
using the same order, including the two reserved slots per block. Use
the same matrices for every tree fit.

Visitor uses no weights. Section uses `172530 / (17 × n)` where `n` is
the training frequency of `lag1`. Write the f64 decimal to `section_weight`
and use the same f32 rounding for TabRivet and the XGBoost DMatrix.
Kish effective rows fell to 47,275.49. These weights never enter the
input features, validation or test. The native loss divides by the weight
sum in each optimizer batch. Tree weights act on gradients and Hessians.

**Selection.** Pair seeds 42, 7 and 123. TabRivet uses width 32, one
residual block, AdamW at 0.003, weight decay 0.01, batches of 512 and
16 batches per shuffle block. XGBoost uses CPU `hist`, `gbtree`,
`multi:softprob`, eta 0.05, `boost_from_average=1` and the remaining
tree defaults. Keep the first minimum visitor log loss on 37,053 validation
visitors, with limits of 16 epochs (patience 3) and 2,000 rounds
(patience 50). Save all selections and histories before reading test.
The extra unit-weight control at seed 42 matched each learner’s Visitor
history, selected step, model identity and both prediction CSVs. For
SafeTensors, identity means `content_sha256`; for trees, the UBJ hash.
Exclude those controls from all means and medians.

**Results.** Lower log loss is better. Average the losses within each
current section and then across all 17, in nats. The primary paired
difference, Section minus Visitor, was **+0.008564** for TabRivet and
**+0.021902** for XGBoost. The corresponding visitor differences were
**+0.014772** and **+0.004243**. Top-three accuracy fell **0.230** and
**0.118** percentage points respectively. All differences use unrounded
scores. XGBoost produced identical models across seeds within each rule.
This compares training procedures on the same day, with no new population
per seed. Read the [per-seed differences](../design/sections-pairs.md),
[validation](../design/sections-validation.md), [test](../design/sections-scores.md)
and [per-section results](../design/sections-groups.md).

**Costs.** [Time and RAM](../design/sections-costs.md) are medians over
seeds on an Apple M5 Pro, macOS 26.4.1, Rust 1.100.1. Other processes
were active. Each single-threaded worker runs in its own process.
Wall time includes launch through exit. Peak resident memory comes from
the child at exit, recorded in bytes (1 MiB = 1,048,576 bytes). The
native fit reads CSVs, fits transforms, trains and saves checkpoints.
The tree worker starts from prepared float32 files and saves the selected
prefix. Export includes model load, input, scoring and writing all
probabilities. Shared preparation, builds and replay are outside the
timers. These are whole jobs with different I/O, not warm-call latencies.

**Replay.** The [checker](../xtask/src/compare/paired/sections.rs) pins
the published manifest and checks the gzip digest, split and weight
hashes, channel layout, stopping rules, unit controls and every score.
For each fit in manifest order, read validation then test in CSV row
order. Each 11-byte record is the true class probability divided by the
sum of all 17 probabilities (little-endian f64), then the top three
zero-based IDs (one byte each, smaller ID first on ties). Floor the
probability at `f64::EPSILON` only when taking the negative natural log.
The compact records cannot recover the rest of the probability vector.
Local replay additionally checks the pre-export record, recipes, files,
models and full probability CSVs before comparing each projection.

Before publication we independently rebuilt the matrices, labels and
weights and checked all 28 exports. Reloading the seven native models
in the inference-only build on the same channels in CSR form (three
threads) and the seven selected tree prefixes in different batch sizes
reproduced all **17,690,302** probabilities bit for bit. A separate
validation-only run reproduced the seven native trajectories and models.

## News Aggregator

[Interactive desk](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/news.html#follow-one-desk) · [Frozen protocol](news-protocol.md) · [Validation run](results/native-topics-validation.json) · [Full run](results/native-topics.json) · [Prediction trace](results/native-topics.f32.gz)

**Task.** Given a headline, predict business, entertainment, health or
technology. This optional corpus is separate from the 16 invented titles
in [lesson 29](../docs/headlines.md) and from the single-fit atlas.

```sh
cargo xtask topics --archive
cargo xtask topics
cargo xtask topics --xgboost .deps/xgboost-3.4.1/libxgboost.dylib --include-test
```

The first command verifies the published forecasts offline. The second
downloads a pinned 29,224,203-byte ZIP and fits the Rust classifiers
through June. The third adds the official 3.4.1 library (use its path on
your machine) and scores the later months **after** all validation fits,
reloads and exports. Each collection writes a new `runs/topics.*/`.
Use `--archive runs/topics.YOUR_ID` to verify your own run. To reuse a
local ZIP set `NEWS_ARCHIVE` to its path. For preparation alone use
`cargo xtask news data/headlines` and inspect `data/headlines/news/`.

### Rows and columns

| Period (UTC, 2014) | Raw rows | Earlier matches | Other copies | Kept rows | Stories | Active cells |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train · March–May | 266,965 | 0 | 13,524 | 253,441 | 4,697 | 2,339,967 |
| Validation · June | 71,013 | 714 | 3,042 | 67,257 | 1,125 | 605,893 |
| Test · July–August | 84,959 | 1,194 | 3,257 | 80,508 | 1,383 | 723,195 |

**422,937 headlines, 7,231 stories before filtering.** Reject earlier
story IDs and Jaccard word-set overlap ≥ 0.80 against **all** earlier
raw titles. Keep the earliest surviving copy per normalized word sequence
within each window. No source story ID spanned windows. The earlier
matches include 536 exact sequences and 178 other near copies in June,
805 and 389 in July–August. One test title matched only excluded history.

Lowercase each title, split on non-alphanumeric characters and count a
term once per title. Keep document frequency ≥ 3 on training only. The
23,104 binary columns occupy **20,747,272 bytes** for the training CSR,
versus **23,422,003,456** hypothetical dense bytes. Training, validation
and test have 15, 2 and 7 empty rows respectively, all included. No other
input features. The tree worker treats absent words as missing.

### Three seeds and a training prior

All designs used seeds 42, 7, 123. The Rust learners ran eight shuffled
passes with online AdaGrad (accumulator 0.01). Rates: logistic 0.10,
ReLU(32) 0.03 with fan-in 9. XGBoost used CPU `hist`, depth 6, eta 0.2,
at most 300 rounds, patience 25. Validation kept the earliest minimum
loss per seed: pass 1, pass 2 and round 300 respectively. The training
prior predicts the same topic frequencies for every title.

| Model | June loss ↓ | Test loss ↓ | Test accuracy ↑ | Median fit s ↓ | Median fit peak MiB ↓ | Median export ms ↓ | Median export peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior | 1.29914 | 1.32578 | 36.65% | — | — | — | — |
| Logistic | 0.42186 | 0.44411 | 83.78% | 0.91 | 36.41 | 38.36 | 14.38 |
| ReLU 32 | 0.52787 | 0.55583 | 80.61% | 3.10 | 45.34 | 61.70 | 17.95 |
| XGBoost | 0.58229 | 0.61387 | 79.94% | 69.51 | 224.48 | 1,752.69 | 35.08 |

**Quality** averages seed scores. Minimum June headline log loss picked
logistic regression. All designs went to test without training on June.
Log loss in nats uses exported f32 probabilities widened to f64 with a
`1e-15` floor. XGBoost produced identical forecasts across its seeds.
ReLU minus logistic test loss was **+0.11172** (95% paired story
interval **[+0.09803, +0.12596]**). Giving each story equal weight
instead gives **+0.12654**. ReLU improved 402 stories and worsened 981.
See [per-seed metrics, all intervals and RAM](../docs/news.md#check-july-and-august).

**Cost** is the median across three fresh processes, not a controlled
latency study. Single CPU thread, Apple M5 Pro, macOS 26.4.1, Rust 1.100.1,
other work running. Preparing the windows and encoding the vocabulary run
separately. Fit wall time includes reading matrices, training, selection
and saving. Export includes model reload, reading 80,508 test rows,
scoring and CSV writes. Rust streams outputs; the tree library returns
an array. Process RAM is peak resident bytes at exit, in MiB here.
Training and export have different peaks. Unknown counters remain null.

### What offline replay checks

The validation manifest records a first run before test. Compare its
input, artifact, history and validation forecast identities to the full
run. For SafeTensors the stable identity is `content_sha256`; for trees
it is the UBJ digest. The full trace also carries the identical June
probabilities so they need only be stored once.

`native-topics.f32.gz` is gzip in train, validation, test order. For each
split read one byte per label, then one little-endian u16 per first-seen
story number. Each scored split then has four little-endian f32s per row
per distinct CSV digest in manifest fit order. Repeated digests reuse the
first block in that split. Rebuild every CSV including its header, check
hashes, then recompute all scores, confusion matrices, story wins and
20,000 paired whole-story bootstrap draws. Match the two loss estimates
and their linearly interpolated percentile endpoints. Ties are within
`1e-12` nats per story.

Before publication, independent Rust checks reproduced every retained
CSV byte from the ZIP, all three encoded matrix digests, 96 training and
validation loss values and all 2,495,736 selected Rust weights. They
matched all **5,319,540** validation and test probabilities, plus 24
interval endpoints. A separate tree traversal matched the margins;
the maximum probability difference from its f64 softmax was below
`9e-8`. Reloaded XGBoost matched the CSV bit for bit.

Source: Fabio Gasparetti, [UCI News Aggregator](https://doi.org/10.24432/C5F61C),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes:
projection, chronological split, deduplication, numeric topic labels,
word encoding and anonymous story ordinals. Original titles, story IDs
and trained artifacts stay local.

## Sentiment transfer

[Interactive loss breakdown](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/sentiment.html#where-the-loss-comes-from) · [Frozen protocol](sentiment-protocol.md) · [Validation run](results/native-sentiment-validation.json) · [Full run](results/native-sentiment.json) · [Prediction trace](results/native-sentiment-forecasts.json.gz)

**Can a classifier trained on products and movies recognize the tone of
restaurant reviews?** Validation picked XGBoost with words and character
triples. Its log loss was **0.48715** on new Amazon and IMDb sentences
and **0.49100** on Yelp. For logistic regression, triples helped accuracy
on Yelp but made the probabilities worse.

```sh
cargo xtask sentiment --archive
cargo xtask sentiment
cargo xtask sentiment --include-test --xgboost .deps/xgboost-3.4.1/libxgboost.dylib
cargo xtask sentences
```

The first command checks the published forecasts offline. The second
fits the Rust classifiers through validation. The third adds official
XGBoost 3.4.1 and scores both tests after selection. Substitute the path
to your library. Replay a local run with `--archive runs/sentiment.YOUR_ID`.
The last command prepares train and validation under `data/text/sentences/`;
add `--include-test` for both tests. Set `SENTENCES_ARCHIVE` to reuse the
original ZIP, SHA-256 `afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343`.

### Rows and columns

Each site contributed 500 positive and 500 negative sentences. The
authors avoided neutral examples, so these counts cannot estimate how
often customers leave positive reviews. Read each physical line at its
last tab, Amazon before IMDb. Only sentence text supplies features.

**Split before learning words.** Lowercase, take Unicode alphanumeric
runs, sort and deduplicate, then join with single ASCII spaces. For each
source bag, read the first eight SHA-256 bytes as an unsigned big-endian
integer modulo five: 0 validation, 1 familiar test, 2–4 train. Exclude Yelp
bags matching **any** source bag, including familiar test. This removed
one negative sentence. Keep within-split copies and give each row one vote.

| Split | Amazon / IMDb | Kept | Negative / positive | Bags | Known word tokens | No known word |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 615 / 612 | 1,227 | 613 / 614 | 1,213 | 13,519 / 15,484 (87.31%) | 2 |
| Validation | 209 / 203 | 412 | 205 / 207 | 408 | 4,240 / 5,177 (81.90%) | 0 |
| Familiar test | 176 / 185 | 361 | 182 / 179 | 357 | 3,746 / 4,600 (81.43%) | 1 |
| Yelp test | — | 999 | 499 / 500 | 994 | 8,302 / 11,112 (74.71%) | 5 |

Keep binary features present in at least two training rows. For triples,
pad each word with `^` and `$`, slide a three-Unicode-scalar window and
prefix each result with `~`. Apply the threshold independently, even
for triples from rare words. Keep empty rows; triples filled all eight.

| Training inputs | Columns | Active cells | Logical CSR KiB | Dense f32 KiB |
| --- | ---: | ---: | ---: | ---: |
| Words | 1,168 | 12,369 | 106.23 | 5,598.19 |
| Words + triples | 3,477 | 71,389 | 567.32 | 16,665.15 |

### Three seeds and a training prior

Seeds 42, 7, 123. Multinomial logistic and ReLU(32) ran 12 shuffled
passes of online AdaGrad (accumulator 0.01, rates 0.10 and 0.03).
ReLU fan-in was 9 for words and 48 with triples. XGBoost used CPU
`hist`, `gbtree`, binary logistic, depth 6, eta 0.2, no subsampling,
200 rounds maximum and patience 25. Absent entries are missing for
trees and zero for Rust. Keep the earliest validation loss minimum.

**Before fitting**, commit [`de08b23`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/commit/de08b23)
fixed the protocol. **Before test**, [`b709792`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/commit/b709792)
recorded validation. Lowest mean reloaded validation log loss selected
words + triples with XGBoost (single model: seed 42, round 99 of 124).
Only then did we decode familiar test labels and open the Yelp member.
Each frozen design scored both tests without refitting.

| Model | Inputs | Validation loss ↓ | Familiar loss ↓ | Familiar accuracy ↑ | Familiar macro F1 ↑ | Yelp loss ↓ | Yelp accuracy ↑ | Yelp macro F1 ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training prior | — | 0.69314 | 0.69315 | 49.58% | 0.33148 | 0.69315 | 50.05% | 0.33356 |
| Logistic | Words | 0.48250 | 0.47823 | 76.08% | 0.76040 | 0.51425 | 74.34% | 0.74291 |
| Logistic | Words + triples | 0.57611 | 0.59992 | 76.18% | 0.76147 | 0.62148 | 75.91% | 0.75898 |
| ReLU 32 | Words | 0.58600 | 0.60867 | 69.25% | 0.69200 | 0.62982 | 67.83% | 0.67748 |
| ReLU 32 | Words + triples | 0.56024 | 0.57168 | 71.38% | 0.71287 | 0.57817 | 71.40% | 0.71304 |
| XGBoost | Words | 0.49579 | 0.50809 | 75.62% | 0.75623 | 0.50714 | 72.87% | 0.72731 |
| **XGBoost** | **Words + triples** | 0.48099 | 0.48715 | 76.73% | 0.76730 | 0.49100 | 74.97% | 0.74975 |

Average seed scores, not probabilities. Sentence log loss in nats uses
exported f32 probabilities widened to f64 with a `1e-15` true-class
floor. Ties predict negative. The prior always predicts training shares.

![Log loss ↓. Words-only logistic leads on familiar sites; XGBoost with triples leads on Yelp. Values in the table above.](../docs/assets/benchmark-sentiment-loss.svg)

**Triples minus words** (loss ↓). On Yelp, logistic accuracy rose even
as loss worsened. Triples helped ReLU; the tree interval includes zero.
Paired 95% percentile intervals use 20,000 whole-bag bootstrap draws
with seeds together. They describe these sentences, not variation across sites.

| Model | Familiar Δ [95% CI] | Yelp Δ [95% CI] |
| --- | ---: | ---: |
| Logistic | +0.1217 [+0.0475, +0.2037] | +0.1072 [+0.0627, +0.1556] |
| ReLU 32 | −0.0370 [−0.0825, +0.0101] | −0.0517 [−0.0798, −0.0238] |
| XGBoost | −0.0209 [−0.0675, +0.0286] | −0.0161 [−0.0431, +0.0117] |

### Process costs and offline replay

Medians across three fresh processes per stage, one CPU thread, Apple
M5 Pro, macOS. Fit wall time covers matrix reads, training, selection
and saving. Yelp export covers reload, reading 999 encoded rows, scoring
and CSV writes. Preparation and encoding run separately. MiB is peak RSS.

| Model | Inputs | Fit ms ↓ | Fit MiB ↓ | Yelp ms ↓ | Yelp MiB ↓ | Model bytes ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Logistic | Words | 14.01 | 3.06 | 2.10 | 2.92 | 22,312 |
| Logistic | Words + triples | 12.53 | 3.84 | 2.76 | 3.52 | 61,568 |
| ReLU 32 | Words | 22.15 | 3.44 | 2.24 | 3.20 | 162,856 |
| ReLU 32 | Words + triples | 41.20 | 6.17 | 3.02 | 4.33 | 479,192 |
| XGBoost | Words | 47.61 | 10.78 | 5.44 | 6.84 | 143,729 |
| XGBoost | Words + triples | 150.23 | 18.64 | 5.93 | 7.59 | 149,748 |

![Median fit time ↓. Adding triples raises XGBoost from 47.61 to 150.23 ms and ReLU from 22.15 to 41.20 ms.](../docs/assets/benchmark-sentiment-fit.svg)

Offline replay rebuilds 54 CSVs from the anonymous trace and checks
their SHA-256 digests, selection, scores and paired intervals. Independent
Rust checks matched all 63,792 probabilities bit for bit. Both runs
agreed on all 18 validation CSV hashes, 12 native `content_sha256` IDs
and six tree UBJ digests. Eight native file hashes differed despite
identical content IDs.

The gzip JSON trace holds four splits in table order, each with `labels`
and local bag numbers (`groups`). Training has no `forecasts`. For each
other split, read 18 blocks in encoding, model, then seed order. Each row
is `[p_negative, p_positive]`. The [replay code](../xtask/src/compare/sentiment/trace.rs)
also derives the confidence breakdown from these rows.

Source: Dimitrios Kotzias (2015), [UCI Sentiment Labelled Sentences](https://doi.org/10.24432/C57604),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Related paper:
Kotzias, Denil, de Freitas and Smyth, *From Group to Individual Labels
Using Deep Features* (KDD 2015). Changes: map 0/1 to negative/positive,
split by bag, exclude source overlap from Yelp, encode text and assign
anonymous bag numbers. Sentences and fitted models stay local.

## Frozen text lookup

[Timing and memory charts](../docs/latency.md#how-much-does-word-lookup-cost) · [Index only](results/native-text-speed-index.json) · [Index and loader](results/native-text-speed.json) · [Rust worker](native/encode.rs)

`cargo xtask text-speed --archive` checks the two lookup experiments and
the later [batch regression check](#one-message-at-a-time) offline.
Each compares the same seed-42 logistic models on the same
**raw** CSVs. The [News](#news-aggregator) and [sentiment](#sentiment-transfer)
studies above time exports from already encoded rows on different splits.

| Validation input | Rows | Columns | Active entries | Empty rows | Extra index bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Invented reviews](../examples/reviews/new.csv) · words | 6 | 84 | 6 | 2 | 672 |
| Invented reviews · words + triples | 6 | 433 | 81 | 0 | 3,464 |
| Amazon and IMDb · words | 412 | 1,168 | 3,870 | 0 | 9,344 |
| Amazon and IMDb · words + triples | 412 | 3,477 | 23,398 | 0 | 27,816 |
| June headlines · words | 67,257 | 23,104 | 605,893 | 2 | 184,832 |

The six examples are unlabeled inputs for [lesson 30](../docs/reviews.md).
All models use binary features. Each retained term gets two `u32` slots.
The index checks full strings and preserves the sorted column IDs.
It falls back to binary search if a term needs more than 64 probes.
The **index-only** build (`0466a63`) sped up encoding but raised median load
time on all five inputs. The **combined** build (`b19f8c1`) also skips a
redundant set for strictly increasing names and avoids lowercase copies
for ASCII. The table below compares the combined build against the original
binary search (`f29a8cc`). Both experiments used the same baseline binaries;
the two candidates were measured separately.

| Input | Load µs ↓ | Encode ms ↓ | Export ms ↓ | CLI peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: |
| 6 · words | 43.8 → 39.3 | 0.0031 → 0.0026 | 6.13 → 6.81 | 3.84 → 3.83 |
| 6 · words + triples | 75.2 → 59.6 | 0.0113 → 0.0066 | 8.02 → 7.43 | 3.91 → 3.88 |
| 412 · words | 205.3 → 162.7 | 0.463 → 0.186 | 7.99 → 8.39 | 4.42 → 4.38 |
| 412 · words + triples | 416.8 → 298.8 | 2.039 → 0.589 | 8.98 → 7.44 | 4.73 → 4.66 |
| 67,257 · words | 3,059.3 → 2,257.3 | 69.96 → 19.56 | 112.45 → 60.94 | 6.64 → 6.53 |

**Lower is better.** The SDK worker times `Predictor::load` and one
`transform` on resident strings separately. Its wall time also covers
CSV reading and hashing the complete sparse matrix. A separate `text predict`
process loads, reads batches of 128, encodes, predicts and commits a new
CSV. Its wall time also includes startup, parsing flags, reporting and exit.
Peak RSS covers a whole process. For 412 reviews with triples the SDK peak
**rose** from 3.27 to 3.35 MiB even as the CLI peak fell.

Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, inference-only release builds,
one CPU thread. Per input and worker: a warm-up for each build, then six
pairs in alternating order. The medians exclude the warm-ups. News export
took less time in 6/6 pairs (median paired change −51.59 ms). For 412
words-only reviews it was 4/6 (−0.10 ms) despite the higher standalone
median. For six words-only examples it was 1/6 (+0.57 ms).

An independent Rust check covered all **280 processes** (40 warm-ups),
reconstructed the sparse rows from the source text and compared **140 CSVs**
against the earlier study probabilities or the unedited lesson forecasts.
All 1,906,604 output rows matched, including class order and winning labels.
Published replay checks the two pinned archives, schedule, measurements,
model and matrix identities and matching CSV digests. Local replay also
reads every saved CSV and checks the predictions against those references.

### Measure the two builds locally

In a separate checkout at `f29a8cc`, build the reference pair together:

```sh
cargo build --locked --release --no-default-features --bin tabrivet --example encode
```

In the current checkout run these commands. Substitute the actual release
and run directories. Reuse earlier runs if you have them. Collecting
the two studies needs their datasets; the timing comparison uses only
the validation inputs and saved models.

```sh
cargo notebooks reviews --output runs/lookup-reviews
cargo xtask sentiment
cargo xtask topics
cargo xtask text-speed --previous /path/to/reference/target/release \
  --reviews runs/lookup-reviews --sentiment runs/sentiment.YOUR_ID \
  --topics runs/topics.YOUR_ID
cargo xtask text-speed --archive runs/text-speed.YOUR_ID
```

## One message at a time

[Try a deadline](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/messages.html#try-a-deadline) · [Frozen protocol](text-calls-protocol.md) · [Timings and counts](results/native-text-calls.json.gz) · [Worker](native/text_calls.rs) · [Allocator probe](native/text_alloc.rs)

`cargo xtask text-calls --archive` replays six comparisons without
downloading data. Both methods keep the verified model open.
`Predictor::predict_one` returns a fresh vector. `Session::predict_one`
reuses the lowercase, triple, column, network and output buffers and
returns a borrowed slice. Each call consumes the output; the owned
result is freed inside the timer. No result is copied by the caller.

**Owned → session**, one caller on Apple M5 Pro, macOS 26.4.1,
Rust 1.100.1, `--release --no-default-features`. Lower is better.

| Validation input | Model | Warm ns/call ↓ | p99 ns ↓ | Peak MiB ↓ |
| --- | --- | ---: | ---: | ---: |
| 412 reviews · 1,168 words | Logistic | 461.3 → 197.6 | 1,042 → 646 | 3.031 → 2.766 |
| Same | ReLU 32 | 565.4 → 279.7 | 1,229.5 → 812.5 | 3.266 → 2.984 |
| 412 reviews · 3,477 words and triples | Logistic | 1,545.8 → 994.5 | 4,854.5 → 3,791.5 | 3.328 → 2.953 |
| Same | ReLU 32 | 1,754.1 → 1,251.9 | 5,333 → 4,583 | 3.766 → 3.406 |
| 67,257 titles · 23,104 words | Logistic | 520.6 → 295.7 | 1,042 → 583.5 | 10.445 → 10.234 |
| Same | ReLU 32 | 679.3 → 443.2 | 1,146 → 854 | 13.352 → 13.109 |

The [sentiment](#sentiment-transfer) and [news](#news-aggregator)
studies supply the original, ordered validation CSVs and binary feature
mappings. We used the seed-42 checkpoint for each design, including
the ones that lost model selection. No new fitting. Each worker measured
the first call, verified all outputs in one pass and then timed 256 review
passes (105,472 calls) or two news passes (134,514 calls). One fresh
process per mode warmed up each experiment. The next six pairs alternated
order. The table reports medians of six per-process statistics.

- **Warm:** one clock covers the complete loop, from raw strings in memory
  through scoring. This is the primary comparison. The session was faster
  in 36/36 pairs. The median paired saving ranged from 224.8 to 555.6 ns
  per call across inputs. Peak RSS is measured at exit in these processes.
- **Latency:** separate processes time each call, keeping exact integer
  nanosecond frequencies. Take the first time that reaches rank
  `ceil(0.99 × calls)` per process. No clock overhead subtraction.
  The manual's illustrative deadlines use these same histograms.
  [Rates and paired changes](../design/message-time.md) · [p50/p95/p99](../design/message-latency.md) · [Startup](../design/message-startup.md) · [Wall and RAM](../design/message-process.md).
- **Allocations:** a separate `stats_alloc` 0.1.10 binary counted one
  warmed pass per input, with positive allocation/growth/free controls
  and a quiet traversal. Across 136,162 calls per method, Rust reported
  1,022,031 allocations, 559,108 resizes and 1,022,031 frees for owned
  results, zero of each for sessions. [Retained buffers](../design/message-allocations.md)
  were 320–2,785 bytes per session. ASCII and non-ASCII subsets are
  separate diagnostics. Future inputs may grow buffers; strings with
  `Σ` use a temporary string for contextual casing.

Collection checks input SHA-256, verified model content, classes, shape
and probability export against the earlier studies, then compares each
worker’s verification pass with batched CSR. The archive stores one
common output fingerprint per workload. An independent Rust audit
parsed **541,352** original `f32` probabilities and matched all six
ordered little-endian bit digests. It also reconstructed the model
digests and checked the schedules, counters and **16,581,984** retained
calls (8,290,992 per timer). Offline replay checks the pinned archive
and protocol and recomputes the tables. It does not rerun prediction.

**Batch regression check.** [Five matched input pairs](../design/text-batch.md)
use the [frozen lookup method](#frozen-text-lookup) with indexed dictionaries
in both builds. The baseline `tabrivet` is from `5c3d7ec`; the `encode`
example is from `ac71008`, before the row changes, with the same release
settings. All 70 CSVs and all 70 CSR digests matched. On six examples,
encoding increased by a paired 1.10 µs for words and 1.08 µs with triples
(slower in all pairs). On news, export fell by a paired 2.22 ms (6/6
faster). [Raw batch results](results/native-text-batch.json).

To measure locally, reuse the source study runs or collect them with
`cargo xtask sentiment` and `cargo xtask topics`. Substitute their actual
output paths. Local archive replay reads the newly saved timings.

```sh
cargo xtask text-calls --sentiment runs/sentiment.YOUR_ID --topics runs/topics.YOUR_ID
cargo xtask text-calls --archive runs/text-calls.YOUR_ID
```

For the batch check, [build a separate reference pair](#measure-the-two-builds-locally)
at `ac71008` and run the same `text-speed` commands.

## Probabilities and vectors together

[Explore the six rounds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/text-pair.html#compare-one-message) ·
[Frozen protocol](text-pair-protocol.md) · [Measurements](results/native-text-pair.json.gz) ·
[Rust calls](native/messages.rs) · [Clock](native/text_calls.rs) · [Heap probe](native/text_alloc.rs) ·
[Replay](../xtask/src/compare/text_speed/calls/pair.rs)

**When the application needs both outputs**, one call saved 37.25–49.25%
of warm time across six classifiers. Both sides used one open model and
one reusable session. **Separate** consumed `predict_one(text)` before
calling `embed_one(text)`. **Together** called `predict_with_embedding(text)`
and consumed both slices in the same order. Each completed message counts
once. Neither path copied the results. Search and CSV export are outside
the clocks.

**Separate → Together**. Medians of six processes per side, one CPU
caller on Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, `--release
--no-default-features`. For time and RAM **↓ lower is better**. Paired
change is the median of six differences divided by the separate median.

| Validation input | Model | Warm ns/message ↓ | Paired change | p99 ns ↓ | Peak MiB ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| 412 reviews · words | Logistic | 383.4 → 224.3 | −42.32% | 1,209 → 687.5 | 2.750 → 2.781 |
| Same | ReLU 32 | 525.2 → 333.0 | −37.78% | 1,520.5 → 937 | 2.961 → 2.969 |
| 412 reviews · words + triples | Logistic | 2,062.1 → 1,038.6 | −49.25% | 7,687.5 → 3,771 | 2.953 → 2.969 |
| Same | ReLU 32 | 2,511.4 → 1,318.3 | −47.05% | 9,229 → 4,708.5 | 3.367 → 3.391 |
| 67,257 June titles · words | Logistic | 510.2 → 295.6 | −42.07% | 917 → 542 | 10.328 → 10.320 |
| Same · primary | ReLU 32 | 680.3 → 429.7 | −37.25% | 1,166 → 750 | 13.156 → 13.164 |

**Inputs.** We reused the [sentiment](#sentiment-transfer) split by
word bag (1,227 training rows, 412 validation) and the [news](#news-aggregator)
chronological split (253,441 training rows, 67,257 validation). Each
feature is binary. Learn terms on training only: document frequency ≥2
for reviews and ≥3 for headlines. Reviews use 1,168 words or 3,477
words and padded character triples; news uses 23,104 words. All
seed-42 checkpoints and documents are from the original studies, including
two headlines with no known words. No new fitting or test-set selection.

**Measurements.** A fresh process loads the document strings, verifies the
model, creates one session, records the first call and checks a full pass
before timing. Warm time includes tokenization through `black_box` of both
slices. Each worker measures 256 passes for reviews or two for news.
One initial process per side and clock is excluded. Six pairs then
alternate order, separate first in odd rounds. All 36 pairs improved
on warm time, p99 and wall time. Peak RAM fell in nine, tied in eight
and rose in 19. On the primary comparison, **messages/s ↑** went from
1,469,874 to 2,327,459. The paired peak increase was 24,576 bytes.

* [Warm time](../design/text-pair-time.md) and [throughput](../design/text-pair-rates.md)
  use an outer clock. [Wall time and peak RSS](../design/text-pair-process.md)
  cover the entire process through exit, including [startup](../design/text-pair-startup.md)
  and checks. JSON retains the exact peak byte readings.
* [Latency](../design/text-pair-latency.md) uses separate processes
  and nearest ranks `ceil(p × messages / 100)` on exact integer-ns
  frequencies. Kept all 54 zero ticks in measured rounds. We counted
  **8,290,992** messages per clock, excluding 24 warm-up processes across
  both clocks. We did not subtract timer overhead.
* [Heap counts](../design/text-pair-allocations.md) come from `stats_alloc`
  0.1.10 with positive and quiet controls. The six warmed passes counted
  136,162 messages per side, zero allocations, resizes or frees. Session
  buffers held 336–2,913 bytes, identical on both sides. The timing
  worker uses the normal allocator.

**Decision.** Recommend the combined call for speed with ≥5/6 warm
wins, a paired saving ≥10%, paired p99 increase ≤5%, paired peak increase
≤1 MiB and all measured peak readings. All six passed. A preliminary
[run excluded for possible build overlap](results/excluded-build-overlap/native-text-pair.json.gz)
had two build processes visible at exit. Its inputs, outputs, workers
and probes matched. We used the first run with clear build checks at
the start of every workload and at exit. The two runs are separate.

**Output checks.** A second Rust implementation read the fitted vocabulary
and parameters directly. It deduplicated and sorted hits, added feature
rows to the bias in `f64` and returned logits or post-ReLU activations.
The class head and softmax used unrounded inputs. All **541,352**
probability and **2,449,268** embedding values agreed bit for bit with
both session paths and separate CSR streams. For each model, hash each
output independently as row-major little-endian `f32`. The three CLI
exports (prediction, embedding, combined) used batches of 128, 127 and
251 documents. Every combined record, including the header, matched
the concatenated fields of the separate exports. Original probability
CSV bytes and class order also matched.

**Independent replay.** A standalone Rust reader reconstructed all
1,204 summary values from the records, including each round, both
clocks and all six decisions. It checked 16,541 histogram bins across
84 processes, including the discarded warm-ups. That checks the recorded
counts and calculations. The [worker](native/text_calls.rs) defines
where each timer starts and stops.

```sh
# Offline: verify fingerprints, schedules, histograms and paired decisions.
cargo xtask text-pair --archive
cargo xtask text-pair --archive --json

# To collect locally, use the output folders printed by these commands.
cargo xtask sentiment
cargo xtask topics
cargo xtask text-pair --sentiment runs/sentiment.YOUR_ID --topics runs/topics.YOUR_ID
cargo xtask text-pair --archive runs/text-pair.YOUR_ID --json
```

The compressed record binds each request, answer digests, allocator
probe and both schedules to the two measured binaries. Replay validates
the recorded evidence; only fresh collection runs the models. The
original texts and trained weights stay local. See [source credits and
split details for reviews](#sentiment-transfer) and [headlines](#news-aggregator).

## Same-story search

[Explore two lists](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/story-search.html#follow-one-query) ·
[Frozen protocol](story-search-protocol.md) · [Original sparse path](native/story_reference.rs) ·
[Lists and measurements](results/native-story-search.json.gz)

**Question.** Can a title retrieve another headline about the same
event? Use the [UCI News Aggregator preparation](#news-aggregator),
Fabio Gasparetti, [DOI 10.24432/C5F61C](https://doi.org/10.24432/C5F61C),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Use the two held-out periods from the earlier topic study. These are
static archives: titles can predate or postdate their query. Story IDs
define relevance. They are neither model features nor user preferences.

| 2014 | Clean titles | Stories | Catalog | Queries | With a match available | With no match available |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| June · validation | 67,257 | 1,125 | 53,806 | 13,451 | 13,450 | 1 |
| July–August · test | 80,508 | 1,383 | 64,407 | 16,101 | 16,100 | 1 |

Hold out every fifth row starting at five, preserving order. Each
catalog defines its own vocabulary, document frequencies and mean
length. Neither method uses March–May, the topics or the classifier.
Split Unicode alphanumeric runs and lowercase each word. No stop
list, stemming or frequency filter. TF-IDF uses smoothed IDF,
occurrence counts and cosine. BM25 uses one copy of each query
word, exact document lengths, `k1 = 1.2` and `b = 0.75`. Both store
`f32` weights formed in `f64` and add products in lexical order in
`f32`. Rank only positive scores; prefer earlier catalog rows on ties.

| NDCG@10 ↑ | TF-IDF | BM25 | Δ | BM25 better / tied / worse |
| --- | ---: | ---: | ---: | ---: |
| June | 0.588419 | **0.598272** | +0.009852 | 4,980 / 4,858 / 3,612 |
| July–August | 0.587069 | **0.595836** | +0.008767 | 5,765 / 5,879 / 4,456 |

**Selection:** higher unrounded June mean, TF-IDF on an exact tie.
We recorded the BM25 decision before reading the test titles. No
parameter or seed sweep. Averaging within story before giving each
story equal weight also favored BM25 on test, **0.530430 → 0.538875**
over 1,353 stories. Headlines within stories are dependent. These are
descriptive differences on two fixed archives.

* [Four cutoffs](../design/story-search-quality.md): hit rate, precision,
  recall, MRR, MAP and NDCG ↑. Means weight each eligible query equally.
  An empty answer scores zero. Precision uses actual returned length.
  Recall counts every catalog positive. MAP divides by the smaller of
  the cutoff and the full positive count, following the Rust SDK.
  `map_all` also reports the version divided by the full count.
* [Catalog sizes](../design/story-search-sizes.md) and
  [equal-story results](../design/story-search-decisions.md).
  The logical size includes postings, offsets, vocabulary headers and
  bytes, and one `f64` query weight per term for TF-IDF.
* [All costs](../design/story-search-costs.md): 28 fresh release
  processes, including four warm-ups excluded from the medians.
  One thread, `--no-default-features`, 64 MiB index limit. Alternate
  order for six pairs per archive, starting with TF-IDF. Operation
  covers CLI input, construction, search and CSV publication. Wall time
  and exit peak RSS include the entire child. Missing peaks are null.
  Paired Δ is median(BM25 − TF-IDF), calculated within round first.

### Cost of returning the first ten matches

16 December 2026, Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, CLI
source `f203409`. Read each pair **TF-IDF → BM25**. Medians cover
the complete export, including queries with no relevant title.

| Archive | Operation ms ↓ | Wall ms ↓ | Peak RSS MiB ↓ | BM25 faster by wall time |
| --- | ---: | ---: | ---: | ---: |
| June | 457.51 → 456.75 | 459.93 → 459.07 | 19.750 → 20.148 | 3/6 |
| July–August | 798.97 → 763.58 | 801.92 → 766.85 | 22.133 → 21.953 | 6/6 |

The test catalog generated **160,987** results per run. The median
paired wall change was **−35.16 ms**, with individual TF-IDF times
spanning **697–955 ms**. June was close on time, and BM25 used
**417,792 more bytes** at peak in the median pair. On test the median
paired change was **−188,416 bytes**. These are two observations of
batch jobs on one machine, not estimates of warm request latency.

We retained the [preliminary run](results/excluded-build-overlap/native-story-search.json.gz)
separately: build processes were present at the end of the test window.
We excluded the whole run, then used the first complete run with clear
build checks before validation, between windows and after test. The two
runs returned identical ordered IDs, score bits and CSVs. To inspect
the excluded run use `cargo xtask story-search --archive benchmarks/results/excluded-build-overlap`.

### Verify the results

```sh
cargo xtask story-search --archive
cargo xtask story-search --archive --json

# Collect again. NEWS_ARCHIVE can point to the original local ZIP.
cargo xtask news data/headlines --include-test
cargo xtask story-search --news data/headlines/news
cargo xtask story-search --archive runs/story-search.YOUR_ID --json
```

The [collector](../xtask/src/compare/story_search/collect.rs) verifies
the CSV and first-seen story ordinal hashes against the published
topic manifest. Only one-column title files go into the CLI. The
untimed original `Tfidf` → `mul_sparse_top_k` worker and every native
TF-IDF export must agree byte for byte. Each method must reproduce
its first CSV in every process, including the warm-up.

The compressed JSON binds both worker hashes, protocol, sources,
layouts, ordered lists, exports and clocks. Each list holds ordered
`[catalog_id, f32_score_bits]` pairs. Source-order `u16` ordinals
recover all relevance denominators without original titles or story
IDs. Replay compares the lists with fingerprints from a separate Rust
implementation that updated a score array from word counts and scanned
the **full** catalog in ID order. The SHA-256 stream contains a one-byte length per
query and each pair as two little-endian `u32`s, including queries
without positives. All **590,978** IDs and score bits matched.
An independent audit of both runs also recomputed the denominators,
the seven measures at each cutoff, the equal-story means, the six
example selections, process order, export digests and paired costs.

## Three Rust BM25 engines

[Follow a title and inspect the rounds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/story-engines.html) ·
[Frozen protocol](story-engines-protocol.md) · [Adapters](engines/src/) ·
[Numerical check](engines/examples/verify.rs) · [Full answers and clocks](results/native-story-engines.json.gz)

**Question.** With the same words, BM25 parameters and tie rule, how
often do three implementations return the same top ten? How much time
and memory does each need to build an index and export 256 searches?

Reuse [the same-story extraction](#same-story-search) from Fabio
Gasparetti’s [UCI News Aggregator](https://doi.org/10.24432/C5F61C)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). From
422,937 titles the [preparation](news-protocol.md) removes duplicates,
earlier stories and near copies across time windows. Withhold every
fifth cleaned title in each archive. June has **53,806** catalog rows
and **13,451** queries, July–August **64,407** and **16,101**. Complete
June first. No fitting across windows, tuning or selection. A result
can be newer than its query. These archives and the TabRivet answers
have appeared before.

**Settings.** Split Unicode alphanumeric runs before lowercasing them.
Keep all occurrences, including common words. Query each distinct word
once, in lexical order, matching any word. Set `k1 = 1.2`, `b = 0.75`.
Rank positive scores high to low, smaller catalog ID first on ties.
No labels, URLs, dates, stemming or stored title fields in the indexes.

* **TabRivet** at `1a1e384`: default `SearchIndex` and a reused search
  session. Compute weights in `f64`, store and sum in `f32`. All
  **295,489** IDs and score bits had to match the [earlier BM25 export](results/native-story-search.json.gz).
* **[Tantivy 0.27.0](https://docs.rs/tantivy/0.27.0/tantivy/)**
  (MIT): one RAM segment, insertion-order IDs, raw tokens, frequencies
  and field norms. Manual reload, single-thread executor, native Boolean
  union and `TopDocs`. Length encoding changed **zero** titles here.
  Keep the library’s `f32` arithmetic and native summation order.
* **[`bm25` 2.3.2](https://docs.rs/bm25/2.3.2/bm25/)** (MIT):
  fit the public embedder on each catalog. Use its `u64` word IDs,
  `Scorer<u32, u64>` and unit query values. Check for collisions on
  **22,485 / 25,298** distinct catalog and query words before timing;
  none found. `matches` returns all candidates. Resolve every tie that
  reaches the top ten by ID before truncation, including the full tie
  at the cutoff. This work is timed.

### Agreement and quality

Primary descriptive measure: mean query **NDCG@10 ↑** on July–August.
Story ID equality defines relevance. One query per window lacked a
catalog positive. Skip it for quality; count every query for agreement.
The single empty test answer (query 5277) was eligible and scored zero.

| July–August | NDCG@10 ↑ | Hit rate@10 ↑ | Better / tied / worse vs TabRivet | Same ordered IDs vs TabRivet |
| --- | ---: | ---: | --- | ---: |
| TabRivet | 0.595836059 | 0.919503 | reference | reference |
| Tantivy | 0.595732335 | 0.919627 | 239 / 15,559 / 302 | 14,327 / 16,101 |
| `bm25` | 0.595836223 | 0.919503 | 1 / 16,099 / 0 | 16,094 / 16,101 |

* [Counts](../design/story-engines-scope.md), [query and equal-story means](../design/story-engines-scores.md),
  [wins and losses](../design/story-engines-outcomes.md) and [all four cutoffs](../design/story-engines-cutoffs.md).
  Use [the original seven measures](#same-story-search), including MAP
  with denominator `min(k, positives)` and MAP all with `positives`.
  Quality Δ is other engine minus TabRivet. Related headlines are
  dependent. These tiny differences do not establish superiority.
* [Agreement](../design/story-engines-agreement.md) separates first IDs
  from both-empty lists. In JSON `first_choices` adds those two counts.
  Compare ordered IDs separately from sets. For each query, count ranks
  up to the longer list’s length, then matching IDs and identical `f32`
  score bits **at that same rank and ID**. On test, `bm25` changed seven
  orders but no sets. Only query 3733 changed NDCG. Tantivy changed 1,774
  orders, including 375 changes in membership.

### Fresh processes and paired costs

17 December 2026 (Sydney), Apple M5 Pro, macOS 26.4.1, Rust 1.100.1.
One release worker, default features off for all engines, one CPU
caller, no parallel query loop. The [separate workspace](engines/Cargo.toml)
uses a [locked dependency set](engines/Cargo.lock), thin LTO and one
codegen unit. The SDK, CLI and archive replay need neither external crate.

| July–August · 256 queries | Load + build ms ↓ | Search + CSV ms ↓ | Operation ms ↓ | Wall ms ↓ | Peak bytes ↓ | Peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TabRivet | 65.507 | 9.703 | 75.377 | 78.677 | 27,090,944 | 25.836 |
| Tantivy | 92.974 | 15.017 | 107.969 | 111.050 | 25,075,712 | 23.914 |
| `bm25` | 91.502 | 853.082 | 946.415 | 952.550 | 39,739,392 | 37.898 |

Time the full catalog and query indices `floor((2j+1) × queries / 512)`,
`j = 0,…,255`. Use the same CSV reader and writer. **Operation** runs
from reading both title files through index construction, caller setup,
ranking, writing and flushing the export. Each process records its two
parts in ns. The supervisor measures startup through exit and process
peak RSS. A missing exit counter suppresses only that comparison’s
peak summaries. Directory size, logical index bytes and a writer sizing
input measure different things. Neither 64 MiB setting limits process RAM.

For A = TabRivet, B = Tantivy, C = `bm25`, run a discarded ABC warm-up,
then ABC, BCA, CAB, ACB, CBA, BAC. Apply the [build guard](story-filter-isolation.md)
before each triple and after each process, allowing an hour to start a
clear attempt. Commit to the first clear attempt regardless of timing.
The first complete schedule had **77** busy checks before the June
warm-up and **zero** rejected triples. Snapshots can miss short jobs.
Keep the local `builds.jsonl` in each split for the attempt history.
Each of the 42 exports, including warm-ups, matched the corresponding
engine’s subset of the full export: **107,520** ID and score pairs.

[Both windows](../design/story-engines-costs.md) · [All paired changes](../design/story-engines-paired.md).
Summaries use 36 measured processes. Cost Δ is median(TabRivet − other)
within matching rounds. On test, TabRivet had a shorter operation in all
six rounds against each adapter. Median paired differences were **−32.862 ms**
and **+2,039,808 peak bytes** against Tantivy, **−871.125 ms** and
**−12,648,448 bytes** against `bm25`. Tantivy used less peak RAM in
all twelve rounds across the two archives. Compare these particular
build-and-export jobs only. The subset cannot estimate a full export
or steady-state request latency.

### Reproduce and audit

```sh
# Offline: verify the published archive and recompute the tables.
cargo xtask story-engines --archive
cargo xtask story-engines --archive --json

# Optional: check the external adapters, using their own lockfile.
cargo test --manifest-path benchmarks/engines/Cargo.toml --locked --release --all-targets
cargo run --manifest-path benchmarks/engines/Cargo.toml --locked --release -- check

# Fresh run on Unix with ps. Skip preparation if you have the inputs.
cargo xtask news data/headlines --include-test
cargo xtask story-engines --news data/headlines/news

# Use the directory printed by the preceding command.
cargo xtask story-engines --archive runs/story-engines.YOUR_ID --json
cargo run --manifest-path benchmarks/engines/Cargo.toml --locked --release --example verify -- runs/story-engines.YOUR_ID
```

The driver checks the fixture, source order and hashes before timing.
Archive SHA-256 `7e23ca934163e659e6cc92a156a9ce7c82d6f7212182ef323a1de7211175f1e4`
binds a worker with SHA-256 `2f52dcfa56cfdf737a2d8c03e2361f38c3ed48f292b6dd3c36941eb99fb81c4c`.
Each case binds plan, worker, inputs, every ordered ID and score bit,
and all retained clocks. Replay reconstructs the CSV digests and
uses the pinned story ordinals from the preceding study. Independent
recalculations checked full exports, agreement, quality, order, process
observations, paired costs and archive bindings.

The optional [Rust verifier](engines/examples/verify.rs) reads local
title CSVs and exports. It uses only `std` and `csv` to reconstruct
counts and score every matching document. For **each** of TabRivet
and `bm25`, all **295,489** IDs and score bits matched its own formula
exactly. For **Tantivy**, all **295,489** scores fell inside a numerical
bound. With at most three matching terms we check the range of possible
addition orders directly. For longer sums, bound positive `f32` addition
error around an exact `f64` sum of the `f32` terms. No omitted document
was guaranteed to beat the last hit, including ID ties. In **1,895
June** and **2,153 July–August** lists the bound still allows a different
cutoff. This check does not independently reproduce Tantivy’s exact
ordering.

## Reopen or rebuild a search index?

[Try the calculator](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/story-search.html#when-does-saving-pay-off) ·
[Frozen protocol](story-index-protocol.md) · [Collector and replay](../xtask/src/compare/story_search/index.rs) ·
[88 process reports](results/native-story-index.json.gz)

**One batch:** 64 queries against an unchanged title catalog. Return up
to ten positive matches per query. **Save** reads the catalog and writes
an index. **Rebuild** runs `text search` from the catalog. **Reopen**
runs `text query` from the warm-up index, verifying its contents before
searching. Both search jobs publish a new CSV with 640 matches. Every
file write includes atomic publication. Each job runs in a new process.

Use the [same two UCI News Aggregator archives](#same-story-search)
(Fabio Gasparetti, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
[DOI 10.24432/C5F61C](https://doi.org/10.24432/C5F61C)). Keep all
53,806 June or 64,407 July–August catalog titles. Take the **first 64**
complete query records in file order. Use the same title-only inputs,
Unicode tokenization, TF-IDF cosine and BM25 (`k1 = 1.2`, `b = 0.75`).
The original validation decision fixed **July–August BM25 wall time ↓**
as the primary comparison for this study.

| Catalog | Save once ms ↓ | Rebuild → reopen ms ↓ | Peak RSS MiB ↓ | Index file bytes ↓ |
| --- | ---: | ---: | ---: | ---: |
| June · TF-IDF | 69.799 | 66.820 → 16.296 | 19.703 → 10.062 | 4,481,554 |
| June · BM25 | 73.485 | 66.140 → 16.902 | 20.070 → 9.891 | 4,315,650 |
| July–August · TF-IDF | 87.802 | 83.287 → 19.607 | 22.016 → 10.984 | 5,335,346 |
| July–August · BM25 | 85.156 | 83.156 → 18.576 | 21.891 → 10.789 | 5,148,010 |

Reopening used less wall time, operation time and peak RAM in **24/24**
pairs. The primary job took **77.7% less wall time** and **50.7% less
peak RAM** by ratio of medians. Count the save separately: the median
paired saving was **64.435 ms**, so the first strictly cheaper batch
was **2**, estimated as `floor(median(save) / median(rebuild − reopen)) + 1`.
All four cases gave 2. This projects the same workload repeatedly on
one host, with the file cache left alone. It excludes catalog updates,
network transfers and queueing. A long-lived Rust process can keep the
index in memory instead.

- [All costs](../design/story-index-costs.md) include median operation and
  wall time, exit peak RSS in bytes and MiB, median within-round change
  (reopen minus rebuild) and strict wins. A missing peak stays null.
- [Logical and file sizes](../design/story-index-sizes.md) differ: files
  store 32-bit offsets and length-prefixed UTF-8, while an in-memory
  index on this host uses 64-bit offsets and three words per string.
  Both retain `f32` postings and, for TF-IDF, `f64` query weights.
- **16 December 2026** · Apple M5 Pro · macOS 26.4.1 · Rust 1.100.1 ·
  CLI source `ef96d59` · `--release --no-default-features` · one CPU
  thread · 64 MiB logical budget. We used the first complete collection.
  Build checks were clear before, between and after the four cases.
  Warm each job once, then run all six permutations serially. Exclude
  the 12 warm-ups and four full-file checks from the 72 timed jobs.

```sh
# Replay without raw titles or saved indexes
cargo xtask story-index --archive
cargo xtask story-index --archive --json

# Or collect again in a quiet session. Reuse an existing news directory
# if you already prepared the two windows for the same-story study.
cargo xtask news data/headlines --include-test
cargo xtask story-index --news data/headlines/news
cargo xtask story-index --archive runs/story-index.YOUR_ID --json
```

The compressed record binds the protocol, CLI SHA-256 and observations,
including warm-ups. Replay reconstructs expected CSVs from the
[original ordered IDs and score bits](results/native-story-search.json.gz).
It checks each query hash, method, index identity, output hash, clock
and process order. A separate Python standard-library audit rebuilt
the vocabulary, offsets, document IDs and posting weights from the two
catalogs, decoded all **28** SafeTensors files, and checked each content
digest. Every `f32` posting matched bit for bit. For `f64` IDFs the
tolerance was four times machine epsilon relative to the reference.
All **56** short exports and **four** full exports matched the independent
full scan. The full files cover **590,978** ordered matches. Titles,
indexes and CSV exports stay local.

## Building a lexical index

[Try an index budget](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/story-build.html) ·
[Frozen protocol](story-build-protocol.md) · [Rust probe](native/story_alloc.rs) ·
[Collector and replay](../xtask/src/compare/story_search/build.rs) ·
[Recorded builds](results/native-story-build.json.gz)

**Decision: keep the first count inline.** In [the builder](../src/text/search/build.rs)
we now allocate a list only when a word appears in a second document.
Both methods made fewer heap requests across all four catalogs. No
case met the two requirements for a speed claim. We measured construction
and saving here. For repeated searches, see [reopening](#reopen-or-rebuild-a-search-index).

### Inputs and equivalence

Use the [same-story split](#same-story-search) of Fabio Gasparetti’s
[UCI News Aggregator](https://doi.org/10.24432/C5F61C)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Process
June before July–August. Withhold every fifth cleaned title: **13,451**
and **16,101** queries. Then generate two controls of **32,768** rows
each with [fixed templates and CSV digests](story-build-protocol.md#catalogs-in-order).
Shared repeats 76 terms. Unique repeats one per-row code and uses one
pier name per two rows. These controls isolate vocabulary shapes and
do not represent real traffic.

| Catalog | Documents | Terms | In one document only | Postings |
| --- | ---: | ---: | ---: | ---: |
| June | 53,806 | 20,732 | 7,564 | 506,176 |
| July–August | 64,407 | 23,411 | 8,553 | 605,863 |
| Shared | 32,768 | 76 | 0 | 196,608 |
| Unique | 32,768 | 49,409 | 32,768 | 131,072 |

Within each catalog run TF-IDF then BM25 (`k1=1.2`, `b=0.75`),
`title` column, 64 MiB logical budget. Both builders used a single
pass over the input, an ordered dictionary and the same checked CSR
writer. Version A is the builder at `83e777d` with the probe added at
`afcf5d6`. Version B is `4987a60`. Use Rust 1.100.1, Apple M5 Pro,
macOS 26.4.1, one caller, inference release builds. Measured 17 December
2026 (Sydney).

* Compare [logical and saved sizes](../design/story-build-sizes.md),
  method, source, dimensions and `content_sha256` with the [original
  index study](results/native-story-index.json.gz) and pre-change
  synthetic pins. The runner loads every output, including rejected
  attempts. The whole-file digest can vary with outer metadata order.
* A separate Python standard-library audit reconstructed all **2,879,438**
  posting pairs across the eight cases from raw titles. It decoded
  **145 SafeTensors files** and matched the vocabulary, offsets,
  `u32` IDs, `f32` weights, `f64` query IDFs and digests bit for bit
  on this host.
* Export the full news queries from both warm-up indexes with `k=10`.
  Across the eight CSVs, all **1,181,956** ranks, IDs and score bits
  matched the [original answers](results/native-story-search.json.gz).
  The [quality scores](#same-story-search) therefore carry over exactly.
* Separately check each method and version at the smallest whole-MiB
  budget and 1 MiB below it. For these inputs the threshold is
  `ceil(max(index_bytes, 8 × documents) / 1048576)`. All **16** boundary
  builds gave the expected index and all **16** smaller budgets failed
  without publishing an output. This post-hoc CLI check serves the
  interactive calculator.

### Heap requests, time and RAM

`stats_alloc` 0.1.10 counts `SearchIndex::from_csv` in **32** separate
processes (ABBA in each case). The two [event vectors](../design/story-build-events.md)
per version had to agree. Snapshot before saving or dropping the index.
**Heap requests ↓** add allocations and reallocations. Each term saved
one request: [one allocation or one resize](../design/story-build-requests.md).
For July–August BM25 that was 8,553 allocations and 14,858 resizes. The
allocated byte counter fell by **68,424 bytes**. It measures cumulative
traffic including growth, not resident memory.

| Before → Inline | Heap requests ↓ | Operation ms ↓ | Paired time | Lower | Peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| June · TF-IDF | 134,546 → 113,814 | 101.976 → 101.244 | −1.45% | 3/6 | 19.758 → 20.102 |
| June · BM25 | 134,532 → 113,800 | 108.303 → 104.744 | −5.51% | 4/6 | 20.109 → 20.000 |
| July–August · TF-IDF | 156,210 → 132,799 | 108.031 → 103.365 | −8.26% | 4/6 | 22.031 → 21.930 |
| July–August · BM25 | 156,196 → 132,785 | 139.002 → 132.445 | −3.93% | 6/6 | 22.398 → 22.258 |
| Shared · TF-IDF | 33,640 → 33,564 | 32.351 → 31.904 | −0.65% | 4/6 | 8.516 → 8.570 |
| Shared · BM25 | 33,634 → 33,558 | 33.108 → 31.776 | −3.06% | 5/6 | 8.445 → 8.547 |
| Unique · TF-IDF | 157,216 → 107,807 | 46.318 → 44.557 | −2.18% | 4/6 | 15.508 → 15.133 |
| Unique · BM25 | 157,201 → 107,792 | 44.833 → 44.857 | +1.60% | 3/6 | 15.156 → 14.781 |

[All clocks, exact bytes and paired differences](../design/story-build-costs.md).
Use a fresh uninstrumented `text index` process and output per run.
Operation includes reading, building and publishing. Wall includes
startup through exit. The supervisor collects process peak RSS at exit.
Discard one warm-up AB, then alternate AB and BA three times. Apply
the [build guard](story-filter-isolation.md) to each pair. Unique BM25
round five detected Cargo after the first side. Reject that partial
pair, wait through 59 busy checks and rerun both sides in order. Retain
the first clear pair in each slot: **112 processes** including **16**
warm-ups. Boundary checks can miss other work.

For each metric, take the median of six observations per version. For
paired Δ use the median of the six differences B − A. For paired time
use the median of `100 × (B − A) / A`. **Lower** counts strictly shorter
operations. July–August BM25 cleared the primary 10% request reduction
threshold at **14.99%**. Wall time ↓ went from **142.815 to 136.491 ms**,
paired Δ **−5.269 ms**. Exit peak fell from **23,486,464 to 23,339,008
bytes**, paired Δ **−196,608 bytes**. Peak increased in three cases,
by up to **401,408** paired bytes. Unique BM25 took longer on both
clocks. No case triggered the [regression rule](story-build-protocol.md#decision).
No case combined at least 5% lower paired operation time with at least
five wins. Treat the six pairs as descriptive on a shared host.

### Reproduce the builds

```sh
# Offline replay with the Rust dependencies installed
cargo xtask story-build --archive
cargo xtask story-build --archive --json

# Fresh run from 4987a60 on 64-bit Unix with ps.
# Prepare a separate checkout of the earlier builder and the same probe.
git worktree add --detach ../tabrivet-before-inline afcf5d6
cargo build --manifest-path ../tabrivet-before-inline/Cargo.toml --locked --release --no-default-features --target-dir runs/before-inline --bin tabrivet
cargo build --manifest-path ../tabrivet-before-inline/Cargo.toml --locked --release --no-default-features --target-dir runs/before-inline --example story_alloc
cp runs/before-inline/release/examples/story_alloc runs/before-inline/release/

# Skip preparation if the prepared news directory already exists.
cargo xtask news data/headlines --include-test
cargo xtask story-build --news data/headlines/news --previous runs/before-inline/release
cargo xtask story-build --archive runs/story-build.YOUR_ID --json
```

The driver builds the current CLI and probe separately. Local run folders
retain the files and `builds.jsonl` attempt histories. The published
archive SHA-256 is `89c3c73c9a542baa55de7833c638094c5d62ff06023a84e95d21fe7c66215adb`.
Each binding covers the plan, all four executable digests, case, probes,
build observations and exports. A second calculation checked those
bindings, the attempt schedule, allocator differences, clocks, RSS
and decisions. The published JSON replay matched the local report
byte for byte.

## Search only available titles

[Follow a replacement at rank eight](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/story-filter.html#fill-the-empty-places) ·
[Protocol](story-filter-protocol.md) · [Build isolation](story-filter-isolation.md) ·
[Continuation record](story-filter-continuation.md) ·
[Worker](native/story_filters.rs) · [Collector and replay](../xtask/src/compare/story_search/filter.rs) ·
[Ordered results and clocks](results/native-story-filter.json.gz)

**Question.** Which ten titles can a reader open? Retain the two
[same-story catalogs](#same-story-search) from UCI News Aggregator
(Fabio Gasparetti, [DOI 10.24432/C5F61C](https://doi.org/10.24432/C5F61C),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Of 422,937
original headlines, use the 67,257 prepared June 2014 titles for
validation and 80,508 July–August titles for test. Withhold every
fifth title as a query. Keep one complete saved BM25 index per case
(`k1 = 1.2`, `b = 0.75`, 64 MiB limit, original corpus statistics).
The index takes only titles. Mark zero-based catalog rows divisible by
256 or by 16 as available. These synthetic rules use neither text nor
labels. They do not describe actual readers or live publication order.

**Quality.** The shortcut drops unavailable titles from the original
ten. Exact finds up to ten available titles with positive scores.
Count empty and full lists over **all** queries. For ranking metrics
skip only queries with no available same-story title. Count every
available positive in the denominator, and give eligible empty
lists zero credit.

| Window · stride | Available / all | Scored / all queries | NDCG@10 ↑ shortcut → exact | Empty lists ↓ |
| --- | ---: | ---: | ---: | ---: |
| June · 256 | 211 / 53,806 | 4,665 / 13,451 | 0.063985 → 0.650954 | 12,902 → 120 |
| June · 16 | 3,363 / 53,806 | 13,223 / 13,451 | 0.138897 → 0.514448 | 6,840 → 2 |
| July–August · 256 | 252 / 64,407 | 5,516 / 16,101 | 0.066756 → 0.648643 | 15,468 → 157 |
| July–August · 16 | 4,026 / 64,407 | 15,849 / 16,101 | 0.141944 → 0.505802 | 8,073 → 4 |

[All scores and list sizes](../design/story-filter-scores.md) ·
[Wins and skipped queries](../design/story-filter-queries.md). The
shortcut was always a prefix. Adding results never reduced NDCG, but
could lower precision (hits divided by actual results, zero for an
empty list). At stride 16, mean precision@10 ↑ fell **0.297085 →
0.265586** in June and **0.294014 → 0.254081** in July–August. The
first recovered example per case is the first query in file order
with a hit only in the additional results. Stories repeat across
queries; the examples illustrate the mechanism, not the average.

**Speed.** Time only the two exact paths: `search_excluding` with
the sorted complement and `search_within` with the sorted available
IDs. Precompute only the current side’s list. Each fresh process loads
and verifies the index, creates a session, constructs and hashes its
IDs, makes one first call, fingerprints a full pass, then times another
pass in input order. The warm clock includes tokenization, validation
of the ID slice on every call, scoring, selection and `black_box` of
the borrowed output. It excludes CSV parsing, setup and fingerprinting.

* [Warm ns/query ↓ and queries/s ↑](../design/story-filter-warm.md):
  median over six processes per side. Require five strict warm wins,
  median paired reduction ≥10% of the Exclude median, paired p99
  increase ≤5% of its Exclude median and paired peak increase ≤1 MiB
  with all peaks present. Choose separately for each case.
* [Latency ↓](../design/story-filter-latency.md): separate processes
  collect integer nanosecond histograms, including zero ticks. Take
  nearest-rank percentiles within each process, then medians. Report
  [startup costs ↓](../design/story-filter-startup.md) separately.
* [Wall ms and peak RSS MiB ↓](../design/story-filter-process.md):
  measure the entire throughput process through exit. Missing counters
  remain null. [Bytes](../design/story-filter-bytes.md) distinguish
  the shared logical index, ID slice, retained session capacity and
  exit peak. Δ is the median of Within minus Exclude within each pair.

**Results, Exclude → Within.** Both methods returned the same ordered
IDs and score bits for all **59,104** query and availability combinations.
Within passed the frozen rule in all four cases and won all **24** warm,
**24** p99 and **24** wall-time pairs. No calls took zero ticks.

| Window · stride | Warm µs/query ↓ | Paired change | p99 µs ↓ | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| June · 256 | 179.49 → 25.19 | −87.22% | 338.06 → 55.40 | 4,710.83 → 687.86 | 9.336 → 8.703 |
| June · 16 | 174.94 → 52.22 | −70.17% | 294.46 → 100.06 | 4,658.37 → 1,374.39 | 9.664 → 8.766 |
| July–August · 256 | 86.23 → 9.39 | −89.16% | 175.02 → 21.10 | 2,790.99 → 316.79 | 10.539 → 9.836 |
| July–August · 16 | 103.08 → 29.48 | −71.70% | 347.40 → 97.17 | 3,370.75 → 974.34 | 10.531 → 9.883 |

**Primary: July–August, stride 256.** Throughput ↑ went from **11,597
to 106,658 queries/s**. Median paired differences were **−76.89 µs**
warm, **−153.02 µs** p99, **−2,482.82 ms** wall and **−0.695 MiB** peak.
Median peaks were **11,051,008 → 10,313,728 bytes**. The shared index
took 5,755,980 bytes. ID slices took 256,620 → 1,008 bytes and retained
sessions 520,204 → 18,440 bytes. Across all four cases peak RAM was
lower in **22/24** pairs. It rose 65,536 bytes in June stride 256
round 4 and 360,448 in July–August stride 16 round 6. Loading the
same index took longer for Within in all six June stride 256 pairs.

**Host.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, native library
`a0f77bc`, `--release --no-default-features`, one CPU caller. For each
case and each clock, warm Exclude then Within once in fresh processes,
then alternate order for six pairs starting with Exclude. This gives
**112 retained processes**: 16 warm-ups excluded from summaries and 96
timed processes. Four separate direct-product references run untimed.

```sh
# No news CSVs, network or index files needed for replay.
cargo xtask story-filter --archive
cargo xtask story-filter --archive --json

# Fresh run. Skip preparation if the previous study already made these files.
cargo xtask news data/headlines --include-test
cargo xtask story-filter --news data/headlines/news --guard-builds
cargo xtask story-filter --archive runs/story-filter.YOUR_ID --json
```

The `--guard-builds` option uses Unix `ps` outside both clocks; omit
it on other systems. It allows up to an hour to start a clear pair and
retries both sides if a competing build appears after either side. Attempt logs
stay in `SPLIT/STRIDE-builds.jsonl`. Boundary checks can miss a job
that starts and ends between them.

The worker verifies list lengths and little-endian pairs of original
IDs and `f32` bits against a direct product. Each case binds both ID
digests, results, process schedules, worker hash and protocol. Offline
replay uses [the full-catalog answers and story ordinals](results/native-story-search.json.gz)
to reconstruct the shortcut and every relevance denominator. The
compressed records contain no headlines or original story keys.

**Collection history.** Discarded the entire first collection’s timings
after detecting unrelated Rust builds. On the guarded run, the original
ten-minute wait expired **before** the first July–August warm-up.
[Pinned both June attempt logs](story-filter-continuation.md) and
continued at the first missing pair after a break, keeping the same
worker, Rust measurement supervisor, saved index and acceptance checks.
The June runs and July–August runs were in different sessions. Compare
methods within the same workload and round.

The guard rejected **six attempts**: June stride 256 latency round 5,
June stride 16 throughput warm-up, then July–August stride 16 throughput
round 6, latency round 4 twice and latency round 6. An independent
recalculation from the source titles checked BM25 weights, all **571,032**
ranked ID and score pairs, the four saved indexes, relevance counts,
first clear pairs in the logs, all 112 retained processes and all four
case bindings. The compressed archive SHA-256 is
`132d62411bcefeab072381c2d21af25937c3944b8affe7c3be036cd4846c936b`.

## Sparse model files

[Explore the six rounds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/bundles.html#measure-save-and-load) · [Protocol](bundles-protocol.md) · [Rust worker](native/bundle.rs) · [Measurements](results/native-bundles.json)

How much memory does it take to publish, restore or check a model?
`cargo xtask bundles --archive` replays this storage comparison offline.
The four classifiers are synthetic. They share four labels and the
same deterministic weight formula. There is no fitting, dataset split
or accuracy measurement here.

| Inputs · model | File bytes | Save ms ↓ | Load ms ↓ | Peak save MiB ↓ | Peak load MiB ↓ | Inspect MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 84 · Logistic | 2,600 | 7.492 → 7.558 | 0.048 → 0.046 | 2.17 → 2.20 | 2.14 → 2.20 | 3.52 |
| 23,104 · Logistic | 624,144 | 8.168 → 8.741 | 1.547 → 1.607 | 4.98 → 4.09 | 4.59 → 3.97 | 5.19 |
| 23,104 · ReLU 64 | 6,170,384 | 12.850 → 12.714 | 4.404 → 4.318 | 20.92 → 9.42 | 15.22 → 9.61 | 5.19 |
| 100,000 · ReLU 256 | 103,505,464 | 125.517 → 109.228 | 63.895 → 56.950 | 302.20 → 105.86 | 205.83 → 107.45 | 11.01 |

**Before → after** compares whole-file storage at `e31c990` with 64 KiB
blocks at `e71b0c5`. Lower is better throughout. The largest model
saved **196.34 MiB** on write and **98.38 MiB** on load in the median
pair. Both logistic models show a tradeoff: the tiny one used more RAM
and the larger one took longer to save and load. Inspection uses a new
CLI command and returns a verified report, not a predictor.

15 December 2026, Apple M5 Pro, macOS 26.4.1, Rust 1.100.1. Both
workers were built in release mode without training features. One fresh
process per operation. After one warm-up per size and mode, the two
writers alternate and the three readers take all six orders. The table
shows separate medians of six observations. The manual also gives
[wall times and paired differences](../docs/bundles.md#six-runs-per-operation).
File caches were left intact. All reads for a size use the same file
from the earlier writer.

- **Operation** covers `Classifier::save` including atomic publication,
  `text::Predictor::load` including dictionary setup or `text inspect`
  including verification. Each checks the full payload.
- **Process wall and peak RSS** also include startup, fixture creation
  or post-load checks and exit. The reported peak is `peak_at_exit_bytes`
  from the supervisor. The worker’s own peak is sampled earlier.
  Unavailable counters stay `null`. One MiB is 1,048,576 bytes.
- **Compatibility:** all 56 writes, including warm-ups, were read by
  the opposite build outside the timer. The 56 scheduled loads and
  28 inspections also include warm-ups. Every load checked all mappings
  and float32 parameters. All 112 predictions on the first and last
  words matched their expected probabilities.

### Repeat the file comparison

In a separate checkout of `e31c990`:

```sh
cargo build --locked --release --no-default-features --example bundle
```

From the current checkout, give the earlier executable and then the
printed run directory:

```sh
cargo xtask bundles --previous /path/to/earlier/target/release/examples/bundle
cargo xtask bundles --archive runs/bundles.YOUR_ID
```

Collection builds the current worker and CLI, records their hashes and
retains four reference files. The **local** replay reads those files,
compares headers and every weight byte against the synthetic formula
and checks whole-file hashes. The **published** replay checks the pinned
JSON and reconstructs the expected file sizes, v1 content digests,
probabilities, inspection fields, run schedule and summaries without
needing the 110 MB of models. It cannot reconstruct timing conditions
or attribute performance to a different machine.

## Appliance forecasts and smartphone activities

[Study the one-hour forecasts](../docs/energy.md) · [Explore activity mistakes](../docs/motion.md)

```sh
cargo xtask signals --archive
cargo xtask signals --dataset energy
cargo xtask signals --include-test --xgboost PATH
```

The first command verifies the [published study](results/native-signals.json)
and recomputes all scores from [the prediction trace](results/signals.jsonl.gz)
and the original labels, offline. The second fits just the Rust networks
for one dataset on training and scores validation. The third reproduces
the full comparison on both datasets with the library described above.
Use `cargo xtask signals --archive runs/signals.EXAMPLE` to replay your run.

Each pair uses seed **42, 7 or 123**, one CPU thread and the same fitted
float32 design: 55 channels for appliances, 72 for activities. The Rust
worker exports training-fitted transforms once, and the supervisor checks
that every seed has the same preprocessing, labels and feature dimensions.
Validation selects the lowest RMSE (Wh) or log loss; predictions use the
saved best model. XGBoost 3.4.1 uses `gbtree`, `hist`, `eta=0.05` and up
to 2,000 rounds with patience 50. All three tree fits produced identical
scores per dataset. Class probabilities are divided by their row sum for
scoring, with the true-class probability floored at `f64::EPSILON` for
the logarithm. Smaller class IDs win ties.

Each trace record contains one method and seed, with predictions in
CSV order. Energy stores one number per row; Motion stores the predicted
ID then six probabilities. Replay checks hashes, ordering, dimensions,
probability sums, first-choice IDs and score agreement. Model and matrix
hashes identify the original run; the compact trace does not include
those binaries. Peak RSS covers each worker through saving its selected
model, before prediction export. The Rust wall timer covers training
from CSV. The tree timer starts from prepared matrices and includes
prediction export. **Do not use these times to rank training speed.**

`cargo xtask charts` also compares each tree prediction across seeds,
checks all 3,024 [lesson 23 predictions](results/energy-validation.csv)
against seed 42 and recomputes the [18 validation scores](results/energy-slices.csv)
from the source features. The weekly comparisons average absolute errors
over seeds. Numeric range checks use float32 training bounds. The
phone study matches [11 epoch records](results/motion-epochs.jsonl)
to the training and validation inputs, then recomputes the confusion
counts, per-person results and paired losses from the trace. Browser
examples use zero-based validation CSV row indices.

## Five later weeks of electricity readings

[Frozen protocol](time-folds-protocol.md) · [Input, model and worker hashes](results/native-time-folds.json)
· [Selection and evaluation predictions](results/time-folds.jsonl.gz)

```sh
cargo xtask time-folds --archive
cargo xtask time-folds --archive --json
cargo xtask time-folds --xgboost PATH
cargo xtask time-folds --archive runs/time-folds.EXAMPLE --json
```

The first two commands run offline. The third collects a fresh comparison
with the [3.4.1 shared library](#live-xgboost) in a new run directory.
Pass that directory to the fourth command. Use the order in `seeds` to
read `by_seed`. Each series has five `weeks` and a `pooled` score.

Use only [training rows](../examples/energy/train.csv) from Luis Candanedo’s
[UCI Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The [extractor](../xtask/src/datasets/energy.rs) takes 19,735 readings
from one home, drops the first week for lags and skips five targets at
each original split. Of the 12,669 training targets, score the final
5,040 exactly once per series. The original validation and test data
play no part. In this archive `validation` means **one earlier week for
selection**, and `test` means **the following evaluation week**.

Train on all available earlier targets (**Expanding**, 6,611 to 10,643
rows) or the last 4,032 (**Rolling**). Leave five rows out before each
of selection and evaluation. Input history for precomputed lags can
precede the first training row. Each fit estimates scales and calendar
categories from its training window alone. Both workers get the same
55 channels. The [protocol](time-folds-protocol.md#compare-the-forecasts)
lists all settings and the decision rule.

| Forecaster | History | Pooled RMSE ↓ Wh | Pooled MAE ↓ Wh | Wall ↓ s | Peak RSS ↓ MiB | Saved ↓ bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Last reading | — | 114.4234 | 53.9544 | — | — | — |
| TabRivet | Expanding | 89.8010 | 48.4911 | 0.3313 | 11.828 | 22,300 |
| TabRivet | Rolling | 91.5689 | 49.7279 | 0.2450 | 11.422 | 22,300 |
| XGBoost | Expanding | 90.8454 | 45.8081 | 0.1015 | 20.297 | 218,315 |
| XGBoost | Rolling | 93.9584 | 49.7014 | 0.0739 | 16.984 | 158,168 |

The first complete run used `9d42fae` workers, Rust 1.100.1, Apple M5 Pro,
64 GiB, macOS 26.4.1, one CPU thread. Each cost is the median of 15
processes. Native wall includes CSV processing and checkpoints. Tree
wall starts with prepared matrices and includes prediction export.
Compare histories within one engine. Peak RSS runs through saving the
model; a missing counter makes the median unavailable. The files are
SafeTensors and UBJ respectively.

**Keep Expanding for this recipe.** Pool residuals within seed before
averaging metrics. Rolling raised native RMSE by +0.5955, +2.6525 and
+2.0555 Wh (seeds 42, 7, 123). Mean **+1.7678 Wh** (+1.97%) missed the
required reduction of at least 0.8980 Wh. MAE rose by 1.2368 Wh.
Tree RMSE rose by 3.1130 Wh. All three tree seeds had the same scores
within each fold and policy. These weeks overlap in training history.

The runner checks all 30 CSV digests before the first fit. Replay
reconstructs the profiles, float32 matrices and labels, checks file
hashes and prediction order, then recomputes both scores on both splits.
An independent check used two-pass population moments, compensated sums
for the errors and a tolerance of 1e-9 Wh. Reopening the 60 models
reproduced all 120,960 predictions exactly. We also checked all 364
native epochs and 1,383 saved tree prefixes against selection RMSE.
The UBJ models stop at the selected round. Later discarded tree rounds
cannot be checked from the saved model. The compact archive preserves
selected epochs and rounds, not model binaries or training histories.

### Check the two-way clock against scikit-learn

The [160 reference cases](results/sklearn-time-folds.csv) cover every
combination of default and explicit sizes, gap and training cap. Blanks
mean the library default. Each `train:test` range excludes its end.
`cargo test --no-default-features --lib sklearn_time_series_split_windows`
checks all **871** windows without Python. To independently reproduce
the reference with Python 3.13 and scikit-learn 1.8.0:

```python
import csv
from sklearn.model_selection import TimeSeriesSplit

def span(indices):
    return f"{indices[0]}..{indices[-1] + 1}"

with open("benchmarks/results/sklearn-time-folds.csv", newline="") as source:
    for case in csv.DictReader(source):
        expected = case.pop("windows")
        rows = range(int(case.pop("n_samples")))
        opts = {k: int(v) for k, v in case.items() if v}
        windows = TimeSeriesSplit(**opts).split(rows)
        assert " ".join(f"{span(t)}:{span(v)}" for t, v in windows) == expected
```

The separate selection window and forecast-origin checks are TabRivet
extensions. For the five-week study apply the training cap **after**
reserving selection and its earlier gap.

### One command for five weeks

[Frozen workflow](backtest-protocol.md) · [Six reports and process costs](results/native-backtest.json)
· [Interactive scores](../docs/time-folds.md#fit-and-score-all-five-weeks)
· [Rust example](../examples/backtest.rs)

**All 30,240 forecasts matched bit for bit.** `backtest` fits all five
weeks in one invocation. It reproduced the 30 native models from the
[original comparison](#five-later-weeks-of-electricity-readings), including
their training-fitted profiles, selected epochs and stopping epochs.
The three seeds for each history are separate runs. No tuning, forecast
averaging or new model selection.

```sh
cargo xtask backtest --archive
cargo xtask backtest --archive --json
```

These commands work offline. The [replay](../xtask/src/compare/paired/time_folds/backtest/reference.rs)
uses the original prediction trace and Energy training rows to rebuild
the expected reports and prediction CSV hashes. The selection and test
weeks come from `train.csv`. Each export contains `source_row,fold,prediction`,
starting with data record 7,630 and ending with 12,669. It excludes the
entire prefix used to plan the first fit.
You can also [rescore those exact CSVs](#rescore-saved-folds) without a model.

**Read each pair as pooled / mean of five weekly scores.** RMSE and
MAE are in Wh. Lower errors and higher R² are better. The two MAEs
agree because the five weeks each have 1,008 rows. Pooled R² uses one
observed mean, whereas each weekly R² uses its own.

| History | Seed | RMSE ↓ (Wh) | MAE ↓ (Wh) | R² ↑ | Export (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expanding | 42 | 90.0331 / 89.6028 | 48.5838 / 48.5838 | 0.2431 / 0.2398 | 130,502 |
| Expanding | 7 | 89.8677 / 89.5595 | 47.9644 / 47.9644 | 0.2459 / 0.2380 | 130,510 |
| Expanding | 123 | 89.5023 / 89.2208 | 48.9250 / 48.9250 | 0.2520 / 0.2430 | 130,523 |
| Rolling | 42 | 90.6286 / 90.2277 | 48.4143 / 48.4143 | 0.2331 / 0.2289 | 130,305 |
| Rolling | 7 | 92.5202 / 92.1806 | 50.0793 / 50.0793 | 0.2007 / 0.1929 | 130,493 |
| Rolling | 123 | 91.5578 / 91.1407 | 50.6900 / 50.6900 | 0.2173 / 0.2130 | 130,371 |

![Median wall through exit and time from snapshot through export](../docs/assets/benchmark-backtest-wall.svg)
![Median peak RSS through exit and before report publication](../docs/assets/benchmark-backtest-ram.svg)

| History | Wall ↓ (s) | Exit peak ↓ bytes (MiB) | Timer ↓ (s) | Before report ↓ bytes (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Expanding | 1.851452 | 13,762,560 (13.125) | 1.747636 | 13,598,720 (12.96875) |
| Rolling | 1.430347 | 13,205,504 (12.59375) | 1.404515 | 13,041,664 (12.4375) |

Each cost is the median of three **five-fit** commands. Wall time
includes startup, clock checks, fitting, scoring, export, report
publication and exit. The internal timer starts after planning and
ends before report publication. Both peaks measure process RSS, at
different endpoints. An unavailable counter suppresses its own median.
These descriptive costs do not establish a speedup or RAM reduction
against running the fits separately.

**Source scans:** each `time-folds --origin … --holdout …` invocation
checks order, checks label availability, then writes a fold. Five
invocations consume the 2,111,392-byte source 15 times (31,670,880
bytes). `backtest` makes the two clock scans and writes one temporary
CSV: **3 scans, 6,334,176 bytes**. These are logical reads from the
algorithm, excluding operating system caching and reads of derived
files. [The snapshot](../src/data/folds/time/snapshot.rs) stores offsets
only at window boundaries. Training still reads the saved splits.
One test forward pass per batch supplies both metrics and the export.

| History | Temporary CSV (bytes) | 15 saved splits (bytes) |
| --- | ---: | ---: |
| Expanding | 2,111,392 | 8,870,824 |
| Rolling | 1,682,070 | 5,043,696 |

The snapshot skips history before the first training window. Disk
figures include CSV headers and exclude models, logs and checkpoints.

To collect a new local schedule on Unix, use a quiet host:

```sh
cargo xtask backtest --guard-builds
cargo xtask backtest --archive runs/backtest.EXAMPLE --json
```

Use the printed directory in the second command. The first published
schedule used CLI `d69b5c7`, Rust 1.100.1, Apple M5 Pro, 64 GiB,
macOS 26.4.1, one CPU thread. The [collector](../xtask/src/compare/paired/time_folds/backtest/collect.rs)
ran Expanding then Rolling, seeds 42, 7, 123, serially in new processes,
without warm-ups. No XGBoost installation is required. The build guard
checked process names before the schedule and after each command,
outside the timers. It deferred the start 26 times, accepted the first
schedule and discarded no commands. These snapshots cannot detect
every short-lived overlap. On hosts without `ps`, omit `--guard-builds`
and ensure isolation separately.

The collector checked all 90 split files, 30 selected models and
30 latest checkpoints on disk. The archive keeps normalized paths,
the executable digest and each report bound to its recipe and timing.
An independent CSV reader verified every forecast’s source position,
fold and f64 bits. Weekly, pooled and equal-fold scores matched to
`1e-9` absolute tolerance. Replay rejected 47 altered archives and
passed four checks covering missing RAM counters, a discarded prefix
and numerical tolerance.

## Five-fold validation

[Follow one person](../docs/folds.md) · [Plan recorded before fitting](folds-protocol.md)
· [Inputs, models and timings](results/native-folds.json) · [Prediction trace](results/folds.jsonl.gz)

```sh
cargo xtask folds --archive
cargo xtask folds
cargo xtask folds --xgboost PATH
```

The first command verifies the published comparison offline. The second
fits 30 networks. The third adds 30 tree fits using the official XGBoost
3.4.1 shared library. To check a local run, use `cargo xtask folds --archive
runs/folds.EXAMPLE` with the printed path.

**What stays together?** Start with the training CSVs from three
[CC BY 4.0 UCI datasets](../examples/README.md). Compare a row shuffle
with assigning whole IDs to the lightest fold, largest first. Both use
split seed 42, as specified in the [protocol](folds-protocol.md). An
independent partition checks the CLI’s preview and both output CSVs for
each of the 15 grouped splits, including original row order. Shuffling
shared all 32 car queries, 55–63 of 72 diners and all 17 phone wearers
between training and holdout. Grouping shared zero of each. Train only
on Motion, where both policies preserve the classification task.

**What selects the model?** For each policy, train on four folds and
hold out the fifth in turn, scoring each of the 5,962 windows once. The
worker calls the outer fold `test`: it always comes from `train.csv`.
Use `validation.csv` (1,390 other windows from people 7, 16, 23 and 29)
for early stopping in every fit. The original UCI test people are outside
this experiment. Training sizes range from 4,586 to 4,886 for grouped
folds and 4,769 to 4,770 for row folds.

Use the [36 signal summaries](../examples/README.md#smartphone-activities)
in the [motion recipe](../examples/motion/classifier.yaml), excluding
the subject and activity. Standardize using each fold’s training rows
only. Both engines use these 36 values and 36 missing flags. TabRivet:
one width-64 residual block, AdamW at 0.003 with decay 0.01, batches of
128, 64 batches per shuffle block, at most 80 epochs, patience 10.
XGBoost: CPU `hist`, `gbtree`, `multi:softprob`, eta 0.05, at most
2,000 rounds, patience 50. Use the earliest minimum validation log
loss. One CPU thread, seeds 42, 7 and 123 for both engines.

| Split | Model | Log loss ↓ | Accuracy ↑ | Macro F1 ↑ | Wall s ↓ | Peak MiB ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Shuffled rows | TabRivet | 0.38875 | 85.50% | 0.8483 | 0.320 | 11.30 |
| Shuffled rows | XGBoost | 0.11015 | 97.94% | 0.9782 | 0.963 | 38.14 |
| Whole people | TabRivet | 0.46293 | 82.35% | 0.8155 | 0.329 | 11.30 |
| Whole people | XGBoost | 0.52087 | 83.83% | 0.8303 | 0.912 | 36.67 |

**How are results combined?** Put predictions back in original row order
across all five folds before scoring each seed. Divide the true-class
probability by its row sum and floor at `f64::EPSILON` before taking the
negative natural logarithm. The first class wins exact ties. Average
the three scores, never the probabilities. Tree predictions were identical
across seeds within each split and fold. Holding out whole people raised
mean loss for [13 of 17 people](../design/folds-people.md) for TabRivet
and all 17 for XGBoost. Adjacent windows overlap by half. Both the training
population and the potential for shared samples change; the folds are
dependent and cannot separate those effects.

**Resource boundaries.** Medians of 15 fresh worker processes per row,
Apple M5 Pro, macOS 26.4.1, Rust 1.100.1. Peak RSS through saving the
selected model precedes prediction export. TabRivet wall time includes
CSV preprocessing and checkpoints. XGBoost starts with fitted matrices
and includes prediction export. Compare times within each engine.
[Split costs](../design/folds-splits.md) use separate processes after a
preview, including CSV I/O, recipe checks and process exit. The grouped
phone split took a median 37.73 ms and 9.12 MiB across five folds.

**Replay.** The [Rust checker](../xtask/src/compare/paired/folds.rs)
reconstructs both partitions, all 360 training scales, and the hashes of
30 float32 matrices and their labels. It verifies the 60 trace records
against the selected-fit metadata and recomputes all three metrics on both
splits for every fit. The trace contains 71,544 outer and 83,400 early-stopping predictions
(one class ID and six probabilities each). It does not contain trained
models. `cargo xtask charts` also checks the per-person viewer and tables.

## Grouped cross-validation

[Protocol recorded before implementation](cross-validation-protocol.md) ·
[Interactive figures](../docs/cross-validation.md) ·
[All nine processes and 45 fits](results/native-cross-validation.json) ·
[Outer predictions and selection history](results/cross-validation.jsonl.gz) ·
[CLI and Rust API](../docs/tuning.md#read-a-cross-validation-report)

```sh
cargo xtask cross-validation --archive
cargo xtask cross-validation --archive --json
cargo xtask cross-validation
```

The first two commands replay the checked-in results offline. The third
starts nine fresh processes in order, each fitting and scoring five
whole-group complements. Replay another run with `--archive runs/cross-validation.EXAMPLE`.
The JSON report includes `summaries`, `archive.processes`, `previous_motion`
and `motion_comparison`. A positive Δ means **equal-fold minus pooled**
is positive. Higher is better for ↑ and lower for ↓.

**What changes?** Score exactly the same predictions two ways. Pool all
held-out rows (eligible queries for ranking), then separately give each
finalized fold metric one fifth of the result. Average the three seed
scores, not their predictions. The first valid run used 570 epochs across
45 fits and scored 23,172 outer rows. All 312 outer ranking queries had
positive gain. Folds reuse training data and share checkpoint-selection
data. They do not represent five independent samples.

| TabRivet · three seeds | Metric | Pooled | Equal fold | Δ before rounding |
| --- | --- | ---: | ---: | ---: |
| Cars | NDCG@10 ↑ | 0.981318 | 0.980526 | −0.000792 |
| Cars | MRR@10 ↑ | 0.994792 | 0.994444 | −0.000347 |
| Restaurants | NDCG@10 ↑ | 0.821023 | 0.821441 | +0.000419 |
| Restaurants | MRR@10 ↑ | 0.876488 | 0.876653 | +0.000165 |
| Motion | Log loss ↓ | 0.462930 | 0.454819 | −0.008112 |
| Motion | Accuracy ↑ | 0.823493 | 0.824728 | +0.001235 |
| Motion | Macro F1 ↑ | 0.815526 | 0.812452 | −0.003074 |

**Inputs.** The three [UCI datasets, CC BY 4.0](../examples/README.md)
use the previous [five-fold assignments](#five-fold-validation) on
`train.csv`, split seed 42. Within each dataset, train with seeds 42, 7,
123, fixing one seed for all five fits. Checkpoint selection always uses
the original `validation.csv`, with no IDs in common with the entire
source. No official test rows enter the experiment.

| Recipe | Source rows / IDs | Selection rows / IDs | Width | Batch | Shuffle batches | Epoch limit / patience |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Cars](../examples/cars/ranking.yaml) | 1,152 / 32 | 288 / 8 | 32 | 48 | 8 | 16 / 4 |
| [Restaurants](../examples/restaurants/ranking.yaml) | 610 / 72 | 238 / 28 | 16 | 64 | 16 | 25 / 5 |
| [Motion](../examples/motion/classifier.yaml) | 5,962 / 17 | 1,390 / 4 | 64 | 128 | 64 | 80 / 10 |

One CPU thread, one residual block, AdamW at 0.003, weight decay 0.01.
Fit all preprocessing anew on each complement. Cars uses six categorical
attributes, Restaurants eight. Both use uniform RankNet and select the
earliest highest NDCG@10. Car queries are constructed from price, doors
and boot size. Holding out diners can leave the same venues in training.
Motion uses 36 signal summaries plus missing flags and selects the
earliest lowest six-class log loss. No warm starts, tuning or refitting.

**Paired comparison.** All 15 Motion model contents and selected epochs,
17,886 predicted classes and 107,316 probabilities matched the earlier
grouped TabRivet exports exactly. Compare **both** engines using those
earlier [paired exports](results/folds.jsonl.gz) with the same probability
normalization and floor as above. XGBoost 3.4.1 pooled → equal fold:
log loss ↓ 0.520865 → 0.513803, accuracy ↑ 0.838309 → 0.839216, macro F1 ↑
0.830271 → 0.826210. TabRivet retained lower loss; XGBoost retained
higher accuracy and F1. No new tree timings were taken.

**Cost of the whole command.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1,
release build at `5f3c1a9`. Independent medians of three serial processes
per dataset, **five fits per process**, no warm-ups. Wall time includes
launch, partitioning, training, checkpoints, scoring, reporting and exit.
Exit peak is whole-process RSS from a one-child supervisor. The CLI
samples time and RAM before writing the final report. Disk counts the
five train/outer CSV pairs, separate from the selection snapshot and models.

| Dataset | Wall ms ↓ | Exit peak bytes ↓ | MiB ↓ | CLI ms ↓ | CLI peak bytes ↓ | MiB ↓ | Split bytes | Selection bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cars | 1,777.50 | 11,960,320 | 11.406 | 1,667.93 | 11,829,248 | 11.281 | 294,610 | 15,013 |
| Restaurants | 1,227.73 | 11,829,248 | 11.281 | 1,213.59 | 11,698,176 | 11.156 | 213,105 | 16,522 |
| Motion | 1,766.18 | 13,139,968 | 12.531 | 1,752.68 | 13,008,896 | 12.406 | 12,270,660 | 574,591 |

The first Cars process took **1,793.39 ms** wall vs **1,419.96 ms**
inside the CLI. Its 373.43 ms difference is retained. Subsequent
differences ranged from 13.50 to 18.97 ms. Subtracting the displayed
medians would not give the median paired difference.

**Verification.** After timing, [export each selected model](../xtask/src/compare/paired/folds/cv.rs)
on its complete `outer.csv` with the recipe batch size. Match the
original routed file SHA-256 digests. Check the saved profile, training
settings, selection history, patience and best checkpoint. Each trace
record binds the predictions to the process report, timings, executable,
recipe and fold. [Replay](../xtask/src/compare/paired/folds/cv/replay.rs)
reconstructs the splits and the earliest best epoch. An [independent scorer](../xtask/src/compare/paired/folds/cv/metrics.rs)
uses a stable full sort for ranking and global class counts for Motion.
All fold, pooled and equal-fold metrics must agree within `1e-12` absolute,
with exact counts. The direct classifier scores logits. No exported true
probability needed the historical floor. Missing exit counters remain
`null` and suppress the peak median.

## Equal weight per person

[Protocol](equal-groups-protocol.md) · [14 process reports](results/native-equal-groups.json)
· [Paired exports](results/folds.jsonl.gz) · [Rust and CLI examples](../docs/cross-validation.md#give-each-person-one-vote)

```sh
cargo xtask equal-groups --archive
cargo xtask equal-groups --archive --json
cargo xtask equal-groups
```

The first two replay the original results. The third prepares both
inputs and runs 14 serial commands. Check a new run with
`--archive runs/equal-groups.EXAMPLE`. JSON includes `quality`, `cost`
and `archive.processes`. Within `cost`, `previous` is an explicit
column and `current` is automatic weighting. Both use the same release
executable.

**What does a vote mean?** Reuse the [Motion design](#grouped-cross-validation)
above: five folds on 5,962 windows from 17 people, split seed 42, selection
on 1,390 windows from four other people. Keep the 36 signal features and
six activities. Give each person one vote by assigning each of their `n`
windows weight `1/n`. Folds 0–4 now have masses 3, 3, 4, 3 and 4.
The weights change only the additional evaluation. The test set stays closed.

| Mean of seeds 42, 7, 123 | Log loss ↓ | Accuracy ↑ | Macro F1 ↑ | Mean of 17 individual macro F1s ↑ |
| --- | ---: | ---: | ---: | ---: |
| TabRivet | 0.461948 | 0.824835 | 0.817089 | 0.800991 |
| XGBoost 3.4.1 | 0.510313 | 0.840548 | 0.833291 | 0.812533 |

For both engines, read the earlier paired exports in source order,
check the first maximum, normalize each probability vector by its sum
and floor the true probability at `f64::EPSILON` for log loss. For
each participant, divide the loss sum and six-by-six confusion matrix
by the number of windows. Combine these counts **before** calculating
macro F1. The last column calculates individual F1s first. TabRivet
has lower average log loss; XGBoost has higher accuracy and macro F1.
These are diagnostics on the same held-out people. The cost study below
measures only TabRivet.

**What does the extra column cost?** Apple M5 Pro, macOS 26.4.1,
Rust 1.100.1, release `a7f9543`, one CPU thread. A reads the
[lesson 36](../notebooks/stops.ipynb) `share` column. B reads the
original input and looks up group counts in the split plan. Exclude
one AB warm-up with seed 42. Alternate AB and BA three times with
seeds 42, 7, 123 repeated twice. This leaves 12 measured processes,
60 fits, 716 epochs and 71,544 held-out rows. Only the fitting commands
are timed. Preparing the input CSV and auditing the files are separate.

| Five fits per command | A · Column | B · Automatic | Median paired B − A | B lower |
| --- | ---: | ---: | ---: | ---: |
| Source bytes ↓ | 2,581,548 | 2,453,542 | −128,006 | 6/6 |
| Ten split files, bytes ↓ | 12,910,720 | 12,270,660 | −640,060 | 6/6 |
| CLI before report, ms ↓ | 2,013.285 | 2,090.827 | −5.139 | 3/6 |
| Wall through exit, ms ↓ | 2,032.419 | 2,109.044 | −12.349 | 3/6 |
| Peak RSS through exit, bytes ↓ | 13,606,912 | 13,950,976 | +106,496 | 2/6 |
| Peak RSS through exit, MiB ↓ | 12.977 | 13.305 | +0.102 | 2/6 |

The two arm medians and the median paired difference can point in
opposite directions. The wall times split evenly; automatic weighting
saves disk and a CSV preparation step, with no consistent speed or RAM
advantage here. Both methods also store the same 574,591-byte selection
snapshot and separate model files. An unavailable exit counter stays
`null` and suppresses the paired peak comparison.

**Replay checks.** All seven pairs, including warm-up, gave identical
weighted scores and weight summaries. All 70 selected model digests,
selection metrics, epoch counts and unweighted scores matched the
original cross-validation reports. Rebuild each source and split digest,
check the original paired predictions for both engines, then compare the
native weighted fold, pooled and fold-mean scores to `1e-12` absolute
(`1e-9` for effective rows). The [Rust runner](../xtask/src/compare/paired/folds/cv/equal.rs)
binds each report and its timing to the executable, recipe, mode and round.

## Source-ordered predictions

[Frozen protocol](out-of-fold-protocol.md) · [All reports and rescoring results](results/native-out-of-fold.json)
· [Measured figures](../docs/cross-validation.md#rescore-a-shorter-list)
· [Runnable Rust example](../examples/cross_validate.rs)

```sh
cargo xtask out-of-fold --archive
cargo xtask out-of-fold --archive --json
cargo xtask out-of-fold
```

The first two commands verify the published run offline. The third
runs the comparison again. Pass `--archive runs/out-of-fold.EXAMPLE`
to replay a local run. JSON includes `archive.datasets[].processes`,
the nine `rescored` reports and `summaries` with `seeds`, `at_k` and
`cost`. Within each pair `previous` means A (report only) and `current`
means B (also save `out-of-fold.csv`).

**Same fits, different output.** Reuse [these three UCI recipes and
splits](#grouped-cross-validation), with no changes to features, five
folds, training, selection or scoring. Split seed 42. One CPU thread.
Only `train.csv` contributes held-out scores. `validation.csv` selects
checkpoints. No weights, tuning, test data or refit. A and B run the
same `cross-validate` command. B adds `--out-of-fold`. Neither invokes
`predict` separately. After timing, score each distinct export once
against its original `train.csv`.

**What fits on screen?** Average scores over training seeds 42, 7 and
123. Every query has a positive grade and gets one vote. A hit has
grade above zero. Ties retain input order. [MAP@k](../docs/rank-map.md)
sums precision at each hit and divides by the smaller of k and the
number of positives, before averaging over queries. Recall divides
hits by all positives, even those outside the displayed list.

| Held-out queries | MAP@1 ↑ | MAP@3 ↑ | MAP@5 ↑ | MAP@10 ↑ | Recall@3 ↑ | Recall@10 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cars · 32 | 0.989583 | 0.980903 | 0.970208 | 0.975499 | 0.307403 | 0.805556 |
| Restaurants · 72 | 0.800926 | 0.782793 | 0.797252 | 0.843442 | 0.382876 | 0.964524 |

For Motion, the external probabilities reproduce pooled log loss ↓
**0.462930**, accuracy ↑ **0.823493** and macro F1 ↑ **0.815526**.
No true-class probability reached the external `1e-15` floor.
See [all four cutoffs](../design/cv-export-scores.md) and
[temporary and final file sizes](../design/cv-export-files.md).

**Time and memory.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1,
release `4029321`. For each dataset exclude one AB warm-up (seed 42).
Run six pairs, alternating AB and BA with seeds 42, 7, 123 twice.
The first complete run recorded 42 serial commands, 210 fits and
2,622 epochs. The measured 36 commands covered 180 fits, 2,280 epochs
and 92,688 held-out rows. A and B are medians. Δ is the median of
the six paired differences before rounding. Ties do not count as wins.

| Dataset | Five fits | A · Report | B · With CSV | Paired B − A | B lower |
| --- | --- | ---: | ---: | ---: | ---: |
| Cars | Wall ms ↓ | 1,513.84 | 1,507.40 | +13.30 | 3/6 |
| Cars | CLI ms ↓ | 1,494.61 | 1,490.99 | +12.82 | 3/6 |
| Cars | Exit peak bytes ↓ | 11,976,704 | 12,115,968 | +122,880 | 0/6 |
| Cars | Exit peak MiB ↓ | 11.422 | 11.555 | +0.117 | 0/6 |
| Restaurants | Wall ms ↓ | 1,215.39 | 1,217.00 | +24.89 | 2/6 |
| Restaurants | CLI ms ↓ | 1,200.18 | 1,201.05 | +22.48 | 2/6 |
| Restaurants | Exit peak bytes ↓ | 12,050,432 | 12,066,816 | +65,536 | 3/6 |
| Restaurants | Exit peak MiB ↓ | 11.492 | 11.508 | +0.062 | 3/6 |
| Motion | Wall ms ↓ | 1,907.01 | 1,819.73 | −66.71 | 5/6 |
| Motion | CLI ms ↓ | 1,889.78 | 1,802.45 | −67.02 | 6/6 |
| Motion | Exit peak bytes ↓ | 14,180,352 | 13,606,912 | −172,032 | 3/6 |
| Motion | Exit peak MiB ↓ | 13.523 | 12.977 | −0.164 | 3/6 |

Wall time and peak RSS include process exit. CLI time ends after
publishing the CSV and before writing `report.json`. An unavailable
measured exit peak stays `null` and suppresses that dataset’s paired
RAM summary. These whole commands include training and disk writes.
The mixed deltas do not establish a speed or RAM benefit from exporting.

**Verification.** The [runner](../xtask/src/compare/paired/folds/cv/out_of_fold.rs)
checks both physical checkpoints and each selection history after timing.
All 210 selected model content hashes, epochs, split digests and
scores matched the original study. [Replay](../xtask/src/compare/paired/folds/cv/out_of_fold/reference.rs)
uses the original [45 prediction traces](results/cross-validation.jsonl.gz)
and independently reconstructed group assignments to rebuild each
expected file. All 21 CSVs including warm-ups matched byte for byte.
The nine distinct files contain **23,172 rows, 130,488 prediction fields
and 2,553,593 bytes**. Check exact input and output SHA-256, sizes,
positions and fold numbers, then compare ranking metrics to a stable
full sort and classification scores to pooled scores within `1e-12`
absolute. Averaging is over seed scores, never over predictions.

## Rescore saved folds

[Frozen protocol](score-folds-protocol.md) · [Raw observations](results/native-score-folds.json)
· [Follow one prediction](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/score-folds.html)
· [Inference-only Rust example](../examples/score_folds.rs)

**15 runs, 53,412 held-out predictions.** Give
`score-folds` the run directory, the full source CSV and the target
column. Each scoring process scans the source and the prediction CSV
once. It needs the training report, but no model or split files.

```sh
cargo xtask score-folds --archive
cargo xtask score-folds --archive --json
```

Both commands verify the published archive offline. For individual
scores, inspect `archive.attempts` in the JSON. The last attempt’s
`samples` array includes the target, three file identities, process costs,
scoring report and SHA-256 binding for each case and seed. `summaries`
keeps the medians and file sizes. **To score the data yourself**, use
a new directory:

```sh
cargo xtask score-folds --prepare runs/saved
cargo run --locked --no-default-features --example score_folds -- runs/saved
cargo run --locked --release --no-default-features --bin tabrivet -- score-folds runs/saved/Expanding-42 examples/energy/train.csv --target appliances_wh
```

### Which predictions were checked?

Reuse the [grouped exports](#source-ordered-predictions) and
[five-week backtests](#one-command-for-five-weeks). See the
[UCI sources, extraction and attribution](../examples/README.md)
and the [four pinned files](score-folds-protocol.md#frozen-inputs).
No new fitting or model selection. Each row below describes one
seed. Run each case with training seeds **42, 7, 123** in that order.

| Case | Target | Records in `train.csv` | Scored | Unit |
| --- | --- | ---: | ---: | --- |
| Cars | `grade` | 1,152 | 1,152 | 32 queries |
| Restaurants | `rating` | 610 | 610 | 72 diners |
| Motion | `activity` | 5,962 | 5,962 | Windows from 17 people |
| Energy · Expanding | `appliances_wh` | 12,669 | 5,040 | Five later weeks |
| Energy · Rolling | `appliances_wh` | 12,669 | 5,040 | Same weeks, four-week training cap |

The [reconstruction](../xtask/src/compare/paired/score_folds/inputs.rs)
uses grouped export rounds 1–3 and the six accepted backtests. It
retains the original timing fields and run-relative paths in each
report. It rebuilds each CSV from the earlier prediction traces and
fold assignments. An independent check matched every byte to the 15
original exports, including all one-based positions and zero-based fold
IDs across 75 folds. The [scorer](../src/data/aligned/folds/check.rs)
also compares the normalized, ordered source records of each fold with
its original SHA-256, using one hash sink per fold.

- Cars and Restaurants matched the previous `score-ranking` outputs
  exactly, including every field at **1, 3, 5 and 10**. Ties keep
  original order. Motion matched the previous six-probability
  `score-predictions` results exactly for log loss ↓, accuracy ↑ and
  macro F1 ↑. Absolute tolerance: `1e-12`.
- Energy scored records **7,630–12,669**. The first 7,629 contribute
  to the source hash only. Pooled RMSE ↓, MAE ↓ and R² ↑ agreed with
  an independent calculation to within `1.5e-14` absolute (limit `1e-9`).
  [All seed scores and file sizes](../design/score-folds-seeds.md)
  use one export at a time, with no weighting or averaging predictions.

### File sizes and costs

The 15 commands consumed **20,333,151 source bytes**, **94,510 report
bytes** and **3,336,297 prediction bytes**. The [earlier example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/4b7dc05/examples/backtest.rs)
copied row numbers and labels for the Energy suffix into a second CSV.
Its LF-terminated header and 5,040 records take **44,401 bytes**.
Across six runs that meant **266,406 bytes written** and **266,406
bytes reread**. The new command needs **zero temporary label bytes**.
The grouped cases already needed none. These [logical file sizes](../design/score-folds-bytes.md)
do not measure physical disk traffic.

![Median time in milliseconds, through exit and inside the scoring command](../docs/assets/benchmark-score-folds-time.svg)
![Median peak resident memory before printing JSON and through exit](../docs/assets/benchmark-score-folds-ram.svg)

| Case | Wall ↓ (ms) | Timer ↓ (ms) | Exit peak ↓ bytes (MiB) | Pre-report peak ↓ bytes (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Cars | 2.357666 | 0.490958 | 4,603,904 (4.390625) | 4,489,216 (4.281250) |
| Restaurants | 2.169500 | 0.364708 | 4,603,904 (4.390625) | 4,505,600 (4.296875) |
| Motion | 9.399500 | 7.442125 | 4,603,904 (4.390625) | 4,505,600 (4.296875) |
| Energy · Expanding | 5.332791 | 3.495583 | 4,554,752 (4.343750) | 4,456,448 (4.250000) |
| Energy · Rolling | 5.263209 | 3.505500 | 4,571,136 (4.359375) | 4,472,832 (4.265625) |

Each column is a separate median of three fresh processes, **including
the first launch**. For Cars, the three wall times were **381.337541,
2.357666 and 2.174916 ms**. The first internal timer was **0.809208 ms**.
Wall time and exit peak RSS include startup, printing and exit. The
internal clock starts before opening `report.json` and stops before
printing. The internal peak covers process lifetime to that point.
An unavailable peak stays `null` and suppresses only its own median.
One MiB is 1,048,576 bytes. This study describes the cost of rescoring;
it does not establish faster execution, lower RAM or improved quality.

### Collect a local schedule

```sh
cargo xtask score-folds --guard-builds
cargo xtask score-folds --archive runs/score-folds.EXAMPLE --json
```

On a quiet Unix host, use the printed directory in the second command.
The published [collector](../xtask/src/compare/paired/score_folds.rs)
used CLI `7efd0fa`, Rust 1.100.1, `--release --no-default-features`,
Apple M5 Pro, 64 GiB, macOS 26.4.1. It checked all input sizes and
hashes before timing and after the schedule. The 15 processes ran
serially in table order without warm-ups. The guard observed no competing
builds, waits or discarded commands. It checks process names before
the schedule and after each command, outside the timers, so very short
overlaps can escape detection. A detected overlap discards the entire
prefix; all attempts stay in the archive. Offline replay checks every
command and permits only the first clear schedule.

## Early stopping margin

[Frozen design](min-delta-protocol.md) · [Step through all 45 curves](../docs/stopping.md)
· [Raw commands, reports and changed predictions](results/native-min-delta.json)
· [Results by seed](../design/stopping-seeds.md) · [All costs](../design/stopping-costs.md)

```sh
cargo xtask min-delta --preview
cargo xtask min-delta --archive
cargo xtask min-delta --archive --json
cargo xtask min-delta
```

The preview predicts which epochs qualify and when each fit will stop
from the [earlier validation curves](results/cross-validation.jsonl.gz).
The archive commands check the published run offline. The last command
trains both settings from scratch. Replay your own run with
`--archive runs/min-delta.EXAMPLE`. JSON includes the `forecast`,
`archive.datasets[].processes` and `summaries` with per-seed curves,
pooled and equal-fold metrics, and six cost pairs. `previous` is A,
`current` is B. All changes below are **B − A**.

**When is another pass worthwhile?** Reuse the [three UCI recipes,
features and disjoint splits](#grouped-cross-validation). For both
settings run `cross-validate --out-of-fold` on five whole-group folds,
split seed 42, one CPU thread. A omits `min_delta` (zero). B sets
`training.min_delta: 0.01` in the same YAML. After the first epoch,
save a new best and reset patience only for a loss strictly below the
last accepted loss minus the margin. Use `1 − NDCG@10` for ranking and
log loss for Motion. Only `validation.csv` selects checkpoints.
This is one fixed threshold in each metric’s units, with no tuning,
refit or test data.

| Dataset | Epochs ↓ A → B | Changed selections | Held-out metric | A · 0 | B · 0.01 | Δ |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Cars | 222 → 138 | 14/15 | NDCG@10 ↑ | 0.981318 | 0.976869 | −0.004449 |
| Restaurants | 169 → 116 | 11/15 | NDCG@10 ↑ | 0.821023 | 0.828883 | +0.007860 |
| Motion | 179 → 179 | 0/15 | Log loss ↓ | 0.462930 | 0.462930 | 0.000000 |

Count each fold and seed once. For quality, pool each seed’s held-out
queries or windows, then average scores over seeds 42, 7 and 123.
The margin saved **137 of 570 epochs**. All three seeds lost ranking
quality on Cars and gained on Restaurants. MRR@10 ↑ changed from
0.994792 to 0.989583 and from 0.876488 to 0.885913 respectively.
Motion accuracy ↑ **0.823493** and macro F1 ↑ **0.815526** were
unchanged. Results depend on the recipe and split. Zero stays the default.

**Cost.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, release `dd66d8d`.
First complete run: 42 serial commands, 210 fits, 2,314 epochs.
Exclude one AB warm-up per dataset (seed 42). Alternate AB and BA over
six pairs with seeds 42, 7, 123 twice. The 36 measured processes cover
180 fits, 2,006 epochs and 92,688 held-out rows. A and B show medians.
Paired Δ is the median of the six within-round differences, computed
before rounding. Wins count strictly lower costs.

| Five fits plus CSV | Wall ms ↓ A → B | Paired Δ ms | B lower | Exit peak MiB ↓ A → B | Paired Δ MiB | B lower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cars | 1,490.35 → 953.50 | −614.44 | 6/6 | 11.344 → 11.367 | −0.055 | 4/6 |
| Restaurants | 1,197.03 → 719.53 | −349.08 | 6/6 | 11.219 → 11.117 | −0.102 | 5/6 |
| Motion | 1,907.54 → 1,850.41 | −45.73 | 5/6 | 12.648 → 12.750 | +0.078 | 2/6 |

Wall time and peak RSS include exit. [CLI time and exact byte
counts](../design/stopping-costs.md) show the other two comparisons:
CLI time ends after CSV publication and before the report. A missing
exit counter stays `null` and suppresses the paired RAM summary. Both
ranking recipes were faster in every pair. Motion did the same work
in both settings. The peak RAM changes were small and mixed.

**Checks.** The [runner](../xtask/src/compare/paired/folds/cv/min_delta.rs)
writes the forecast before training. All 45 decisions matched. Every
margin history was an exact prefix of its strict counterpart. A reproduced
the original model identities and prediction files. After timing, a
separate `predict` command scored each of B’s 45 distinct models. All
20 unchanged selections matched the original model contents and outputs.
For the other 25, the archive adds 4,586 scores. [Offline replay](../xtask/src/compare/paired/folds/cv/min_delta/audit.rs)
reconstructs each source-ordered CSV and checks its byte length and SHA-256.
An independent Rust pass over all 42 physical CSVs (108,136 rows,
11,919,294 bytes) used full stable query sorts and six-class counts.
All 686 fold, pooled and equal-fold scores agreed within `1.89e-15`
absolute, with exact counts.

## Car Evaluation member grid

[Grid](../examples/cars/members.yaml) · [Six fits](../design/member-grid.md) ·
[Protocol, logs and predictions](results/cars-members.json.gz) ·
[Try different seed pairs](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/tuning.html#compare-one-network-with-three-shared-members)

**One network had the lower mean validation log loss ↓.** Three jointly
trained members won on seeds 42 and 7. Their loss increased by more on
seed 123 than it fell on the other two combined. Each setting got the
same three seeds on one split. The search retained the first seed (42)
of the winning setting. The standard deviation describes variation
across seeds, not uncertainty across splits.

| Members per fit | Mean log loss ↓ ± population SD | Accuracy ↑ | Macro F1 ↑ | Fit seconds ↓ (42 / 7 / 123) | Model bytes ↓ |
| ---: | ---: | ---: | ---: | --- | ---: |
| 1 | **0.097669** ± 0.011005 | 95.49% | 0.9276 | 1.192 / 1.226 / 1.163 | 10,392 |
| 3 | 0.099751 ± 0.006408 | **96.06%** | 0.9023 | 1.168 / 1.219 / 1.191 | 12,260 |

Each column of scores averages three **per-fit** scores. For three
members the classifier first averages probabilities *within* a fit.
File size is one `best.safetensors` per seed. The whole search took
**7.367 s** wall time. It reported one process peak of **13,025,280 B
(12.42 MiB)**. Fit times exclude the initial scan. The fits ran in
order in one process, so there is no paired speed or per-model RAM
comparison here.

**Data.** [Car Evaluation](https://doi.org/10.24432/C5JP48), M. Bohanec,
UCI (1988), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [split script](../examples/prepare.rs) checks `car.data`, maps
`unacc`, `acc`, `good`, `vgood` to grades 0–3 and keeps each combination
of price, doors and boot size together. We used 32 training groups
(1,152 rows, 58,861 bytes) and eight other validation groups (288 rows,
15,013 bytes). All six categorical inputs were present and each car was
unique. Vocabularies came from training only. Validation had 219, 60, 5
and 4 cars by grade. We left the test split closed.

**Reproduce.** Native CPU, Apple M5 Pro, macOS 26.4.1, Rust 1.100.1,
release build, two threads. The [recipe](../examples/cars/classifier.yaml)
uses width 32, one residual block, batch 128, 40 epochs and patience 6.
Only the member count changes between settings. All six fits reached
epoch 40. The validation exports used the same batch and thread settings
after timing ended.

```sh
cargo xtask charts
cargo tabrivet tune examples/cars/classifier.yaml --grid examples/cars/members.yaml --dry-run
cargo tabrivet tune examples/cars/classifier.yaml --grid examples/cars/members.yaml --run runs/car-members
cargo run --locked --example member_grid -- --models runs/car-members
```

The first command checks the [published archive](results/cars-members.json.gz)
without training. The next two preview and run a fresh search. The last
loads all six models for one car. To export an entire validation file,
repeat this command for trials `001`, `002` and seeds `42`, `7`, `123`:

```sh
fit=runs/car-members/trial-001/seed-42
cargo tabrivet predict "$fit/best.safetensors" examples/cars/validation.csv \
  --threads 2 --batch-size 128 -o "$fit/validation.csv"
```

**Evidence.** We retained the first valid search. A separate Python
check read the six SafeTensors files, verified their shapes and content
digests against the receipts, checked the selected recipe and recovered
the scores from 1,728 predictions. The archive contains the frozen
protocol, input and executable hashes, host, process measurements and
the report with relative model names. Each run adds the model size,
`content_sha256`, `validation_losses` by epoch and the `validation_csv`
text in source order.

The [Rust replay](../xtask/src/compare/paired/ensemble/member_grid.rs)
checks the archive and input hashes, class choices, probability sums,
accuracy, macro F1, selected epochs and scores. For each validation row
use `−ln(max(p[grade], 1e−15))`, then average over 288 rows. All six
losses agree within `1e−12`. Replay recomputes the trial means and
population deviations, checks the first-seed selection, then verifies
the tables, chart data and SVGs. The archive omits model weights.

## Budgeted search

[Try the grid](../examples/README.md#budget-a-restaurant-search) ·
[Frozen protocol](search-budget-protocol.md) ·
[Raw results](results/native-search-budget.json) ·
[All trials](../design/search-budget-trials.md) ·
[Timing and exact bytes](../design/search-budget-costs.md)

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/restaurants/search.yaml --dry-run
cargo xtask search-budget --archive
cargo xtask search-budget --archive --json
cargo xtask search-budget
```

The first command previews four trials without training. The next two
verify the saved results offline. The last builds the release CLI, checks
all four plans, runs **14** searches and verifies every fit. Use
`--archive runs/search-budget.SUFFIX` to check your run again.

**Data.** [UCI Restaurant & consumer data](https://doi.org/10.24432/C5DP41),
CC BY 4.0. [Join and split](../examples/README.md#rank-restaurants-for-new-diners)
by diner: 610 training ratings from 72 diners and 238 validation ratings
from 28 others. Encode three diner preferences and five venue attributes
on training only. Rank rated venues within each diner. Five validation
diners gave no positive ratings, leaving 23 for NDCG@10 ↑. The test set
stayed closed.

**Models.** One CPU thread, one residual block, RankNet, batch size 64,
shuffle 16 complete queries, at most 25 epochs. Cross widths 8 and 16,
learning rates 0.001, 0.003 and 0.01, and patience 2 and 5. A fits all
12 settings. B draws four without replacement. Each setting gets model
seeds 42, 7 and 123. Choose the lowest mean validation loss ↓
(`1 − NDCG@10`) and deploy its seed-42 model. Exact ties keep grid order.

| Search seed | Trial numbers | Fits | Selected / completed epochs | Winner | Mean validation NDCG@10 ↑ | Gap from A ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A · full | 1–12 | 36 | 163 / 289 | 12 | 0.878749 | 0 |
| B · 2026 | 1, 3, 6, 8 | 12 | 46 / 88 | 6 | 0.859942 | 0.018808 |
| B · 7 | 2, 3, 4, 5 | 12 | 41 / 83 | 5 | 0.855670 | 0.023079 |
| B · 123 | 1, 2, 5, 11 | 12 | 64 / 97 | 11 | 0.872912 | 0.005837 |

None of the three draws included trial 12. The gap uses unrounded means.
The samples overlap and share the same validation split. Trials 11 and
12 differed only in patience. They saved identical models at seeds 42
and 123; seed 7 improved at the longer patience. The
[budget viewer](../docs/tuning.md#try-another-budget) also replays all
4,095 nonempty subsets of the recorded leaderboard. Of 495 four-trial
subsets, 165 select trial 12 and 285 select its seed-42 model. These
counts use the observed fits, with no additional timing runs.

**Costs.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, revision `2c7bf04`.
First complete run, serial fresh processes. Exclude an AB warm-up.
Alternate AB/BA across six pairs, with search seeds 2026, 7, 123, 2026,
7, 123. Report arm medians and median within-pair B − A. Lower is better.

| Per command | Full | Sample | Paired Δ | Sample lower |
| --- | ---: | ---: | ---: | ---: |
| Wall ms ↓ | 6757.81 | 2090.07 | −4693.69 | 6/6 |
| Sum of fit times (ms) ↓ | 6062.60 | 1844.70 | −4227.03 | 6/6 |
| Exit peak RSS bytes ↓ | 12,517,376 | 12,173,312 | −335,872 | 5/6 |
| Exit peak RSS MiB ↓ | 11.938 | 11.609 | −0.320 | 5/6 |

Median wall time fell **69.1%** (ratio of medians). In round four the
sample used **114,688 more bytes** of peak RAM. Wall time covers
scans, training, checkpoint writes, selection and output through exit.
Fit timers cover training, validation and checkpoint writes after scans.
A missing measured exit counter suppresses both paired RAM rows.

**Verification.** Four dry runs agreed with an independent shuffle of
a materialized array. The [collector](../xtask/src/compare/search_budget/collect.rs)
reads every saved report and checks both SafeTensors files per fit
after timing. The archive stores a single copy of each of 36 distinct
trial/seed records, including the validation curves and best-model
content hashes. Each `binding_sha256` hashes a compact JSON array of
the protocol, recipe and CLI SHA-256 strings followed by the process
record without `binding_sha256`. Object keys are sorted.
[Offline replay](../xtask/src/compare/search_budget/replay.rs)
repeats the stopping decisions and reconstructs every ranking and pair.
A separate Rust validator checked all **336** fits, **2,647** completed
epochs, **1,489** selected epoch numbers summed over fits, all 14 saved
reports and selected recipes, including the warm-ups. Another Rust pass
reconstructed all four rankings, all 14 normalized leaderboard hashes
and all six paired costs. The timing comparisons agreed within `1e-8`
ms and the RAM values matched exactly.

## Search recovery

[Try two sessions](../docs/tuning.md#finish-a-search-in-stages) ·
[Frozen protocol](search-recovery-protocol.md) ·
[Process records](results/native-search-recovery.json) ·
[Time and exact bytes](../design/search-recovery-costs.md) ·
[Interactive costs](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/tuning.html#how-much-work-does-recovery-save)

```sh
cargo xtask search-recovery --archive
cargo xtask search-recovery --archive --json
cargo xtask search-recovery
```

The first two commands check stored evidence offline. The last builds
the native release CLI, runs the study, then checks every fit and both
arms. Use `--archive runs/search-recovery.SUFFIX` to check a new archive.

**Same plan, different starting points.** Use search seed 2026 from
[Budgeted search](#budgeted-search), including the same UCI Restaurants
split, features, model, stopping rules and model seeds. The first session
ends after trials 1 and 3. They used **30** epochs, with selected epoch
numbers summing to **18**. The pause report points to trial 6, seed 42.
There is no winner yet. Two fresh processes then compare:

- **A · Restart:** train all 12 models in a new directory (88 epochs).
- **B · Resume:** check both inputs, the earlier results and their models,
  then train trials 6 and 8 (6 new fits, **58** epochs, **28** selected).

Both commands rank trials **6, 8, 3, 1**. Trial 6 uses width 8, learning
rate 0.01 and patience 5. Its mean validation **NDCG@10 ↑ is 0.859942**.
The seed-42 [inference model](../docs/bundles.md) has content SHA-256
`e3b57f3d66c77768af163b1739e684b92ab4e11bfd833a8e4bb1aa9f75a7f4fa`.

**Measurement.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, `1c87340`.
One CPU thread. Each round starts with a new setup process. Exclude
round zero (setup, A, B), then alternate AB and BA for six pairs.
Wall time includes scans, verification, fitting, selection and output
through exit. Sum only the training, validation and checkpoint times
of fits executed by each command. The first six times in fit order in
the resumed report belong to setup. RSS is the process peak at exit.
Use sums for sequential times and maxima for sequential peaks, then
take medians. Paired Δ is the median of the six differences, B − A.
Suppress a RAM comparison if any required measured exit peak is missing.

| Work counted | A · ms ↓ | B · ms ↓ | Paired Δ ms | B faster |
| --- | ---: | ---: | ---: | ---: |
| Next command: restart vs resume | 8146.30 | 5218.52 | −2927.78 | 6/6 |
| From scratch: one session vs two | 8146.30 | 7671.35 | +222.89 | 2/6 |
| Setup on both sides: restart vs resume | 10599.13 | 7671.35 | −2927.78 | 6/6 |

After the pause, median wall time fell **35.9%** (ratio of medians).
Summed new fit times fell from **6911.09 to 4506.25 ms** (paired
−2404.83 ms, 6/6 lower). Setup alone took a median **2484.40 ms** and
peaked at **11,763,712 bytes** (11.219 MiB). The setup peak was lower
than either later peak in every measured round, so all three comparisons
give the same median exit RSS: **12,099,584 → 12,206,080 bytes**
(11.539 → 11.641 MiB). Paired Δ **+73,728 bytes** (+0.070 MiB);
two decreases, one tie and three increases.

**If you have a choice before starting**, two sessions took longer in
four pairs. The difference of the two medians has the opposite sign to
the median paired change. Timing varied substantially: the restart
command took 4.55–17.41 s and resume took 3.25–7.52 s. These are paired
measurements of this build. The [earlier budget study](#budgeted-search)
used a different build and timing session.

**Verification.** The [collector](../xtask/src/compare/search_budget/recovery/collect.rs)
checks saved recipes, selected metrics, histories and model tensors against
the [original trials](results/native-search-budget.json). The archive
lists fit times in trial then seed order. Each round binds the protocol,
reference and CLI digests to the record without `binding_sha256` as a
compact JSON array with sorted object keys. A separate Rust check matched
all **14** leaderboards, **7** pauses, **42** reused entries and **168**
physical fits (**1,232 epochs** including warm-up). Another pass verified
the seven bindings and all **294** file hashes before and after recovery,
then recomputed all three comparisons from nanoseconds and bytes. Timing
agreed within `1e-8` ms. Peak memory matched exactly.

**Separate mid-fit check.** A Rust probe sent SIGINT to its own process
running the restaurant ranker with width 4, patience 1 and seeds 42, 43.
It paused after one update (8 rows, no completed epoch). `tune --resume`
and an uninterrupted search agreed on all validation epochs, selected
recipe and all six best, latest and previous bundle identities. The
[CLI tests](../tests/cli/search.rs) also simulate a torn latest checkpoint,
recover from a partial epoch and compare the final tensors. These checks
are outside the timings.

## Search extension

[Run the example](../docs/tuning.md#grow-a-completed-search) ·
[Frozen protocol](search-extension-protocol.md) ·
[Process records](results/native-search-extension.json) ·
[Full cost table](../design/search-extension-costs.md) ·
[Interactive comparison](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/tuning.html#is-it-faster-to-extend-the-search)

```sh
cargo xtask search-extension --archive
cargo xtask search-extension --archive --json
cargo xtask search-extension
```

The first two commands check the stored results offline. The last builds
the release CLI and runs the study. Pass `--archive runs/search-extension.SUFFIX`
to check your own archive. Keep the [original trial records](results/native-search-budget.json)
in the checkout. They supply the validation curves and model hashes.

**Question.** Four settings have already produced a winner. How much does
it cost to try two more? [UCI Restaurant & consumer data](https://doi.org/10.24432/C5DP41),
CC BY 4.0. Rank rated venues for each diner. Fit three preference and
five venue features on 610 ratings from 72 training diners. Validate on
238 ratings from 28 others. Five have no positive gain, leaving 23 for
NDCG@10 ↑. The test split stayed closed.

**Protocol.** Same [RankNet recipe and grid](#budgeted-search), one CPU
thread, search seed 2026, model seeds 42, 7, 123. Only `sample.trials`
changes. Each round runs setup first. A and B use separate new folders.

| Command | Trial numbers trained | Fits trained / copied | Selected / completed epochs trained |
| --- | --- | ---: | ---: |
| Setup · finish four trials | 1, 3, 6, 8 | 12 / 0 | 46 / 88 |
| A · fresh six-trial search | 1, 3, 4, 6, 8, 10 | 18 / 0 | 66 / 138 |
| B · extend four to six | 4, 10 | 6 / 12 | 20 / 50 |

**Result.** Setup ranked **6, 8, 3, 1**. A and B ranked **10, 6, 8, 3, 4, 1**
with identical selected models for all 18 fits. Trial 4 waited nine more
epochs across three seeds than trial 3. All three selected bundles
matched, so trial 3 won their tie by grid number. Trial 10 (width 16,
learning rate 0.003, patience 5) won on mean validation NDCG@10 ↑,
**0.865800** versus trial 6's **0.859942**. For seed 42, the predeclared
deployment seed, the [scores](../design/search-budget-trials.md) moved
the other way, **0.871349 → 0.855710**. Both six-trial searches selected
`e71d7f2ecca3963e453c41b85f4ca0513a4cb8f264a8d42d5eb15727d7a04c33`.

**Measurements.** First complete study, Apple M5 Pro, macOS 26.4.1, Rust
1.100.1, native release CLI at `995594e`. All processes ran serially.
Exclude setup + AB in round zero. Alternate AB, BA three times. Compare
A with B alone for the **next command** and A with setup + B for the
**whole search**. Columns are medians across six rounds; paired Δ is the
median of the six right-minus-left differences. Count strict wins.

| Boundary and measure ↓ | A | B or setup + B | Paired Δ | Lower |
| --- | ---: | ---: | ---: | ---: |
| Next · wall ms | 4189.24 | 1715.57 | −2475.61 | 6/6 |
| Next · new fit ms | 3611.24 | 1249.72 | −2358.51 | 6/6 |
| Next · exit peak bytes | 12,419,072 | 12,451,840 | +32,768 | 2/6 |
| Next · exit peak MiB | 11.844 | 11.875 | +0.031 | 2/6 |
| Next · output bytes | 619,419.5 | 295,455 | −323,964.5 | 6/6 |
| Whole · wall ms | 4189.24 | 4426.82 | +161.80 | 1/6 |
| Whole · new fit ms | 3611.24 | 3589.97 | −95.22 | 4/6 |
| Whole · exit peak bytes | 12,419,072 | 12,517,376 | +139,264 | 0/6 |
| Whole · exit peak MiB | 11.844 | 11.938 | +0.133 | 0/6 |
| Whole · output bytes | 619,419.5 | 688,808.5 | +69,390.5 | 0/6 |

The extension command took **59.0% less wall time** (ratio of medians),
including input checks, model verification, copying, training and output
through process exit. The fit timer includes training, validation and
checkpoints for newly executed fits. Omit the 12 copied durations from
B. For sequential processes, sum times and take the larger exit peak RSS
within each round. One whole-search peak tied; five increased. Omit a RAM
comparison if any required measured exit peak is unavailable.

The new folder was **52.3% smaller** than A because copied fits omit
optimizer checkpoints and training logs. Keeping **both** folders took
**11.2% more** than A. These are sums of logical file lengths including
reports and recipes. Sizes can vary with paths and printed durations.
Half bytes arise from averaging two middle observations. Setup alone:
2706.41 ms wall, 2318.50 ms fit time, 12,460,032 peak bytes (11.883 MiB)
and 393,353 output bytes.

**Verification.** The [collector](../xtask/src/compare/search_budget/extension/collect.rs)
checked the two dry runs against an independent shuffle. It hashed all
100 setup files before and after each pair. A tree digest covers a
sorted map of relative paths to `[logical bytes, SHA-256]`. Each round
binds `[protocol SHA-256, reference SHA-256, CLI SHA-256, round, setup
digest before, commands]` in compact JSON with sorted object keys.
Commands follow wall-clock order; fit durations follow grid number then
declared seed. Independent Rust checks matched **21** reports, **336**
receipts and models, **252** training histories (**1,932 epochs**),
**84** independent copies, **2,436** file lengths and hashes, and all
seven bindings including warm-up. Recomputing from nanoseconds and bytes
matched the paired times within `1e-8` ms and the memory and size values
exactly.

## Stopping replay

[Try the example](../docs/stopping.md#replay-a-saved-run) ·
[Protocol](stopping-replay-protocol.md) ·
[Raw results](results/native-stopping-replay.json) ·
[Timings and RAM in bytes](../design/stopping-replay-costs.md)

```sh
cargo tabrivet preview-stopping examples/restaurants/seed-123 --min-delta 0,0.01 --patience 5,0
cargo xtask stopping-replay --archive
cargo xtask stopping-replay --archive --json
cargo xtask stopping-replay
```

**Question.** How much does it cost to compare four rules on one saved
validation history? A: four separate invocations, in the same order as
the output above. B: the whole grid. Both use the same native release
CLI. This includes process startup and JSON output in wall time. Neither
method trains a model or reopens the original data.

**Inputs.** [Restaurants](../examples/README.md#rank-restaurants-for-new-diners)
uses the [5,114-byte log](../examples/restaurants/seed-123/metrics.jsonl)
from trial 1, seed 123: 610 training ratings from 72 diners, 238 validation
ratings from 28 others, eight categorical features, width 16, one block.
Patience 5 selects epoch 11 of 16 at zero margin and 1 of 6 at 0.01.
With patience disabled, both settings need epoch 17, which is unavailable.
The [synthetic stress input](../xtask/src/compare/stopping_replay/inputs.rs)
is 17,078,077 bytes. Its RMSE ↓ drops by exactly 1/131072 per epoch for
100,000 epochs. At margin 0.01, patience 5 stops at 6 and selects epoch 1.
Disabling patience allows 76 replacements and selects epoch 99,637.
This is a parser and arithmetic check, not a quality measurement.

**Costs.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, `856b34f`.
First complete run: 70 serial processes. Per input exclude one AB warm-up
and alternate AB/BA over six measured pairs. For A sum the four times
and use the maximum of the four exit peaks. Arm columns show medians;
paired Δ is the median of B − A within rounds. Lower is better.

| Input | Wall ms ↓ A → B | Paired Δ ms | B faster | Peak MiB ↓ A → B | Paired Δ MiB | B lower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Restaurants | 34.40 → 8.83 | −25.57 | 6/6 | 8.562 → 8.523 | −0.039 | 5/6 |
| Synthetic | 317.24 → 80.08 | −238.91 | 6/6 | 8.578 → 8.562 | −0.016 | 4/6 |

CLI time through report construction ↓ was **1.078 → 0.303 ms**
and **287.878 → 72.591 ms** respectively. The peak differences were
small. A missing exit reading suppresses that input’s paired RAM summary.
The [verifier](../xtask/src/compare/stopping_replay.rs) regenerates both
input identities and all 112 expected results, including missing-history
responses. It checks the schedule, individual observations and report
bindings before rebuilding every comparison.
An independent Rust replay checked both physical logs, all 70 processes,
84 decisions and 28 missing-history results. All eight sets of cost
summaries matched within 3 × 10⁻¹⁴ in the reported units.

## Airfoil Self-Noise

[Interactive analysis](../docs/airfoil.md) · [Data and split rules](../examples/README.md#airfoil-self-noise)
· [Validation search](results/native-noise-grid.json) · [Paired comparison](results/native-noise.json)

```sh
cargo xtask noise-grid --archive
cargo xtask noise --archive
cargo xtask noise-grid
cargo xtask noise --xgboost PATH --include-test
```

The first two commands replay every saved prediction against the bundled
labels offline. The last two train new models; replace `PATH` with the
official [XGBoost 3.4.1 shared library](#live-xgboost). Omit `--xgboost PATH`
for native Rust alone. Omit `--include-test` for just validation.

**Question.** Can the network predict scaled sound pressure at unseen
wind tunnel settings? Keep all frequencies of each setting together.
Use **887 / 307 / 309 readings** in **64 / 21 / 21 sweeps**. The raw
and logged networks use five numeric features and five missing flags.
No cells are missing. The logged version uses log frequency, angle,
log chord, log speed and log thickness relative to chord.

**Selection.** The [grid](results/noise-grid.jsonl.gz) uses only train
and validation. Compare four input designs at seeds 42, 7 and 123,
one CPU thread, width 32, two blocks, learning rate 0.003, batch size
32, shuffle batches 32, at most 200 epochs, patience 25. For each fit
keep the earliest minimum validation RMSE. Choose the smallest **mean
row RMSE ↓** over seeds: Logged 2.4816, Scaled 2.4944, Curve 2.4970,
Raw 2.5729 dB. Scaled replaces log frequency with
`ln(frequency × thickness / speed)`. Curve adds the square of this
value. Keep seed 42 for the shipped example.

**Held-out comparison.** Freeze Raw and Logged before scoring test.
Refit at the same seeds. All six selected neural model digests,
validation scores and exported predictions matched the search. Run
XGBoost `gbtree` on the exact same fitted float32 matrix and labels
for each design. CPU `hist`, squared error, eta 0.05, up to 2,000
rounds with 50 rounds’ patience on validation RMSE. The two trainers
see float32 dB labels. The [common scorer](../xtask/src/compare/paired/noise.rs)
compares the [7,392 exported values](results/noise.jsonl.gz) with the
original decimal readings parsed as f64. The atlas uses the CLI’s f32
labels, so its last decimal places can differ.

| Mean test errors · dB ↓ | Row RMSE | MAE | Equal-sweep RMSE |
| --- | ---: | ---: | ---: |
| TabRivet raw | 2.4621 | 1.8775 | 2.4478 |
| TabRivet logged | 2.2715 | 1.7378 | 2.2408 |
| XGBoost raw | 3.1895 | 2.2170 | 3.1275 |
| XGBoost logged | 4.1108 | 2.8759 | 3.9908 |

Equal-sweep RMSE takes the square root **after** averaging the 21
within-sweep mean squared errors. Each metric is averaged over seeds,
not computed from averaged predictions. Seed 7 drove the neural gain;
Raw won the other two. Both tree designs gave identical predictions
across their own seeds. Four test sweeps (64 rows) had thickness outside
the training range. See [errors by sweep and thickness](../docs/airfoil.md#does-one-unusual-sweep-explain-the-result)
and [all 12 scores](../design/airfoil-scores.md).

**Cost.** [Paired timings](../design/airfoil-costs.md) and
[grid timings](../design/airfoil-grid-costs.md) are separate runs.
Rust 1.100.1, Apple M5 Pro, macOS 26.4.1, other work running. Neural
wall time includes training from CSV through the last checkpoint;
prediction runs separately. Tree wall time includes reading the prepared
matrix, fitting, saving the best rounds and exporting predictions.
Both measure peak resident bytes through the fit, before export.
For logged seed 42, that was **10.14 MiB** and **13.27 MiB** respectively.

## Three predictions from one file

```sh
cargo xtask shared-ensemble --archive
cargo xtask shared-ensemble --archive --json > shared.json
```

[Results and reproduction](shared-ensemble.md) · [Frozen protocol](shared-ensemble-protocol.md)
· [12 fits and process records](results/native-shared-ensemble.json)
· [48 CSV exports](results/shared-ensemble.csv.gz)
· [Check the quality limits](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shared-ensemble.html#check-the-quality-limits)

Sharing the hidden layers reduced deployed bytes ↓ by **64.23–64.71%**
versus three independent networks. None met both quality limits on both
splits. On Digits, test errors ↓ fell from **64 to 60** but log loss ↓
rose **8.70%**. For 24,608 validation rows median peak RAM ↓ went from
**10.141 to 9.805 MiB**. No workload met the prediction speedup rule.
Against **one network**, the shared model passed the quality rule on
Digits and the independent mean passed on both Digits and Spambase.

[Check the detailed classifier reports](shared-ensemble.md#check-detailed-classifier-reports)
on the saved predictions and see [all 24 process records](results/shared-report-check.csv)
for the 1,050,000-row temporary-file check.

## Calibrate the shared mean

[Frozen protocol](shared-temperature-protocol.md) ·
[Native archive](results/shared-temperature.json.gz) ·
[scikit-learn 1.8.0 results](results/shared-temperature-sklearn.json) ·
[Try two digits and inspect every pair](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shared-temperature.html)

**One temperature improved average test probabilities on both datasets.**
It kept every native class rank and binary review order intact. **Raw**
is the mean of three members of one shared model. **Scaled** raises each
Raw probability to `1/T` and normalizes over all classes. We trained
fresh models at seeds 42, 7 and 123. Each row below averages the three
scores on the same test file. Smaller log loss, Brier and expected
calibration error (ECE) are better.

| Test · Raw → Scaled | Log loss ↓ | Relative drop | Seeds better | Brier ↓ | Accuracy ↑ | ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits · 1,797 | 0.134352 → 0.127732 | 4.93% | 2/3 | 0.054714 → 0.054398 | 96.420% both | 1.277% → 1.140% |
| Spambase · 855 | 0.198359 → 0.195615 | 1.38% | 3/3 | 0.057541 → 0.057153 | 92.281% both | 2.020% → 1.577% |

Both cleared the 1% minimum drop, two-win, nonincreasing Brier and
unchanged ranking requirements. The **planned serving seed 42** on
Digits lost **2.29%** in test log loss (0.135040 → 0.138132) despite
lower calibration loss (0.031359 → 0.031326). Its T of 0.96022 sharpened
60 mistakes. The other two temperatures softened predictions. See
[contributions by correct and incorrect guesses](../design/shared-temperature-parts.md),
[all test scores](../design/shared-temperature-test.md) and
[calibration scores](../design/shared-temperature-calibration.md).
These previously studied test sets tell us about the fixed comparison.
The [earlier storage study](shared-ensemble.md) used different selection
rows and stands on its own.

**Can a more confident mistake cost less?** On Digits seed 42,
the wrong guess and the true digit both gained probability on rows
404, 679 and 1606. On seeds 7 and 123, both probabilities fell on
five and three mistakes respectively. [These 17 examples](../design/shared-temperature-digits.md)
include all eleven such cases, plus each seed’s first mistake and
first correct prediction with the same guess. Row numbers start at
one after the header. Try [row 679 on two seeds](../docs/shared-temperature.md#can-the-first-two-guesses-both-gain-probability)
or run [Prism](#notebook-runtimes) to inspect all ten probabilities.

We kept the training and test files for UCI [Digits](../examples/README.md#handwritten-digits)
and [Spambase](../examples/README.md#spambase) (CC BY 4.0). Split only
validation, by SHA-256 of the input features. Digits used 3,054 training,
364 selection and 405 calibration rows. Spambase used 2,871, 425 and
450. Use the [exact buckets, input encoding and recipes](shared-temperature-protocol.md#four-disjoint-roles).
All six selected checkpoints, calibration exports and temperatures
were locked before any test export.

The [Python reference](shared-temperature.py) fits scikit-learn’s
`CalibratedClassifierCV(method="temperature")` on those same Raw
probabilities with a frozen adapter. Mean test loss was **0.12773233**
on Digits and **0.19561542** on Spambase. The [largest absolute
test probability difference](../design/shared-temperature-reference.md)
from native scaling was **1.407 × 10⁻⁷**. scikit-learn reconstructs
the binary complement, takes `log(p + 1e-12)` and searches log inverse
temperature in [−10, 10]. The native fit keeps both probabilities, preserves
zeros and limits T to [0.25, 4]. This compares probability adjustments;
all times and RAM below are native.

**Serving costs.** One thread, seed 42, 32 passes over the selection
file. Each workload used one excluded pair and six alternating pairs
of fresh processes. All 28 attempts were accepted with zero waits.
Across 48 measured processes we timed **312,960 batches** containing
**605,952 rows**. Side values are medians of six processes. Paired
changes use the median of Scaled minus Raw within each round, relative
to the Raw median for percentages. These can differ from subtracting
the displayed medians.

| Dataset · batch | Batch p99 µs ↓ | Paired p99 | Rows/s ↑ | Paired rate | Exit peak MiB ↓ | Paired peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spambase · 1 | 9.082 → 9.735 | **+13.37%** | 171,413 → 167,004 | −2.13% | 17.025 → 16.842 | −188 |
| Spambase · 32 | 251.106 → 252.764 | +2.12% | 190,356 → 185,297 | −2.55% | 17.102 → 17.168 | −154 |
| Digits · 1 | 36.366 → 36.511 | +1.58% | 60,068 → 59,539 | −1.73% | 17.043 → 16.857 | −116 |
| Digits · 32 | 781.652 → 750.051 | −5.46% | 64,197 → 63,717 | −0.66% | 17.248 → 17.195 | −122 |

Only single-message Spambase crossed a cost limit: **+1.214 µs** p99,
above 5%. Scaled had the lower p99 in two of six rounds there. None
lost more than 5% throughput or added over 1 MiB of paired peak RSS.
Batch latency covers encoded input through decoded predictions.
Throughput includes CSV reading. Process wall and peak RSS run through
exit. [All 28 cost comparisons](../design/shared-temperature-serving.md)
include p50, p95, model load and wall time.

[Training and fitting T](../design/shared-temperature-fits.md) were
single observations per model. Fitting T took **2.795–2.865 ms** for
Spambase and **6.775–6.972 ms** for Digits inside the process. Fit wall
was **6.046–11.265 ms** and exit peak **16.812–17.598 MiB** across
both. The score cache used 7,650 and 32,805 logical bytes respectively,
with zero spill. The added JSON used **359–360 bytes**.

**Replay without training** from the checkout:

```sh
cargo xtask shared-temperature --archive
cargo xtask shared-temperature --archive --json > comparison.json
cargo xtask charts
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-project --python 3.12.16 \
  --with scikit-learn==1.8.0 --with scipy==1.18.1 --with numpy==2.5.5 \
  python -B benchmarks/shared-temperature.py
```

Rust checks the compressed archive digest, original decimal probabilities,
class IDs, full shortlist hashes, fit, quality scores and attempt ledger.
`charts` also replays the archived Python temperatures, metrics and
maximum probability differences. The last command refits the Python
reference. Optimizer results may vary slightly across platforms.

**First hosted collection:** [run 50103722846, attempt 1](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/50103722846)
at `b002f302b265f88fecae51251816c0c02785d452`, Ubuntu 24.04 image
`20261129.29.1`, Linux `7.0.0-1020-azure`, Xeon Platinum 8370C, four
logical CPUs, `MemTotal` 16,366,484 KiB. Rust 1.100.1, locked native
CPU release. Artifact 17141085508 held the models, all exports, host
and executable manifest. The published gzip is the original 1,605,911
bytes (3,625,273 uncompressed).

```text
8ea4b836f65cf2091b3c1ecd3ef4127e4ff3b034774e32a8f6811bff5c29913a  artifact.zip
08b699d168dfee20b59043cee524b8b5f6861d572b217e4d40db06e4362d8101  target/release/tabrivet
21bb18f6c47bbbf2e45de09e5f05fd3b142895d5d35788a7f460863e1d2269d6  target/debug/xtask
06845fc7f1b976034e67d97dc3c34b87478714d6a6824fedfff0ade41675b269  selected.json
4214d4a190dd47b4cf17099845722ce9ce3ad9d9f8f61f52f0409ce3f4b73277  shared-temperature.json.gz
c5eeb87e768b74fb6a2fd22e7bc62a844d657e67ca763f8836f898c10b47a837  report.json
898673a3d057a5c723dcbd3b35cd18c6a6f1ebcf75037c33ac8ee42fec0669c6  shared-temperature-sklearn.json
```

**Collect new fits**, initially with calibration only:

```sh
cargo xtask shared-temperature
cargo xtask shared-temperature --archive runs/shared-temperature.YOUR_ID --json
```

The first command writes a new folder in `runs/`. Replay checks every
epoch choice, each head’s predictions, the exact ordered mean, both
shortlists and the fitted probabilities. It checks the optimum by
bisecting the derivative independently of the native solver. A hosted
folder also includes `report.json` and `workers.sha256`; keep both
originals together. Save new replay output outside that folder. To compare
with scikit-learn on those same unadjusted scores:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-project --python 3.12 \
  --with scikit-learn==1.8.0 python -B benchmarks/shared-temperature.py \
  runs/shared-temperature.YOUR_ID/shared-temperature.json.gz
```

Use `--include-test` on a new collection to unlock held-out predictions
after all six fits. Add `--measure` on an idle Unix host with `ps` to
measure serving on selection inputs. The [manual workflow](../.github/workflows/shared-temperature.yml)
records the binary hashes, inputs, host, warm-ups and all attempts.
Every latency pair uses the same weights, rows, batch size and pass count.
The [Python comparison](shared-temperature.py) measures quality only.

## Shared prediction scratch space

[Frozen protocol and answer hashes](shared-scratch-protocol.md) ·
[Six process reports](results/shared-scratch.json.gz) ·
[Allocation worker](native/shared_alloc.rs) ·
[Rust replay](../xtask/src/compare/paired/ensemble/scratch.rs) ·
[Try the batches](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shared-scratch.html)

**Use the new serial scorer.** Across 55 warmed passes per build,
all **21,085 row results** matched bit for bit. Every pass allocated
fewer bytes and made fewer heap requests. The largest returned answer
shrank in eight comparisons and stayed equal in 47. These are allocation
results; the earlier [Raw versus Scaled timings](#calibrate-the-shared-mean)
used the previous scorer.

```sh
cargo xtask shared-scratch --archive
cargo xtask shared-scratch --archive --json > heap.json
```

The **primary pass** used Scaled Spambase predictions from an already
encoded dense matrix, one message per call. Across 425 calls, allocated
bytes ↓ fell **528,700 → 20,400** (−96.14%) and requests ↓ fell
**5,100 → 850** (−83.33%). Both exceeded the predeclared 75% reduction.
The largest answer ↓ stayed at **48 bytes**. With up to 32 messages per
call, the total stayed at **20,400 bytes** in Reuse, but that largest
answer grew to **1,536 bytes**. [All input and output combinations](../design/shared-scratch.md).

| Dataset · seed 42 | Rows per pass | Passes per build | Process peak MiB ↓ Before → Reuse |
| --- | ---: | ---: | ---: |
| [Airfoil](../examples/README.md#airfoil-self-noise) | 307 | 7 | 3.109 → 3.031 |
| [Spambase](../examples/README.md#spambase) | 425 | 24 | 5.141 → 4.688 |
| [Digits](../examples/README.md#handwritten-digits) | 364 | 24 | 5.297 → 4.859 |

Use `primary` for the main comparison, `cases` for all 55 and `inputs`
for the six process peaks in bytes. Pairs are **Before, Reuse**.
Each peak covers one fresh worker through the end of scoring, including
setup, references and checks. The 12,564 counted calls per build include
encoding for `row` and `rows`, scoring, decoding and dropping the answer.
The `dense` and `csr` inputs were encoded in advance. For each call we
checked balanced allocation and free counts and bytes. We sum allocation
sizes and positive resize growth; a resize counts as another request.
The [layout check](../xtask/src/compare/paired/ensemble/scratch/counts.rs)
also reconstructs each build’s counts independently of the allocator.

We retained the first complete schedules on an Apple M5 Pro, macOS
26.4.1, Rust 1.100.1, one inference thread. Both used identical worker
sources and `Cargo.lock`. The two original build manifests record the
checkout **before** committing the files being measured:

| Build | Manifest · parent checkout | Reproducible source revision |
| --- | --- | --- |
| Before | [c17c41c + allocation worker](results/shared-scratch-before.json) | `a20a3341b0e980a239a504b56c36796f98f3678e` |
| Reuse | [a20a334 + new scorer](results/shared-scratch-reuse.json) | `088d976a45b494c533dbdd736c732c8e27a1a1c6` |

The Before library tree is identical to `d8a7f8f` in the protocol.
Replay checks the published archive SHA-256
`bd237a48a8dac3bf77e07d10a6d031b3050efcd203c80b8fa40249217e6181cc`,
both manifests and executable identities, all input and answer pins,
case order, counters, peaks and the decision. No models are required.

### Compare two builds on your machine

To compare shared CPU builds, prepare **one** set of inputs in a new
folder. This fits one three-member network each for Airfoil, Spambase
and Digits and calibrates the two classifiers. `models.json` records
the model identities and selected epochs. Use the same files with
both executables.

```sh
cargo xtask shared-fixtures runs/shared-inputs
git worktree add --detach ../scratch-before a20a3341b0e980a239a504b56c36796f98f3678e
git worktree add --detach ../scratch-reuse 088d976a45b494c533dbdd736c732c8e27a1a1c6
for side in before reuse; do
  cargo build --manifest-path "../scratch-$side/Cargo.toml" \
    --target-dir "runs/scratch-$side" --locked --release \
    --no-default-features --example shared_alloc
done
cargo xtask shared-scratch --models runs/shared-inputs/42 \
  --previous runs/scratch-before/release/examples/shared_alloc \
  --current runs/scratch-reuse/release/examples/shared_alloc
cargo xtask shared-scratch --archive runs/shared-scratch.YOUR_ID --json
```

Run from the current repository root and replace the last path with
the directory printed by the collector. It sets `RAYON_NUM_THREADS=1`
for each worker. To inspect one report directly:

```sh
RAYON_NUM_THREADS=1 runs/scratch-reuse/release/examples/shared_alloc runs/shared-inputs/42/spam
```

`row` scores one borrowed row directly; `rows` passes a slice, even
when it holds just one row. `dense` and `csr` use fitted inputs.
`k = 0` means full output. The worker verifies every score and counts
the final short batch too. Compare `csv_sha256` before comparing costs.
Add `--pinned` only for the exact models, temperatures and predictions
in the protocol. Training on another CPU can change the last digits.

## Shared categorical inputs

[Frozen rules](shared-categories-protocol.md) ·
[All 39 comparisons](../design/shared-categories.md) ·
[Build and fits](results/shared-categories-build.json) ·
[Six process reports](results/shared-categories.json.gz) ·
[Interactive guide](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shared-categories.html#compare-the-input-buffers)

**Adopt Active IDs for wide, serial shared CPU inputs.** For the
256-bucket Direct mean, allocated bytes fell **98.50%** and requests
fell **50%**. The targets were at least 90% and 50%. Across 22 raw
requests the only heap difference was one fitted-width float32 array
per call. All 13 narrow requests and four wide fitted controls had
identical counts. Every returned class and probability bit matched.
There were zero resizes. We measured heap work; these runs don't tell
us how fast inference is.

```sh
cargo xtask shared-categories --archive
cargo xtask shared-categories --archive --json > keys.json
```

The [Rust replay](../xtask/src/compare/paired/ensemble/categories.rs)
checks the published archive and build hashes, binds each probe to its
worker, model, input and answers, then checks the counters against
the 64-bit answer layout. `primary` points to the 256-bucket Direct
mean. `cases` holds all 39 pairs in **Dense scratch → Active IDs**
order. `inputs` holds the three validation results and six process
peaks. Unknown peaks remain `null` in local reports.

| Buckets | Fitted columns | Direct mean bytes ↓ | Requests ↓ | Largest answer B ↓ | Probe peak MiB ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 134 | 495,136 → 495,136 | 30,946 → 30,946 | 16 → 16 | 9.812 → 11.219 |
| 256 | 262 | 32,926,544 → 495,136 | 61,892 → 30,946 | 16 → 16 | 10.156 → 10.031 |
| 4,096 | 4,096 | 507,514,400 → 495,136 | 61,892 → 30,946 | 16 → 16 | 11.641 → 10.078 |

Each row covers **30,946 calls**. The peak covers setup and all 13
workloads for that model, one process per build. It includes the
reference data. The mixed changes in peak RSS don't support a general
RAM reduction. Neither heap counter measures stack use.

**Data and quality.** We used D. Chen's [Online Retail](https://doi.org/10.24432/C5BW33)
(UCI, CC BY 4.0), [filtered to 128 products](../examples/README.md#recommend-products-from-earlier-purchases)
before the first cutoff. The [generator](../examples/repurchases.rs)
uses earlier purchase days and a `shopper:item` key to predict a repeat
purchase in the next 61 days. Days 121 and 182 gave 44,884 training
rows (8,049 positives). Day 243 gave 30,946 validation rows (5,739
positives). Pairs can recur across dates. No test labels were exported.
An independent reconstruction from the events matched both CSV hashes,
all three fitted widths and the ten validation rows falling into five
unoccupied buckets at 4,096. Those rows kept their numeric features.

| Buckets | Best / completed epochs | Mean hits ↑ | Mean log loss ↓ | Member 1 hits ↑ | Member 1 log loss ↓ | Train s ↓ | Wall s ↓ | Fit peak MiB ↓ | Model B ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2 / 5 | 25,686 | 0.423174 | 25,680 | 0.424300 | 0.539 | 1.055 | 12.891 | 13,444 |
| 256 | 2 / 5 | 25,679 | 0.424831 | 25,687 | 0.427048 | 0.740 | 0.773 | 14.641 | 23,684 |
| 4,096 | 1 / 4 | 25,692 | 0.424860 | 25,711 | 0.432359 | 7.525 | 7.559 | 77.703 | 333,516 |

These are validation identity checks for one baseline fit per layout,
not a bucket search. Training fitted preprocessing on earlier rows
only. Seed 42, one thread, width 16, one block, three shared members,
batch 512, up to 16 epochs and patience 3. **Train** is the CLI's
reported elapsed time. **Wall** brackets the process. Each model is
the selected SafeTensors file. The second member has index 1.

**Measurement.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1,
`aarch64-apple-darwin`, `stats_alloc` 0.1.10. The first collection
passed. The [same worker](../examples/shared_categories_alloc.rs)
ran serially in six fresh processes, 128, 256 and 4,096 on Dense
scratch, then the same order on Active IDs. Each request got one
complete warm-up and one counted pass. The [fixture](../examples/shared_categories_alloc/fixture.rs)
checks the original validation file, all nine CSV exports and top-1
probabilities against the full mean. Both builds scored **1,206,894
rows in 479,259 calls each**, including the final 2 or 226 rows.

The worker counts from the SDK call through dropping its result. It
checks that verification leaves the counters alone, that drop allocates
nothing and that every call balances bytes and requests. Fitted matrix
preparation is outside those intervals. Both full binary probabilities
and a single class score own 16 bytes per row. Batch calls also allocate
one vector of 32-byte full records or 24-byte shortlist headers.
The largest answer counts what drop released. A second implementation
checked all 78 measured passes and recomputed hits and log loss from the
original exports.

**Run a new comparison.** Use a fresh checkout, sibling directory and
output paths. The frozen commit adds the protocol to `6a95b5a` without
changing its production sources. Keep the baseline CLI and the same
three fits throughout. The generator's `--shared` option writes the
three recipes used here. Run from the current checkout in a POSIX shell:

```sh
set -eu
tree=../keys-baseline
git worktree add --detach "$tree" f578b18eae590b89810a765eb94b53259e510f28
cp examples/shared_categories_alloc.rs "$tree/examples/"
cp -R examples/shared_categories_alloc "$tree/examples/"
cargo run --locked --release --no-default-features --example repurchases -- runs/keys --shared
cargo build --manifest-path "$tree/Cargo.toml" --target-dir runs/keys-base \
  --locked --release --bin tabrivet
export RAYON_NUM_THREADS=1
cli=runs/keys-base/release/tabrivet
for b in 128 256 4096; do
  fit=runs/keys/$b
  "$cli" train "runs/keys/$b.yaml" --run "$fit" --quiet
  predict() {
    "$cli" predict "$fit/best.safetensors" runs/keys/validation.csv \
      --batch-size 512 --threads 1 "$@"
  }
  predict -o "$fit/mean.csv"
  predict --top-k 1 -o "$fit/top.csv"
  predict --member 1 -o "$fit/member.csv"
done
```

Use two target directories. The only production difference is
`src/predict/shared/serial.rs`. Check both source hashes against
`serial_sha256` in the build record. The common manifest covers
213 files: all other `src` files, `Cargo.toml`, `Cargo.lock`,
`build.rs`, the protocol and three worker sources. It uses SHA-256,
two spaces, the relative path and LF, ordered by path components.

```sh
build_keys() {
  cargo build --manifest-path "$tree/Cargo.toml" --target-dir "runs/keys-$1" \
    --locked --release --no-default-features --example shared_categories_alloc
}
build_keys dense
cp src/predict/shared/serial.rs "$tree/src/predict/shared/serial.rs"
build_keys active
for side in dense active; do
  for b in 128 256 4096; do
    "runs/keys-$side/release/examples/shared_categories_alloc" runs/keys "$b" --verify-only
  done
done
cargo xtask shared-categories --models runs/keys \
  --previous runs/keys-dense/release/examples/shared_categories_alloc \
  --current runs/keys-active/release/examples/shared_categories_alloc
```

`--verify-only` checks every route without counting allocations.
Compare the two `content_sha256` values for each fit and the validation
and CSV digests before measuring. A fresh fit on another CPU can differ
in its last digits. Use `cargo xtask shared-categories --archive
runs/shared-categories.YOUR_ID --json` with the directory printed by
the collector to inspect a local result.

## Shared prediction speed

[Timing protocol](shared-speed-protocol.md) ·
[Common worker](../examples/shared_calls.rs) ·
[Collector and replay](../xtask/src/compare/paired/ensemble/speed.rs) ·
[Hosted workflow](../.github/workflows/shared-speed.yml) ·
[Interactive comparison](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/shared-speed.html)

**9 of 55** workloads qualified. All scored a single row: two on
Airfoil, seven on Spambase. None of the 23 batches of up to 32
qualified. All 55 pairs of SDK routes matched the expected class IDs
and score bits. All process peaks were available and every paired
increase was below 1 MiB.

```sh
cargo xtask shared-speed --archive
cargo xtask shared-speed --archive --json > speed.json
```

**Primary: Spambase, Scaled, full answer, Dense 1.** In each process
the 425 prepared messages ran 64 times, one per call. We keep the
side medians and the median of the six within-round differences.

| Measure | Before | Reuse | Paired Δ | Reuse better |
| --- | ---: | ---: | ---: | ---: |
| Warm µs/call ↓ | 3.3943 | 3.1014 | −0.2894 | 6/6 |
| Calls/s ↑ = rows/s ↑ | 294,612.6 | 322,434.5 | +27,522.0 | 6/6 |
| p50 µs ↓ | 3.3980 | 3.0895 | −0.3085 | 6/6 |
| p95 µs ↓ | 3.4640 | 3.2110 | −0.2520 | 6/6 |
| p99 µs ↓ | 3.6570 | 3.3440 | −0.3230 | 6/6 |
| Load and prep ms ↓ | 1.0584 | 1.0672 | +0.0120 | 1/6 |
| First call µs ↓ | 15.9665 | 14.8340 | −0.9695 | 5/6 |
| Process wall ms ↓ | 100.6870 | 92.7354 | −8.0130 | 6/6 |
| Exit peak MiB ↓ | 17.260 | 17.223 | −0.086 | 3/6 |

The primary missed the **10%** paired warm reduction (**8.53%**).
It met the other thresholds: ≥5 warm wins, p99 increase ≤5%
(−8.83%) and complete paired peak increase ≤1 MiB (−88 KiB).
The [decisions](../design/shared-speed-decisions.md) and
[all ten measures](../design/shared-speed-costs.md) include every
miss. Three shortlists crossed the regression limits:

| Dataset · output · request | Warm Δ ↓ | p99 Δ ↓ | Peak Δ MiB ↓ |
| --- | ---: | ---: | ---: |
| Spambase · Scaled top 1 · Rows 32 | **+27.73%** | +2.87% | −0.125 |
| Spambase · Raw top 1 · Rows 32 | +1.32% | **+6.20%** | +0.148 |
| Digits · Raw top 3 · Rows 1 | −1.22% | **+5.20%** | +0.336 |

The first row includes three slow Reuse rounds, 1, 3 and 4. Warm calls
and percentiles used separate processes, so a slow outer-clock round
need not recur on the individual clock. The build guard rejected **zero**
attempts. We retained all **770** first pairs: 220 warm-up processes
and 1,320 measured processes, **9,871,872 calls and 22,960,128 rows
per clock** across the two builds. There were no zero ticks.

### Hosted inputs and evidence

The [first run, attempt 1](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/50124048936)
used collector `d844380a406ffdb98ddb23ea65f37a8326963ad4`,
Ubuntu 24.04 x86-64, Xeon Platinum 8573C, Rust 1.100.1, one thread.
The [two library revisions](results/shared-speed/sources.txt) are the
same ones as in the allocation study. We fitted three members together
once per dataset with seed 42 and used the same files for both builds.
The [original recipes and CC BY 4.0 sources](shared-scratch-protocol.md#same-models-same-inputs)
specify the training splits. On Spambase and Digits we used the
[fixed validation partition](shared-temperature-protocol.md#four-disjoint-roles)
to keep selection and temperature fitting separate. Only selection
rows went into the inference loops. No test rows or quality claims.

| Dataset | Train | Selection | Fit T | Best / trained epochs | T |
| --- | ---: | ---: | ---: | ---: | ---: |
| Airfoil | 887 | 307 | — | 147 / 172 | — |
| Spambase | 2,871 | 425 | 450 | 17 / 22 | 1.1399123332132879 |
| Digits | 3,054 | 364 | 405 | 18 / 24 | 0.9602210613637236 |

The selected epochs matched the Apple fits. Model content hashes and
the last digits of the temperatures differed. Compare times within
this hosted run only. Check `fixtures.models` in the JSON for content
and fitted matrix hashes. [File digests](results/shared-speed/inputs.sha256)
cover the original SafeTensors bytes, which include metadata.

The [self-contained timing archive](results/shared-speed.json.gz)
includes the training histories, calibration exports, nine exact CLI
CSVs, 110 untimed SDK probes, all attempts and exact nanosecond bins.
Replay uses the bundled training and validation CSVs to reconstruct the
inputs. It checks the [host](results/shared-speed/host.txt),
[common files](results/shared-speed/common.sha256),
[executable manifest](results/shared-speed/workers.sha256), verification
record and byte-for-byte hosted report. No training or model files needed.

| SHA-256 | Digest |
| --- | --- |
| Original artifact ZIP · `17150043681` | `705a7a13913950388853a1c9f1ea3cf453ad7d54c4f8f42cd276b781e7e1f4de` |
| `shared-speed.json.gz` | `261b60ef886d48b50e524248ce9ed436a6fa02d1c3b08b10d75df458a56ca7f4` |
| `verification.json` | `8867b1bfc0bb343882cfa7c309a7fc5f1734c0d0ccd47ed90c858c19e137323e` |
| `speed.json` · UTF-8, LF | `9892e38bb0af94d82eb7ce837400cc5830e3db484b6a358232f78156e781527b` |

### Check both builds before timing

Use the two detached worktrees and `runs/shared-inputs` from
[the allocation example](#compare-two-builds-on-your-machine).
The current `shared-fixtures` command also saves `fits.json.gz` with
the epoch histories, calibration predictions and sidecars. Pass its
**root directory**, one level above `42/`, to `shared-speed`.

```sh
for side in before reuse; do
  cp examples/shared_calls.rs "../scratch-$side/examples/"
  cargo build --manifest-path "../scratch-$side/Cargo.toml" \
    --target-dir "runs/timing-$side" --locked --release \
    --no-default-features --example shared_calls
done
cargo xtask shared-speed --verify-only --models runs/shared-inputs \
  --cli target/release/tabrivet \
  --previous runs/timing-before/release/examples/shared_calls \
  --current runs/timing-reuse/release/examples/shared_calls
```

This writes nine reference CSVs to `runs/shared-inputs/check/references/`
and the results of 110 verification processes to `check/verification.json`.
Each build checks every request, including the last partial batch.
Shortlists use the Raw order and keep full-distribution probabilities.
Check that `workers` contains the SHA-256 of each executable in the
order Before, Reuse.

For a complete collection, run the same command without `--verify-only`
on a quiet 64-bit Unix host. It writes the references, verification
record, 55 attempt logs and `shared-speed.json.gz` directly under
`runs/shared-inputs/`. Keep the entire directory. To verify it later:

```sh
cargo xtask shared-speed --archive runs/shared-inputs --json > speed.json
```

`workloads[decision.primary]` selects the Scaled Spambase Dense 1
comparison. In each workload, `metrics.warm_ns` ↓ and
`metrics.rows_per_second` ↑ come from the outer clock.
`metrics.p99_ns` ↓ uses a separate process for individual call times.
`metrics.peak_mib` ↓ covers the outer process through exit, including
verification. It is null if any measured peak is unavailable; see
`metrics.peak_bytes` for the individual readings.

## Fixed-width residual blocks

[Interactive comparison](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/residual-speed.html#compare-the-two-builds)
· [Frozen plan](residual-speed-protocol.md)
· [One-file change](native/residual48.patch)
· [Archive](results/residual-speed.json.gz)
· [Build receipt](results/residual-speed/build.json)

```sh
cargo xtask residual-speed --archive
cargo xtask residual-speed --archive --json > residual.json
```

The first command checks the published collection offline. The second
also emits all six pairs for each measure. `workloads[decision.primary]`
is the calibrated Spambase top-one call with up to 32 raw rows. Inspect
`decision.affected_qualified` and `decision.adopt` separately: the
Airfoil and Digits controls can veto adoption but cannot add to the
number of qualifying Spambase requests.

**Decision: keep Generic.** Fixed won 137 of the 144 measured warm
pairs on Spambase. All 24 paired warm times fell, but only **5/24**
qualified against the required 12. The primary missed its 10% target
and one request exceeded the 5% p99 limit. The controls raised no
flags. All 312 measured outer processes reported peaks and every
paired peak increase was below 1 MiB.

| Request | Warm µs ↓ | Wins ↑ | Paired warm Δ ↓ | p99 µs ↓ | Paired p99 Δ ↓ | Peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Spambase · Scaled top 1 · Rows 32** | **70.3130 → 63.2062** | **6/6** | **−9.90%** | **95.6700 → 87.0365** | **−10.24%** | **17.672 → 17.746** |
| Spambase · Scaled top 1 · CSR 1 | 2.2103 → 2.0012 | 6/6 | −9.43% | 2.4315 → 3.5970 | +24.26% | 17.818 → 17.631 |
| Spambase · Scaled top 1 · CSR 32 | 71.9313 → 64.5346 | 5/6 | −10.13% | 83.2380 → 75.8145 | −8.50% | 17.719 → 17.576 |
| Airfoil · Dense 1 · control | 1.6772 → 1.6619 | 3/6 | +0.01% | 1.6990 → 1.6740 | −0.68% | 17.588 → 17.707 |
| Digits · Scaled top 3 · Rows 32 · control | 319.5786 → 342.7652 | 3/6 | +0.40% | 396.8875 → 396.2420 | −3.73% | 17.727 → 17.574 |

Each arrow compares side medians, Generic → Fixed. For Δ, take the
median of the six within-round differences, then divide by the Generic
median. The primary saved 6.9638 µs per call, short of 7.0313 µs.
Median paired peak fell 28 KiB. Fixed took 62.901–63.583 µs per warm
call and 76.741–91.571 µs at p99. [All decisions](../design/residual-speed-decisions.md)
· [Rates, latency and RAM](../design/residual-speed-costs.md)
· [All 55 heap checks](../design/residual-speed-heap.md).

### What did the builds score?

We fitted three shared members per dataset once, using seed 42 and
the [same UCI files and split rules](shared-speed-protocol.md#same-fitted-inputs-and-answers).
Preprocessing used the training rows. We timed the selection rows,
preserving the final nine messages and twelve digits. The checks below
describe selection, not held-out performance. RMSE ↓ is in dB; lower
is better. A higher hit count ↑ is better.

| Model | Train / selection / calibration | Selected epoch | Fit wall s ↓ | Fit peak MiB ↓ | Both builds |
| --- | ---: | ---: | ---: | ---: | --- |
| Airfoil · width 32 | 887 / 307 / — | 147 | 0.867 | 17.715 | 2.42274 RMSE ↓ |
| Spambase · width 48 | 2,871 / 425 / 450 | 17 | 0.451 | 17.488 | 404/425 top 1 ↑ |
| Digits · width 96 | 3,054 / 364 / 405 | 18 | 0.667 | 17.586 | 357/364 top 1, 364/364 top 3 ↑ |

The clocks used the [same five pinned executables](results/residual-speed/workers.sha256)
throughout: one CLI for fixtures and exports, two inference timers,
two separate allocation probes. The primary used 17,000 heap bytes
in 439 allocations per 425 messages on both builds. Each build scored
21,085 rows across 12,564 calls in the allocation checks. The timers
used one CPU thread. Warm calls include encoding for raw inputs, scoring,
return and drop. Percentiles use separate processes. Wall and peak
include setup and verification through process exit.

### Where are the measurements?

[Run 50572969967](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/50572969967),
attempt 1, [Ubuntu 24.04 · Intel Xeon 6973P-C](results/residual-speed/host.txt),
Rust 1.100.1. All 364 pairs passed the guard on the first attempt:
104 warm-up and 624 measured processes. Each clock covered 5,038,848
measured calls and 11,892,480 rows across both sides. The archive
contains every attempt, exact histograms, heap probes, fits and nine
reference CSVs. Offline replay checks the [inputs](results/residual-speed/inputs.sha256),
[source identities](results/residual-speed/sources.txt), worker IDs
and hosted report. Independent Python replay agreed on all 26 decisions.

| SHA-256 | Digest |
| --- | --- |
| Original artifact ZIP · `17344169582` | `736eb3d31325ffd1273784b40836abc24c2ef830d71496efb441034d8e31d3e4` |
| `residual-speed.json.gz` | `25bd0ade51616fdc099553e015daeb1cb8879eb59fb2309b16e6070c77694aec` |
| `verification.json` | `c27f8619ad49852437007d608c54cc379912683223d70c16909fc5c36c0da30b` |
| `residual.json` · UTF-8, LF | `46e9222cdc7e929dc976ad84a5e9472be7591782665510d37516e27c5deec271` |

### Repeat the projection check

Use the [collector revision](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/6a95b5a5a0d169a89905690ee755d73fce2ece52)
with Rust 1.100.1 and new directories. The [workflow](../.github/workflows/residual-speed.yml)
also checks the two source trees and runs the release arithmetic and
SDK tests against both versions. The CLI fits the models once.

```sh
base=3c555fa61e269db79ebb6587a279885c1e3da2ef
git worktree add --detach ../generic "$base"
git worktree add --detach ../fixed "$base"
git -C ../fixed apply --index "$PWD/benchmarks/native/residual48.patch"
for side in generic fixed; do
  cargo build --manifest-path "../$side/Cargo.toml" \
    --target-dir "runs/$side" --locked --release --no-default-features \
    --example shared_calls --example shared_alloc
done
cargo xtask shared-fixtures runs/projection
cargo xtask residual-speed --verify-only --models runs/projection \
  --cli target/release/tabrivet \
  --previous runs/generic/release/examples/shared_calls \
  --current runs/fixed/release/examples/shared_calls
```

Check `runs/projection/check/verification.json` for the 55 untimed
SDK pairs and six allocator probes. The two builds must reproduce the
same nine CLI exports, including all probabilities and shortlist ranks.
Keep `shared_alloc` beside each `shared_calls` executable.

For a separate local measurement on a quiet 64-bit Unix host, omit
`--verify-only` from the last command. Keep the entire `runs/projection`
directory. Use `cargo xtask residual-speed --archive runs/projection
--json` to recheck the models, CSVs, verification record and all 26
attempt logs. Compare only within a collection.

## Ranked digit exports

The [Digits explorer](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/ensemble-review.html#shortlist-three-digits)
uses the three **independent** TabRivet fits in the [shared study](results/native-shared-ensemble.json).
Use the [Digit recipe and split](../examples/README.md#handwritten-digits)
and [seed order](../examples/ensemble.yaml) 42, 7, 123. We used the
original 769 validation images once, in file order. The weights were
selected on validation. This is an output-size comparison on those images.

| Export | Correct in list ↑ | CSV bytes ↓ |
| --- | ---: | ---: |
| One prediction and all ten probabilities | 759 first choices | 167,543 |
| Top 2 ID/probability pairs | 767 | 34,410 |
| Top 3 pairs | 768 | 52,743 |
| Top 5 pairs | 769 | 89,304 |
| Top 10 pairs | 769 | 181,556 |

The [Rust reconstruction](../xtask/src/compare/charts/ensemble_csv.rs)
uses [archived probabilities](results/shared-ensemble.csv.gz), verifies
the `f64` means and sorts descending, smaller class IDs first on ties.
`cargo xtask charts` checks the SHA-256 of all ten CSVs concatenated in
increasing `k` order against the inference-only CLI:
`76518069607c660d434241c5a6057b54cb60ddd8bbf7b534142e52b456088cd6`.
This includes one header per file, LF endings and unrounded probabilities.
The [table](../design/digit-shortlist.md) covers all ten lengths.

To repeat with your own three models, follow the [training commands](../docs/ensemble-review.md#try-a-second-guess)
and run the export for `--top-k 1` through `--top-k 10`, choosing a fresh
file each time. Omit `--top-k` for the complete distribution in class
order. Compare `member_sha256` first: different weights can change both
hits and file sizes. The full export here has SHA-256
`2927d80f3afa32ca4a75c770a4342fd734649c7ba5ff9d69c4600124fbf39ab8`.
Output bytes measure file space. The process and allocation results
below predate ranked class exports.

## Class shortlist sessions

[Frozen protocol and answer hashes](class-session-protocol.md) ·
[Eight process records](results/class-session.json.gz) ·
[Build and collection](results/class-session-build.json) ·
[Try the requests](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/class-session.html)

When you can consume one answer at a time, how much does borrowing
the list save? In one inference-only build, compare `top_classes` and
the owned batch methods with the [session SDK](../src/predict/shortlist/session.rs).
Replay the first valid collection offline, without fitting any models:

```sh
cargo xtask class-session --archive
cargo xtask class-session --archive --json > classes.json
```

| Primary: MSNBC Mean, three suggestions for each of 37,053 readers | Owned | Session with setup | Reduction |
| --- | ---: | ---: | ---: |
| Cumulative allocated bytes ↓ | 40,017,240 | 876 | 99.99781% |
| Heap requests ↓ | 407,583 | 9 | 99.99779% |

For a direct call, Owned requested **1,080 bytes** per reader. That
includes 412 bytes for 103 encoded channels, 204 for three sets of
logits, 136 to sum 17 probabilities, 256 for probability scratch and
72 for the list and its vector header. Eight allocations plus three
resizes (4 → 8 → 16 → 32 probabilities) make **11 requests**. Session
stored only the active category IDs and reused its buffers across rows.

The [80 comparisons](../design/class-allocations.md) cover Direct 1 and
Rows, Dense and CSR up to 1, 32 and 512. Solo uses seed 42. Mean uses
all three independent classifiers. Scaled uses a three-member shared
network and a separate temperature. The [recipes, CC BY 4.0 sources,
sizes and splits](class-session-protocol.md#eight-fixtures) are fixed.
In particular, Scaled uses different rows from Solo and Mean.

Each API and pass covered **320,544 calls**, **781,830 lists** and
**2,301,990** exact class ID and probability pairs. Both counts fell
in **80/80** comparisons after charging one construction per warmed
pass. All 160 first and warmed session traversals made **zero** heap
requests after setup. This met the primary 95% thresholds and the
no-increase rule. The study measured allocations, not speed.

![Requests for 425 Scaled Spambase predictions. Direct: 425 to seven. Dense 32: 439 to seven. Dense 512: 426 to seven. Lower is better.](../docs/assets/benchmark-class-requests.svg)
![Cumulative bytes on the same messages. Direct: 6,800 to 900. Both dense batches: 17,000 to 900. Lower is better.](../docs/assets/benchmark-class-bytes.svg)

The [worker](native/class_alloc.rs) used Rust 1.100.1, Apple M5 Pro,
macOS 26.4.1, one thread and `stats_alloc` 0.1.10. We ran an answer
check, then retained the first collection with no failed attempts.
Cold means the first measured pass after preparing the references.
Both passes included a nonallocating consumer and dropping owned
results. Dense and CSR started with prepared matrices. The totals
include positive reallocation growth and count resizes as requests.

Session capacity was **724–1,632 heap bytes** plus 280 inline bytes.
Peak RSS was **4.80–87.52 MiB** across eight processes. Each reading
covers preparation, models, references and **both APIs** through the
last case, before report serialization. It cannot measure the change
in peak RAM from switching APIs. Missing peaks stay null.

![Reusable heap bytes for each model and dataset. The smallest was 724 bytes on MSNBC Solo.](../docs/assets/benchmark-class-buffers.svg)
![Process peaks with both APIs. MSNBC Mean had the highest reading at 87.52 MiB.](../docs/assets/benchmark-class-peak.svg)

### Which three sections?

The APIs agree. Changing the **model** changes the suggestions. Replay
all six [archived streams](results/suffix.jsonl.gz) from the [click
history study](#click-history). Predict the sixth request from five
observed sections and their counts. Compare the same 37,053 validation
visitors, once each, without refitting. The three XGBoost 3.4.1 streams
are identical; use seed 42 with its original float32 rounding.

| Validation | Top 1 hits ↑ | Top 3 hits ↑ | Log loss ↓ | Brier ↓ |
| --- | ---: | ---: | ---: | ---: |
| Solo | 25,432 | 32,333 | 1.099993 | 0.451697 |
| Mean | 25,472 | 32,322 | 1.093984 | 0.450216 |
| XGBoost | 25,582 | 32,385 | 1.088527 | 0.447300 |

Mean fixed **211** top-three misses but lost **222** hits against
Solo. Six fixes cancelled six losses on stays. All 11 net losses came
from switches. Mean added a section outside every member top three
for **173 readers**: 111 stays and 62 switches. Five of these new
suggestions were correct, all on switches. [See the first examples](../design/section-examples.md),
[all group scores](../design/section-quality.md) and
[paired changes](../design/section-pairs.md). These are validation
scores after selecting epochs, separate from held-out evaluation.

In `classes.json`, `cases` pairs are `[Owned, Session]`. `inputs`
holds setup counts, model and answer digests and fixture-level peaks.
`validation.scores` is in Solo, Mean, XGBoost order; groups and
`validation.outside` are All, Stay, Switch. Hit, fix (`helped`) and
loss (`hurt`) arrays use cutoffs 1 and 3. The [replay](../xtask/src/compare/suffix/shortlists.rs)
checks both the full and ranked MSNBC CSV hashes from before the SDK
change. The [allocation verifier](../xtask/src/compare/class_session.rs)
checks archive and build hashes, request order, setup, both passes,
release and the [published buffer layouts](../xtask/src/compare/class_session/layout.rs).

### Collect on another machine

Use a fresh directory on a 64-bit host. `shared-fixtures` also fits
Airfoil, which this worker skips. The independent grid fits one recipe
per dataset with seeds 42, 7, 123 in order.

```sh
cargo tabrivet tune examples/spam/classifier.yaml --grid examples/ensemble.yaml --run runs/classes/spam
cargo tabrivet tune examples/digits/classifier.yaml --grid examples/ensemble.yaml --run runs/classes/digits
cargo tabrivet tune examples/msnbc/next.yaml --grid examples/ensemble.yaml --run runs/classes/msnbc
cargo xtask shared-fixtures runs/classes/scaled
cargo build --locked --release --no-default-features --example class_alloc
cargo xtask class-session --models runs/classes --worker target/release/examples/class_alloc
cargo xtask class-session --archive runs/class-session.YOUR_ID --json
```

Replace the last path with the directory the collector prints. Add
`--pinned` to the collection command to require the original model
content, temperature and CSV hashes. Other builds can produce different
fits. Each process still compares both APIs against a complete reference
from the same local models. Local archive replay reports allocations
only; the published replay also reads the historical validation scores.

## Class shortlist latency

[Frozen timing protocol](class-speed-protocol.md) ·
[Hosted workflow](../.github/workflows/class-speed.yml) ·
[Rust worker](../examples/class_calls.rs) ·
[Collector and replay](../xtask/src/compare/paired/ensemble/class_speed.rs) ·
[Compare every round](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/class-speed.html#time-the-same-list)

How long does a caller wait for the same list? **Owned** returns a
fresh list. **Session** lends a list until the next request. Both
callers consume every suggestion immediately. Measure warm time per
call ↓, p99 ↓, rows/s ↑ and peak RAM through exit ↓ separately from
the [allocation counts](#class-shortlist-sessions). The primary
comparison is one MSNBC reader, three networks and three suggestions.

```sh
cargo xtask class-speed --archive
cargo xtask class-speed --archive --json > class-speed.json
```

**MSNBC Mean · Direct 1 passed.** Session won all six warm pairs. Its
median setup took **1.538 µs** for **876 bytes** of reusable heap
capacity. The first call took **18.985 µs** after setup, versus
**24.5255 µs** with Owned. Warm medians exclude both costs.

| Request | Warm µs ↓ · Owned → Session | Paired Δ ↓ | p99 µs ↓ · Owned → Session | Paired Δ ↓ | Peak MiB ↓ · Owned → Session |
| --- | ---: | ---: | ---: | ---: | ---: |
| MSNBC Mean · Direct 1 | 3.4213 → 2.6588 | −22.18% | 3.8270 → 2.9450 | −23.16% | 17.363 → 16.934 |
| MSNBC Mean · Rows 512 | 1,521.1061 → 1,343.4345 | −11.72% | 1,596.0215 → 1,420.3130 | −11.08% | 16.910 → 16.943 |
| MSNBC Mean · CSR 512 | 1,253.1213 → 1,214.9802 | −3.04% | 1,320.4870 → 1,290.2010 | −1.81% | 17.379 → 17.428 |
| Spambase Solo · Dense 512 | 436.3034 → 426.9093 | −2.18% | 524.1995 → 592.9535 | +13.12% | 17.088 → 17.252 |

The [rule set before measurement](class-speed-protocol.md#decision)
passed for **20/32** one-row workloads, **5/24** with up to 32 rows
and **2/24** with up to 512. The last line above is the only p99 rise
over 5%. Ten warm times rose, none by more than 1.93%. No peak was
missing or rose by more than 1 MiB in pairs. Primary paired peak fell
**450 KiB**. Compare medians of within-round differences, divided by
the Owned median for percentages. See [all 80 decisions](../design/class-speed-decisions.md)
and [all 11 measures](../design/class-speed-costs.md).

### What the archive verifies

[Run 50148444307](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/50148444307)
used one Ubuntu 24.04 runner, AMD EPYC 7763, Rust 1.100.1 and one CPU
thread per prediction process. The [build receipt](results/class-speed/build.json)
identifies attempt 1, its original GitHub artifact, workflow, input
and binary manifests and exact report digest. The [timing archive](results/class-speed.json.gz)
includes all 160 verification outputs, the selection and training
records, 16 reference CSVs and 80 ledgers. The guard accepted all
1,120 pairs without waits or retries: 320 excluded warm-up and 1,920
measured processes. Each clock covered **10,442,880 calls** and
**90,735,984 rows** across both APIs. No zero ticks were recorded.

| Fixture | Validation rows | Epochs · seeds 42, 7, 123 | Scaled selection rows | Scaled epoch · seed 42 | Temperature |
| --- | ---: | --- | ---: | ---: | ---: |
| Spambase | 875 | 11, 12, 13 | 425 | 17 | 1.139912 |
| Digits | 769 | 8, 14, 9 | 364 | 18 | 0.960221 |
| MSNBC | 37,053 | 16, 16, 15 | — | — | — |

The [protocol](class-speed-protocol.md#freeze-the-library-and-data)
links dataset sources, extraction, splits, calibration roles and model
settings. **Solo** uses the first seed. The exported answers cover
78,183 rows and 230,199 ranked scores across eight fixtures. Replay
restores 12 [member CSVs](results/class-speed/members.json.gz) from
first-seen lines and row indices, checks the original byte digests
and recomputes the ordered `f64` means. Repeated rows keep their original
positions. Separate checks verify the scaled outputs. Every timed
process must match its verified worker, model, fitted inputs and list.

### Verify the answers without timing

On a 64-bit host, start with a fresh directory. Fit all eleven
networks once. The last two share parameters across members and use a
separate calibration file. `--classifiers-only` skips Airfoil.

```sh
cargo build --locked --release --bin tabrivet
cargo build --locked --release --no-default-features --example class_calls
target/release/tabrivet tune examples/spam/classifier.yaml --grid examples/ensemble.yaml --run runs/classes/spam
target/release/tabrivet tune examples/digits/classifier.yaml --grid examples/ensemble.yaml --run runs/classes/digits
target/release/tabrivet tune examples/msnbc/next.yaml --grid examples/ensemble.yaml --run runs/classes/msnbc
cargo xtask shared-fixtures runs/classes/scaled --classifiers-only
cargo xtask class-speed --models runs/classes --cli target/release/tabrivet \
  --worker target/release/examples/class_calls --verify-only
```

Inspect `runs/classes/check/verification.json`. Its 80 pairs are
`[Owned, Session]` in [request order](class-speed-protocol.md#80-matched-requests).
The 16 CSVs in `check/references/` let you compare the ranked and full
answers. For example, compare `msnbc-mean-top.csv` with
`msnbc-mean.csv`. Each ranked probability keeps its original value.
The other 14 sections still carry probability, so the three shown
values can sum to less than one.

### Collect and replay a local comparison

Use the same models and binaries. Finish other builds first. On
64-bit Unix with `ps`, omit `--verify-only` to repeat verification
and start the two clocks. The collector writes directly under
`runs/classes/`, refuses to reuse an attempt directory and keeps the
last, possibly short, batch. Keep the whole directory for replay.

```sh
target/debug/xtask class-speed --models runs/classes --cli target/release/tabrivet \
  --worker target/release/examples/class_calls
target/debug/xtask class-speed --archive runs/classes --json > local-speed.json
```

Each call measures the whole request. For comparisons across batch
sizes, use `metrics.rows_per_second`. For latency, compare the same
batch size and input route. `session_setup_ns` is paid once and has no
Owned equivalent. The first call includes delivery to caller storage.
Process wall time and exit peak include loading and verification.
Compare paired differences **within** a run. Each attempt retains
the model, fitted input and ranked CSV hashes from each worker.

After both clocks finish, the hosted workflow exports the other two
seeds and the three members of each shared model to `members/`. These
12 extra files let you recompute the means independently. Use the full
Solo export for seed 42. For Scaled, average the three raw members
before applying the temperature.

## Retained class lists

[Frozen plan and mapping hashes](row-groups-protocol.md) ·
[Three process records](results/row-groups.json.gz) ·
[Build receipt](results/row-groups-build.json) ·
[All 18 comparisons](../design/row-groups.md) ·
[Change the batch size](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/row-groups.html#compare-the-batches)

Suppose every answer in a batch must stay available for random access.
**All rows** scores and keeps one vector per row. **Grouped** scores
distinct fitted rows, keeps the first-occurrence and inverse indices,
then lends each result in original order. If every input differs, it
drops both arrays and scores the original matrix. Both methods use
the same resident ensemble. A [session](#class-shortlist-sessions)
serves a different consumer who can release each answer immediately.

```sh
cargo xtask row-groups --archive
cargo xtask row-groups --archive --json > row-groups.json
```

**Only whole-file MSNBC CSR met the storage rule.** The rule requires
exact lists and maps everywhere and at least 50% lower warmed values
on each of three measures. On the primary comparison:

| Measure | All rows | Grouped | Reduction |
| --- | ---: | ---: | ---: |
| Largest retained answer heap ↓ | 2,667,816 B | 936,584 B | 64.89% |
| Cumulative allocated bytes ↓ | 15,266,860 | 5,092,096 | 66.65% |
| Allocations + resizes ↓ | 37,068 | 8,026 | 78.35% |

Group lookup, both arrays, matrix selection, scoring, consumption and
release count. In this build, **5,092,096** comprises 3,297,848 bytes
for scoring and results, 360,440 for indices, 793,640 for successive
hash tables and 640,168 for the selected CSR matrix. Only the lists
(576,144 bytes) and indices survive to the final drop. Dense copies
3,296,824 bytes instead. Its **7,748,752** total exceeds half the
baseline by **115,322** bytes.

At 32 rows, the largest MSNBC answer grew **2,304 → 2,736 bytes**.
At 512, the largest answer shrank **36,864 → 30,976 bytes** while
allocated bytes rose **37.31%** on Dense and fell **11.70%** on CSR.
Every Spambase case retained more memory. On Digits every batch fell
back. Checking for duplicates in one batch added 37,912 bytes and
three requests without reducing the 55,368 bytes of answers.

### Data and collection

Use the [Mean fixtures, extraction links and exact identities](class-session-protocol.md#eight-fixtures)
from UCI (CC BY 4.0), including all nine original models in seed order
42, 7, 123. Train profiles are shared within each ensemble. No refitting,
new selection or test rows. Hits are validation counts, with higher better.

| Data | Train | Validation | Channels / active | k | Hits ↑ | Peak RSS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Spambase](../examples/README.md#spambase) | 2,871 | 875 | 114 / 57 | 1 | 832 | 6.58 MiB |
| [Digits](../examples/README.md#handwritten-digits) | 3,054 | 769 | 128 / 62 | 3 | 768 | 6.66 MiB |
| [MSNBC](../examples/README.md#predict-the-next-news-section) | 172,530 | 37,053 | 103 / 9 | 3 | 32,322 | 93.36 MiB |

20 December 2026 UTC, Apple M5 Pro, macOS 26.4.1, 64 GiB, Rust
1.100.1, release inference only, `stats_alloc` 0.1.10, one Rayon
thread. One verification-only rehearsal, then the first complete
collection with no retries. Each dataset ran in one fresh process.
Peak RSS covers setup, references, both prepared inputs and **both**
methods through the last traversal, before JSON formatting. Unavailable
counters stay null. These peaks do not measure per-method differences.
The worker records no latency.

At each cap (32, 512, whole file), run Dense then CSR. Within each
format run All rows then Grouped. Each method gets a first and a warmed
pass. **72 traversals, 10,328 batch calls, 928,728 lists delivered,
734,168 ensemble rows scored.** The two passes matched on every batch.
Inputs and reference generation precede the counters. Logical scorer
bytes include the leading offset in every CSR batch. The caller’s
matrix, weights, stack and allocator overhead are outside retained heap.

### Replay and reproduce

The [worker](../examples/row_groups_alloc.rs) checks the full and ranked
CSV digests, all class IDs and probability bits, identical mappings,
CSR nonzeros and row reconstruction. It checks a quiet consumer, runs
allocator controls and verifies balanced frees on every call. The
archive keeps one reference list per whole-file key and all batch
counters. The [offline replay](../xtask/src/compare/class_session/groups.rs)
verifies the receipt and archive, rebuilds first occurrences independently
from the validation files, checks all nine map hashes and reconstructs
the complete ranked CSVs. It also [recomputes every published allocation](../xtask/src/compare/class_session/groups/costs.rs)
for this compiler and target. A separate Python audit matched all calls
against counts derived before collection.

In `row-groups.json`, `cases[].first` and `cases[].warm` hold pairs
`[All rows, Grouped]`. `tail` gives original and distinct rows in the
last call. `grouping.affected` counts every row in mixed-label groups.
For whole-file MSNBC, 1,954 such groups cover 29,672 readers. Replacing
each label with the first one would change **12,731** outcomes and
misreport **30,873** hits. All methods actually found **32,322**.

For new data or locally fitted models, use the [runnable example](../examples/class_groups.rs).
To collect the exact study, use the original three independent
[tune directories](#collect-on-another-machine) under `runs/classes`.
The collector always requires the original model content and CSV
hashes. Fits from other builds can differ. Replay the published archive
without these models using the commands above.

```sh
cargo build --locked --release --no-default-features --example row_groups_alloc
cargo xtask row-groups --models runs/classes --worker target/release/examples/row_groups_alloc
cargo xtask row-groups --archive runs/row-groups.YOUR_ID --json
```

Use the directory printed by the collector in the last command.

## Classifier CSV buffers

[Frozen protocol](ensemble-csv-protocol.md) ·
[32 allocation probes and 224 CLI processes](results/ensemble-csv.json.gz) ·
[Rust collector and replay](../xtask/src/compare/paired/ensemble/shared/csv_costs.rs) ·
[Compare each pair](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/ensemble-review.html#compare-the-same-round)

**Keep the reusable buffers.** In the primary Digits summary, heap
requests ↓ fell **99.26%** and allocated bytes ↓ fell **64.17%**.
Peak RAM ↓ fell by a median **160 KiB** within pairs. There was no
qualifying speedup. All 16 workloads passed the allocation and output
checks, including the two controls on each dataset.

```sh
cargo xtask ensemble-csv --archive
cargo xtask ensemble-csv --archive --json > ensemble-csv.json
```

These commands need no trained models. Replay rebuilds the input jobs
from the [shared study](results/native-shared-ensemble.json) and
[prediction archive](results/shared-ensemble.csv.gz). In the JSON,
compare `primary.requests`, `primary.allocated_bytes` and
`primary.peak_bytes.pairs`. The first two count traffic over a whole
call. The last measures the maximum resident memory through exit.

### Same inputs and arithmetic

Use UCI [Spambase](https://doi.org/10.24432/C53G6X) and
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)
(CC BY 4.0). See [extraction and credit](../examples/README.md) and
[feature transforms, splits and training settings](shared-ensemble.md#what-each-model-sees).
Keep the three fitted networks in seed order **42, 7, 123**. Average
each class probability in `f64` in that order, dividing once. Use
the probabilities directly and floor only the true-class probability
at `1e-15` for log loss. With one member the winning class still
follows its logits, even when two decoded probabilities are equal.

| Dataset | Train / validation / test | Columns → classes | One file / repeated file |
| --- | ---: | ---: | ---: |
| Spambase | 2,871 / 875 / 855 | 57 → 2 | 875 / 28,000 |
| Digits | 3,054 / 769 / 1,797 | 64 → 10 | 769 / 24,608 |

For costs use **validation only**, one caller, batch size 512.
Compare the ordinary summary, then prediction export, for three
resident models on one and 32 copies. Repeat on one copy with
three streamed models and with just seed 42 loaded through `Ensemble`.
Keep the original row order and one header. Repetition changes file
size and the number of batches, never the evidence about quality.

**Before** decoded one owned vector per row and member. **Reuse**
borrows each output row from [batch storage](../src/predict/ensemble/classification.rs).
One scratch vector decodes each member. For multiple models, the
accumulator uses `8 × batch size × classes` bytes. At 512 rows that
is 8 KiB for Spambase and 40 KiB for Digits, additional to the network,
encoded rows, logits and any report state.

### Allocations, time and RAM

On 17 December 2026 (Sydney), we used an Apple M5 Pro, 18 CPUs,
64 GiB RAM, macOS 26.4.1 and Rust 1.100.1. The [allocation probe](native/ensemble_csv_alloc.rs)
loads the models and warms once. Count one whole CSV call, including
parsing, streamed reloads and atomic export. Exclude output checks
and deletion. Each probe checks the allocator with quiet and allocating
controls, and requires balanced allocations and frees and balanced
bytes. Heap requests count allocations plus reallocations.

| Three resident fits, 32 copies | Requests ↓ | Allocated bytes ↓ | Paired operation ↓ | Paired peak RSS ↓ |
| --- | ---: | ---: | ---: | ---: |
| Spambase summary | 84,757 → 594 | 5,918,022 → 1,894,246 | −1.98% | −136 KiB |
| Spambase export | 84,761 → 598 | 5,983,638 → 1,959,862 | −0.49% | −184 KiB |
| **Digits summary** | **74,516 → 549** | **12,820,321 → 4,593,121** | **−0.16%** | **−160 KiB** |
| Digits export | 74,520 → 553 | 12,885,745 → 4,658,545 | −0.50% | −232 KiB |

All eight three-resident workloads saved **3.003–3.006 requests per
row** (required ≥2). Every workload reduced both counts and bytes.
[All heap results](../design/ensemble-csv-heap.md).

Run the uninstrumented CLI in fresh processes. Exclude one warm-up
pair per job, then alternate order for six pairs, Before first in
round one. The [build guard](story-filter-isolation.md) recorded **956
waits** before the first pair, then no rejections. Retain the first
clear attempt regardless of duration. Other system activity was
possible. These are descriptive measurements on one shared host.

* [Time and regression checks](../design/ensemble-csv-flags.md):
  `evaluate_seconds` or `predict_seconds` measures the operation after
  loading. Divide each difference by that pair’s Before duration, then
  take the median. Changes ranged from **−3.60% to +1.46%**. No case
  combined a reduction of at least 5% with five strict wins out of six.
  None exceeded the +5% time or +1 MiB peak RAM flag.
* [All process medians, differences and wins](../design/ensemble-csv-costs.md):
  wall time includes startup and exit. Peak RSS is measured through
  exit, in bytes and MiB (1,048,576 bytes). It was lower in **92/96**
  measured pairs, tied once and higher in three. Within-workload
  median changes ranged from −280 to −56 KiB. A missing peak would
  leave the paired RAM result and flag `null`.
* On the primary task, separate operation medians were **198.085 →
  181.096 ms**. The median **within-pair** change was only **−0.271 ms**,
  with four wins. Wall time changed **−0.164 ms**, with three wins.
  Peak medians were **5,750,784 → 5,578,752 bytes** (5.484 → 5.320 MiB).

### Check the classifier reports

The timing jobs above use ordinary summaries and exports. Separately,
we checked the new detailed and grouped reports against the original
probabilities on **4,296** labeled rows across **199** groups. Group
by `word_freq_make` on Spambase or `p33` on Digits. Each group gets
one vote in the last column, regardless of size.

| Data and split | Rows | Groups | Top-1 hits ↑ | Top-2 hits ↑ | Pooled log loss ↓ | Mean group log loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spambase validation | 875 | 81 | 832 | 875 | 0.151343 | 0.121948 |
| Spambase test | 855 | 84 | 789 | 855 | 0.198387 | 0.138903 |
| Digits validation | 769 | 17 | 759 | 767 | 0.045322 | 0.030480 |
| Digits test | 1,797 | 17 | 1,733 | 1,774 | 0.124228 | 0.136132 |

The independent calculation checks exact counts and ties, allowing
`1e-13` relative or `2e-15` absolute error for floating sums. Spambase
average precision ↑ was **0.973720 / 0.970272** on validation / test.
Replay reconstructs **all 100** pooled and separate validation budgets,
the 10% cutoff and Digits image 64 in `examples`. Run the
[Rust queue example](../examples/ensemble_review.rs) or
`cargo xtask guide` for the six default budgets from newly trained fits.

### Repeat the measurements

Use a 64-bit Unix host with `ps` and a new target directory for each
version. The earlier checkout at `c368266` includes the common probe.
The scorer is at `9aed33b`; the measured build predates the added
batch-memory note in its Rust API docs. Keep the same Rust toolchain
and build flags. Use the directory printed by
`cargo xtask shared-ensemble` if the original fits are unavailable.

```sh
git worktree add --detach ../tabrivet-before-csv c368266
cargo build --manifest-path ../tabrivet-before-csv/Cargo.toml --locked --profile inference --no-default-features --target-dir runs/csv-before --bin tabrivet
cargo build --manifest-path ../tabrivet-before-csv/Cargo.toml --locked --profile inference --no-default-features --target-dir runs/csv-before --example ensemble_csv_alloc
cargo build --locked --profile inference --no-default-features --target-dir runs/csv-reuse --bin tabrivet
cargo build --locked --profile inference --no-default-features --target-dir runs/csv-reuse --example ensemble_csv_alloc
cp runs/csv-before/inference/examples/ensemble_csv_alloc runs/csv-before/inference/
cp runs/csv-reuse/inference/examples/ensemble_csv_alloc runs/csv-reuse/inference/
cargo xtask shared-ensemble
cargo xtask ensemble-csv --models runs/shared-ensemble.YOUR_ID --previous runs/csv-before/inference --current runs/csv-reuse/inference
cargo xtask ensemble-csv --archive runs/ensemble-csv.YOUR_ID --json
```

Collection requires the archived model content IDs and exact CSV
digests. A different fit cannot silently replace an original.
The archive pins all four executable digests and every request.
Local replay also checks each raw attempt ledger. The first valid
collection was `runs/ensemble-csv.gkDUn9`; compressed SHA-256
`288021b8f639f6f7838a02c9ed3c3733cd25c96f02b82686a78bf50ae3f96973`.
An independent audit checked all probes, warm-ups, results, pair
orders, clocks, peaks and decisions. The local and published Rust
replays produced identical JSON, matching that calculation.

## Average three predictions

[Frozen protocol](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/a5b4e06/benchmarks/ensemble-protocol.md)
· [18 fits and process measurements](results/native-ensemble.json)
· [Exact CSV exports](results/ensemble.csv.gz)
· [Walk through a prediction](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/ensemble.html)

```sh
cargo xtask ensemble --archive
cargo xtask ensemble --archive --json
cargo xtask ensemble
cargo xtask ensemble --xgboost PATH --include-test
cargo xtask ensemble --archive runs/ensemble.YOUR_RUN
```

The first two commands check the published run offline. The third runs
TabRivet on training and validation only. Add `--include-test` for held-out
exports and `--xgboost` with the [3.4.1 shared library](#live-xgboost)
for trees. The final command checks local models, histories, matrix
bytes, predictions, `selected.json` and a separate `processes.json`
record that catches accidental timing swaps. The published run pins
the whole manifest by SHA-256.

**What changes?** Starting from `11e0aa8`, fit seeds **42, 7, 123**
independently. Keep each seed's earliest best validation epoch. The
single model is always seed 42. For each row, sum the three predictions
in order in `f64`, then divide by three. Use original units for regression
and every class probability for classification. Report the mean of the
three individual scores separately. These UCI splits have been studied
before. See the [sources, licenses and split rules](../examples/README.md).

| Inputs before missing flags | Train / validation / test | Width × blocks | Batch · max epochs / patience · threads |
| --- | ---: | ---: | ---: |
| [Airfoil](../examples/airfoil/regression.yaml) · 5 including log ratios | 887 / 307 / 309 | 32 × 2 | 32 · 200 / 25 · 1 |
| [Spambase](../examples/spam/classifier.yaml) · 57 message statistics | 2,871 / 875 / 855 | 48 × 1 | 64 · 30 / 5 · 1 |
| [Digits](../examples/digits/classifier.yaml) · 64 pixel counts | 3,054 / 769 / 1,797 | 96 × 2 | 128 · 40 / 6 · 2 |

Both engines get the same 10, 114 or 128 float32 channels, including
one missing flag per input. Replay independently rebuilds the training
means and population scales, matrices and labels. Official XGBoost
3.4.1 uses one CPU thread, `gbtree`, `hist`, eta 0.05, 2,000 rounds
maximum, patience 50. Its three exports were byte-identical within
each split and task. Their mean is a repeat, not extra evidence.

| Test loss ↓ | TabRivet 42 | Mean of losses | Loss of mean | XGBoost 42 or mean | Use three TabRivet fits for quality? |
| --- | ---: | ---: | ---: | ---: | --- |
| Airfoil RMSE (dB) | 2.264313 | 2.271541 | 2.081424 | 4.110770 | No · validation MAE rose |
| Spambase log loss | 0.202066 | 0.219855 | 0.198387 | 0.155135 | Yes · accuracy fell by 4/855 |
| Digits log loss | 0.144611 | 0.155046 | 0.124228 | 0.133183 | Yes · 14 more correct |

**Decision.** Require ≥1% lower primary loss and no higher MAE or
Brier than seed 42, first on validation and again on test. Lock all
six validation choices, histories, selected epochs/rounds, model and
export hashes before preparing test data. Keep seed 42 for Airfoil:
validation MAE went from **1.665983 to 1.699997 dB**. See the
[scoring rules](ensemble-protocol.md#compare-predictions). An independent
Rust check matched all 34,032 numeric fields of the native mean CSVs,
including class IDs. The validation-only run reproduced all 18 selected
epochs/rounds and all 21 validation exports. A separate TabRivet-only
run reproduced the nine native content digests, complete validation
histories, 12 validation exports and all three native decisions.

**Cost.** Rust 1.100.1, Apple M5 Pro, macOS 26.4.1. The fit clock covers
one fresh process through model save, including the native CSV scan and
checkpoints. Trees start from prepared matrices. Each export has a
separate clock. Tree averaging is offline and untimed. Sum three fit
times and saved file sizes; take the maximum of the three process peaks.
For Digits the native fits took 1.664 s in total, peaked at 17.80 MiB
and produced 398,880 model bytes.

For each validation file and its 32-fold repetition, compare a single
model, three resident models and reloading each model once per batch
of up to 512. One thread, six paired rounds after excluded warm-ups,
126 fresh processes. All outputs match the corresponding CSV byte for
byte. For 24,608 Digits rows, median wall time was **108.89 / 226.82 /
260.69 ms**; peak RSS was **9.305 / 9.812 / 10.594 MiB**. The streamed
mode never lowered peak RSS versus resident in 36 pairs. These are
small models. [Timing boundaries and order](ensemble-protocol.md#measure-the-extra-work).

For requests that start with numbers or strings in memory, see
[shared ensemble inputs](#shared-ensemble-inputs).

## Weighted evaluation

[Frozen protocol](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/f398318/benchmarks/weighted-evaluation-protocol.md)
· [Interactive results](../docs/weighted-evaluation.md#which-seed-wins)
· [198 process records](results/native-weighted-evaluation.json)
· [Original predictions](results/ensemble.csv.gz)
· [Two recordings](../examples/bells/README.md#change-who-counts-at-evaluation)

```sh
cargo xtask weighted-evaluation --archive
cargo xtask weighted-evaluation --archive --json > weighted.json
cargo xtask weighted-evaluation --ensemble runs/ensemble.YOUR_RUN
cargo xtask weighted-evaluation --archive runs/weighted-evaluation.YOUR_RUN
```

The first two commands use the published files alone. For new timings,
provide the directory with the nine original native checkpoints. A new
fit must match each frozen model’s content digest. The final command
checks a local report. Replay reconstructs the 48 prediction streams,
their original order and the two populations. It verifies every report
and recomputes the paired differences, including which rounds count.

**Question.** Should a sweep with twice as many measurements count twice
as much? Rescore the [same 18 fits](#average-three-predictions) of
TabRivet and official XGBoost 3.4.1 on validation and test. Keep all
features, checkpoint choices and seeds (42, 7, 123). Give each row weight
1, then give each row `1 / group size` within that split. An Airfoil sweep
fixes angle, chord, speed and displacement. For Spambase and Digits, group
by the actual label. Equal-class accuracy is then mean recall. The second
population describes a reporting preference, not expected traffic.

| Test loss ↓ | Votes | TabRivet 42 | Mean of losses | Loss of mean | XGBoost 42 or mean |
| --- | --- | ---: | ---: | ---: | ---: |
| Airfoil RMSE (dB) | 309 readings | 2.264313 | 2.271541 | 2.081424 | 4.110770 |
| | 21 sweeps | 2.235974 | 2.240754 | 2.058105 | 3.990772 |
| Spambase log loss | 855 messages | 0.202066 | 0.219855 | 0.198387 | 0.155135 |
| | 2 classes | 0.205844 | 0.227993 | 0.203502 | 0.156871 |
| Digits log loss | 1,797 images | 0.144611 | 0.155046 | 0.124228 | 0.133183 |
| | 10 classes | 0.145319 | 0.155664 | 0.124788 | 0.133394 |

Changing the population never reversed the primary comparison of the
two engines or of seed 42 versus the mean. Averaging **predictions** did
change the Digits test leader from XGBoost to TabRivet under both rules.
XGBoost’s three exports for each split were byte-identical. See
`quality[].indices` in the JSON for each set of four scores in order:
42, 7, 123, then their averaged prediction. `mean_of_scores` is separate.
The original Airfoil validation decision stands: even per sweep, MAE ↓
worsened from 1.658126 to 1.688958 dB.

There were five strict changes of order among individual seeds, all
TabRivet. On Spambase validation, 42 beat 123 on log loss ↓, accuracy ↑
and macro F1 ↑ by row. All three favored 123 by class. On Digits
validation, macro F1 switched from 42 to 7. On Digits test, 123 led 7
by **0.00000480** log loss per image; 7 led 123 by **0.00019589** per
class. `seed_reversals` excludes ties. These are diagnostics on previously
studied data. There was no new selection.

**Checks.** Release CLI `e7f78e1`, `--no-default-features`, Rust 1.100.1,
Apple M5 Pro, macOS 26.4.1. The first complete run used fresh serial
processes. The 96 CSV scores used f64 decimal targets and predictions.
Use the exported probabilities as written, with a `1e-15` floor on the
true class only for log loss. The earlier ensemble study divided by the
row sum and used machine epsilon. The 18 direct evaluations use f32
labels, restored dB or stable logit loss, and f64 weights. The largest
direct versus exported RMSE difference was **2.435 × 10⁻⁷ dB**. No
native true-label probability reached the floor.

An independent Rust calculation grouped rows before averaging, used a
second pass for variance and scaled integer confusion counts. It matched
1,140 numeric fields across the 114 original reports within `5.69e-14`,
and 714 fields on repeated inputs within `3.64e-12`. The checks included
all 16 equal-sweep RMSEs and all 32 equal-class accuracies. `--archive`
also checks the published SHA-256, the original selection lock, fitted
matrices, decimal exports, class decisions, hashes and schedules.

**Cost of reading weights.** Repeat seed 42’s validation data 64 times,
with one header and the same extra column in both arms. A ignores it; B
uses `--weight-column report_weight`. Repeat the prediction CSV in
lockstep. One CPU thread, batches of 512 for inference. Exclude a warm-up
AB, then alternate AB and BA for six pairs per task and command. Wall
time includes startup, file reads, scoring and exit. RSS is the whole
process peak through exit. Δ is the median of **B − A within each pair**.

| Data · rows | Command | Wall ms ↓ A → B | Δ ms · B faster | Peak MiB ↓ A → B | Δ bytes · B lower |
| --- | --- | ---: | ---: | ---: | ---: |
| Airfoil · 19,648 | evaluate | 19.080 → 19.924 | +0.544 · 1/6 | 4.250 → 4.320 | +81,920 · 0/6 |
| | score-predictions | 10.639 → 10.865 | +0.038 · 3/6 | 3.750 → 3.766 | +16,384 · 0/6 |
| Spambase · 56,000 | evaluate | 114.951 → 118.139 | +2.342 · 1/6 | 4.562 → 4.633 | +49,152 · 0/6 |
| | score-predictions | 39.573 → 41.053 | +0.981 · 2/6 | 3.766 → 3.781 | +16,384 · 1/6 |
| Digits · 49,216 | evaluate | 260.982 → 257.088 | +3.660 · 2/6 | 4.703 → 4.773 | +81,920 · 0/6 |
| | score-predictions | 72.843 → 75.533 | +2.172 · 2/6 | 3.781 → 3.789 | +24,576 · 1/6 |

For Digits inference, the unpaired median fell but **four of six pairs
took longer** with weights. The median paired wall cost rose in all six
workloads. Inner CSV scoring medians (ms) were 7.578 → 7.432, 36.338 →
37.655 and 69.020 → 71.251 in table order. Plain `evaluate` reports no
inner time, so paired model `operation_ms` is null. All 198 exit peaks
were available (3,899,392–5,046,272 bytes). The first Airfoil CSV process
took **416.410 ms** wall versus **2.661 ms** inside the scorer. It stays
in the 96 quality records, outside the 84-process cost experiment.

## Numeric ramps

[Try 500 Hz](../docs/piecewise.md#try-500-hz) · [Frozen protocol](piecewise-protocol.md)
· [Fit records](results/native-piecewise.json) · [Prediction CSVs](results/piecewise.csv.gz)
· [Serving calls](results/piecewise-calls.jsonl.gz)

```sh
cargo xtask piecewise --archive
cargo xtask piecewise --archive --json
cargo xtask piecewise
cargo xtask piecewise --xgboost PATH --include-test
cargo xtask piecewise --archive runs/piecewise.YOUR_RUN
```

The first two commands replay published results offline. The third trains
TabRivet on training and validation only. For both engines, substitute the
official [XGBoost 3.4.1 library](#live-xgboost). The last command checks a
local run, including models, histories, input matrices and the selection file.

**Question.** Does replacing one standardized number with five or nine
clipped linear ramps help? We fit quantile boundaries on training only.
The network also got two controls: Scalar plus enough all-zero columns
and flags to match each wider network's input width and initialization.
These pads could not win selection. All recipes put the chosen number
last. The [UCI splits](../examples/README.md) have been used before.

| Dataset · input | Train / validation / test | TabRivet batch · blocks · epochs / patience |
| --- | ---: | ---: |
| Airfoil · frequency | 887 / 307 / 309 | 32 · 2 · 200 / 25 |
| Abalone · shell weight | 2,440 / 453 / 664 | 64 · 1 · 40 / 8 |
| Bank · age | 24,712 / 8,238 / 8,238 | 128 · 1 · 40 / 6 |

Airfoil holds out complete sweeps. Abalone leaves 620 calibration rows
aside. Bank holds out later calls and excludes duration. Networks use
width 32 and AdamW at 0.003. Trees use `gbtree`, CPU `hist`, eta 0.05,
up to 2,000 rounds with patience 50. Both use the same fitted float32
inputs. Epoch selection uses float32 labels. Airfoil export scores use
the original decimal dB readings.

We locked the lowest mean validation loss over seeds **42, 7, 123** for
all six comparisons before exporting test predictions. Ties favor Scalar,
then Ramp 5. These are mean **test** scores. Lower is better for RMSE
(dB or rings) and log loss (nats).

| Dataset · metric ↓ | Learner | Scalar | Ramp 5 | Ramp 9 | Validation choice |
| --- | --- | ---: | ---: | ---: | --- |
| Airfoil · RMSE | TabRivet | 2.158861 | 2.619986 | 2.567023 | Scalar |
| | XGBoost | 3.189495 | 3.189495 | 3.189495 | Scalar |
| Abalone · RMSE | TabRivet | 2.054770 | 2.065547 | 2.053650 | Ramp 9 |
| | XGBoost | 2.170473 | 2.137611 | 2.137611 | Ramp 5 |
| Bank · log loss | TabRivet | 0.916664 | 0.968611 | 0.922737 | Ramp 5 |
| | XGBoost | 0.941908 | 0.941908 | 0.941908 | Scalar |

**Only XGBoost Ramp 5 on Abalone met the rule**: at least 1% lower
mean primary loss, lower on every seed, with no worse mean MAE or
Bank AP ↑. TabRivet also had to beat its matched pad. Its Abalone
Ramp 9 passed that last check but gained only 0.055% against Scalar,
lost on seed 7 and raised MAE. On Bank the selected ramp increased loss
by 5.67%. XGBoost repeated predictions across seeds. Its two Abalone
ramps selected 52 rounds vs 44 for Scalar. See [all paired changes,
controls and secondary scores](../docs/piecewise.md#compare-equal-widths).

**Cost.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1 in release mode,
one CPU thread, 16 December 2026 (Sydney). TabRivet `3ec182f` includes
CSV work and checkpoint I/O; tree fits start from prepared matrices.
Serving uses the seed-42 model, cycling through encoded validation rows.
We excluded load, first call and 1,024 warm-ups, then timed 16,384 calls
in each of three fresh processes. XGBoost builds a fresh `DMatrix` per
request. Exit peak RSS includes setup and output checks.

| Abalone · XGBoost · medians ↓ | Scalar | Ramp 5 |
| --- | ---: | ---: |
| Fit wall time | 50.84 ms | 64.60 ms |
| Fit peak RSS | 15,204,352 bytes (14.500 MiB) | 16,564,224 bytes (15.797 MiB) |
| Encoded p95 | 5.750 µs | 6.083 µs |
| Serving peak RSS | 7,634,944 bytes (7.281 MiB) | 7,782,400 bytes (7.422 MiB) |

A [separate spill check](../docs/piecewise.md#when-the-values-spill-to-disk)
repeated Airfoil training rows 1,200 times. On 1,064,400 observations
Ramp 9 wrote 4,257,600 temporary bytes. Median paired `check` costs
rose by 15.65 ms and 393,216 resident bytes over Scalar across six pairs.

**Verification.** The manifest binds the protocol, worker digests, validation
lock and two gzip streams. Prediction CSVs are concatenated in first-seen
order, with lengths and SHA-256 in the manifest (98 distinct exports).
The JSONL stream records each process, its calls and validation replies.
An independent Rust reconstruction matched 45 matrices, 72 fits,
144 exports, 437,016 predictions, all choices, 1,179,648 measured calls
and full-sort spill knots. An independent native-only rerun reproduced
all 45 model content digests, validation histories, selected epochs and
134,970 validation predictions. Replay accepted the original and a control
with unavailable RAM counters, and rejected 36 altered local archives.

## Messages and later calls

[Spambase](../examples/README.md#spambase) · [Bank Marketing](../examples/README.md#bank-marketing) · [Test scores](../docs/evaluation.md#messages-and-later-calls)

```sh
cargo xtask review-grid --archive
cargo xtask review --archive
```

The [validation grid](results/native-review-grid.json) covers six designs
per task at seeds 42, 7 and 123. It opens only training and validation
files. Each fit keeps the lowest validation log loss. Choose the recipe
with the lowest **mean validation log loss ↓** across the three seeds,
breaking exact ties in [declaration order](../xtask/src/compare/paired/grid.rs).
Keep seed 42 as the example model. The recipes were fixed before
scoring test. This [36-fit replay](results/review-grid.jsonl.gz)
reproduces those validation searches.

Independent Rust inference matched all **164,034 validation predictions**
and all 108 log loss, accuracy and AP values. The six winning model
digests and their validation prediction files matched the paired run.
See the [mail designs](../docs/spam.md#which-settings-earned-their-place)
and [call designs](../docs/bank.md#choose-a-recipe-on-validation).

The [paired run](results/native-review.json) fits the chosen networks
and XGBoost 3.4.1, one CPU thread, the same three seeds. Both use the
same training-fitted float32 matrices: **114 channels** on mail and
**60** on calls. The trees use `binary:logistic`, `logloss`, `gbtree`,
`hist`, `eta=0.05`, at most 2,000 rounds and patience 50. As with
[signals](#appliance-forecasts-and-smartphone-activities), peak RAM
is the worker’s process high-water mark through saving its model.
Neural wall time covers training from CSV; tree time starts from
prepared matrices and includes prediction export. Compare these costs
within a method, not as a training speed race.

Each [trace](results/review.jsonl.gz) stores the winning ID and both
probabilities in CSV order. Replay checks each winner and probability
sum and requires finite, **unclipped** true-class log loss. It recomputes
accuracy, macro F1, Brier score, mean positive probability, confusion
counts, ROC AUC, AP and 100 review budgets. Order by the exported
class-1 probability, credit ROC ties by half and advance AP by the
whole group. Round capacity down and average over equally likely
orders within a boundary tie. The console shows the 10% queue with
attainable limits. The library ranks raw logits, so saturation can
introduce extra ties in an exported probability ranking.

An independent Rust check rebuilt all **2,995,794** transformed values
and **45,789** labels byte for byte. Replaying the saved models matched
all **109,236** validation and test predictions and **288** score values.
All **1,200** neural review budgets agreed with the logit-based CLI,
including **115** that split a tie. In 25 of those queues the order
inside the tie changed the attainable number of hits. The three tree
models per dataset were byte-identical.

`cargo xtask charts` also verifies the neural model identities between
the two archives and builds the [review queues](../docs/spam.md#choose-a-review-budget),
[chronological groups](../docs/bank.md#follow-the-calls) and score-cutoff
tables. Within each model, freeze the validation score at position
`floor(rows / 10)` (one-based) and include all equal scores on both
splits. Compare that workload with a fresh top tenth on the entire split.

```sh
cargo xtask review-grid
cargo xtask review --dataset spam
cargo xtask review --include-test --xgboost PATH
```

Use a [3.4.1 shared library](#live-xgboost) for `PATH`. Without
`--include-test`, only validation is scored. Replay your own comparison
with `cargo xtask review --archive runs/review.EXAMPLE`.

## Read the evidence

| File | Contents |
| --- | --- |
| `pairs/` | Per-seed weights, validation inputs, labels, reference outputs and hashes for fresh fits. |
| `manifest.json` | Hardware label, toolchain, versions, worker hashes, selected epochs or rounds, scores and trial settings. |
| `fit-memory.csv` | Peak RAM in bytes for each fresh fit. Also in `pairs[].fit_peak_rss_bytes` in the manifest. |
| `samples.jsonl.gz` | Every timed request in nanoseconds, in call order, grouped by process. |
| `timings.csv` | One row per process, model size, RSS and largest prediction difference. |
| `summary.csv` | Median of each per-process statistic and the observed p99 range. |

The last three files are for timing runs. `cargo xtask verify DIRECTORY`
recomputes the results from compressed samples and checks the complete
task × seed × trial × batch × worker matrix. Keep raw runs outside Git.

### Peak RAM

**Peak RSS ↓** is the largest resident set the OS reported for a single
process. Divide `peak_rss_bytes` by 1,048,576 for MiB. Missing counters
are blank in CSV and `null` in JSON. Measure on the same OS and build;
peak RAM includes libraries and buffers and differs from saved model size,
GPU memory and cgroup usage.

- **Training:** One process per task, model and seed. Read the peak after
  fitting, validation and saving, before generating reference predictions.
  TabRivet reads CSV and checkpoints. XGBoost loads prepared float32
  inputs, builds matrices and slices the selected trees. The chart takes the
  median of three fits. `--reuse` skips fitting and produces no training RAM
  report. Archived validation scores supply no local XGBoost measurements.
- **Inference:** One process per model, seed, trial and batch size. The
  supervisor reads `getrusage` at exit on macOS and Linux. On Windows the
  worker reads its peak working set after the prediction checks. RAM
  includes setup, input and timing buffers, even when latency excludes them.

### Selection and quality

Both models see the same feature order and validation rows. Use one CPU
thread per fit. Tree settings: CPU histogram gbtree, learning rate 0.05,
up to 2,000 rounds, patience 50. Slice off the patience rounds before
saving. Use validation loss for selection, then compute both models'
metrics with the same Rust functions. The budgets differ.

| Dataset | Splits and seeds | Recipe |
| --- | --- | --- |
| Iris | 90 train, 30 validation, 30 test. Seeds 7, 41, 42. | Binary and multiclass, four measurements. Up to 50 epochs, patience 8. Log loss, accuracy, macro F1. |
| Bike Sharing | 13,003 train, 2,208 validation, 2,168 test. Seeds 7, 41, 2026. | Chronological, 61 inputs, width 64, one block. Up to 80 epochs, patience 10. RMSE and MAE in rentals per hour. |

See [splits and attribution](../docs/evaluation.md). Never use the held-out
test as a tuning objective. For rankings, use identical query groups.

### Timing

- Run one fresh process for each model, seed, batch size and trial. One
  caller advances by a full request and wraps around validation rows.
  Measure model loading and the first call separately, then warm up 50 times.
- Time owned predictions, including normalization and decoding for TabRivet.
  The Rust XGBoost binding builds a fresh `DMatrix` for each call to avoid
  caching predictions. This differs from the earlier native dense API.
  No CSV parsing, process startup, networking or serialization enters
  warm latency.
- Report warm p50, p95 and p99, throughput, memory, model size and quality.
  Percentiles use nearest rank `ceil(p × calls)` per process; p99.9 needs at
  least 10,000 samples. Throughput includes the entire loop, including
  releasing results. Give each process equal weight.
- After timing, check every validation row at the actual batch size. Reject
  changed classes, non-finite scores and differences above 0.000002 in
  probability or 0.001 rentals. Run `cargo test -p xtask compare::` for
  statistics and output checks.

## Large inputs and Linux memory limits

```sh
cargo xtask replay --rows 1000000 --threads 4 --width 128
cargo xtask replay --rows 10000000 --cgroup DIR
cargo xtask compare --task regression --xgboost PATH --batches 512x2000 --cgroup DIR
```

`replay` generates data, trains continuously, pauses and resumes a second
run, then verifies both state digests and validation metrics. Allow over
31 GB of space for a billion rows. See [scaling](../docs/scale.md).

The optional `--cgroup` requires an **already delegated Linux cgroup v2
directory** under `/sys/fs/cgroup` with CPU and memory controllers enabled.
It creates a fresh child scope per measured process, sets one CPU, disables
swap and checks the kernel limits. Training gets 256 MiB; inference gets
64 MiB. Build, fitting for comparison and fixture generation stay outside
the cap. The Rust supervisor joins the scope before launching the worker.
Check `*.time.json` or `timings.csv` for peak bytes and memory events.
Cgroup accounting includes file cache and differs from process RSS.

## CSV analysis

Use a labeled recipe to [measure a descriptive scan](../docs/analysis.md#speed-and-peak-ram).
The last two commands need about 3.2 GB of free disk and several minutes.

```sh
cargo xtask scan examples/mpg/regression.yaml --correlate horsepower,weight,year,mpg
cargo run --release --locked --example scale -- runs/scan-1m --rows 1000000 --threads 4 --width 128
cargo xtask scan runs/scan-1m/config.toml --correlate a,b,h,y
cargo run --release --locked --example scale -- runs/scan-100m --rows 100000000 --threads 4 --width 128
cargo xtask scan runs/scan-100m/config.toml --correlate a,b,h,y
```

`scan` builds the release CLI, runs `check` once, then starts **six fresh
processes**. Each round compares a summary with the same summary plus
correlations. The second round reverses the order. Summaries and input
fingerprints must match; the three sets of correlations must also agree.
The generated config matches the four-thread [replay](results/native-replay.csv).
The reader itself uses one thread. No training or SVG generation is timed.

`runs/scan.*/description.json` contains the statistics. In `scan.json`,
`elapsed_seconds` covers analysis and `peak_rss_bytes` is read before
JSON output. The figures use `wall_seconds` and `peak_at_exit_bytes`
from the Rust supervisor on macOS. They include startup and output.
Linux also reports at exit; on other systems use the CLI peak when
available. Missing RAM counters are `null`.

| Generated train rows | Summary ↓ | + 6 pairs ↓ | Summary peak ↓ | + 6 pairs peak ↓ |
| --- | ---: | ---: | ---: | ---: |
| 1M | 0.186 s | 0.189 s | 7.78 MiB | 7.77 MiB |
| 100M | 18.052 s | 19.470 s | 7.80 MiB | 7.78 MiB |
| 1M · later repeat | 0.403 s | 0.431 s | 7.62 MiB | 7.61 MiB |

Each number is a median of three trials. The first session used the
original replay files and the same supervisor protocol. The later 1M
repeat used `cargo xtask scan`. The release executable was byte-identical,
as were the input files. The full summaries and six correlations matched.
Timing varied more between sessions than between modes. Machine load,
cache and thermal state were uncontrolled. See the [18 raw measurements](results/native-describe.json).

### Adding categorical total variation

The [category study](results/native-category-shift.json) compares the default
release CLI at `c47c4f4` and `8e50259` on eight bundled recipes. We built
each with `cargo build --locked --release --bin tabrivet` and preserved
the earlier executable separately. `before` and `after` in the archive
are executable SHA-256 values. To run an individual measurement:

```sh
cargo xtask measure target/release/tabrivet describe examples/msnbc/next.yaml
```

For each recipe run `describe examples/RECIPE.yaml` with both executables.
Only `shelf/recommend` needs `--compare examples/shelf/candidates.csv`.
All previous summary fields matched exactly after removing times and
process memory. An independent Rust CSV reader built full histograms,
including comparison-only levels, and computed half the sum of absolute
share differences before and after encoding. All **32** inputs agreed
within 1e−12. `cargo xtask verify` reopens the files and checks both
fingerprints, both TV values and the largest signed change per input.

Use the first seven pairs for correctness only. For MSNBC, start one
untimed process per build, then time **ten pairs** on the same 172,530
training and 37,053 validation visitors. Use a new process for each
measurement, baseline first on odd pairs and second on even pairs.
No correlations or SVG output. On an Apple M5 Pro, median scan time was
**35.39 → 35.51 ms**, wall time **39.11 → 39.56 ms** and exit peak RSS
**8.22 → 8.27 MiB**. Wall times ranged from 38.56 to 41.14 ms before
and 38.92 to 41.66 ms after. The [paired changes](../docs/analysis.md#category-shifts-on-real-visits)
are medians of the ten relative changes. `cargo xtask charts` checks
trial order, time and RAM fields and the published comparison table.

## Regression under label errors

```sh
cargo xtask robust --archive
cargo xtask robust
cargo xtask robust --xgboost PATH
```

The first command checks the published [manifest](results/native-robust.json)
and [raw predictions and timings](results/native-robust.jsonl.gz) offline.
The second fits the native grids. The third also fits the [live XGBoost
reference](#live-xgboost). Fresh runs write to `runs/robust.*/`.
[Compare the results](../docs/robust.md) or run `cargo notebooks robust`
to change one threshold at a time.

**Data.** Start with [Auto MPG and Abalone](../examples/README.md).
Keep each original table and make one copy of training with every 20th
target multiplied by ten, starting at row 20 after the header. Print the
new targets as integers. This changes 14 of 280 cars and 122 of 2,440
shells. Keep all 58 and 453 validation rows intact. Neither test nor
calibration data enters this experiment. Order matters: this is one
deterministic stress test, not random label noise.

**Selection.** The [grid](../examples/mpg/losses.yaml) compares MSE and
Huber δ 0.25, 0.5 and 1 on seeds 42, 7 and 123. Per fit, keep the epoch
with minimum validation RMSE ↓. Rank by the arithmetic mean across seeds;
the selected artifact uses seed 42. The reference uses `reg:squarederror`,
`gbtree`, `hist`, `eta=0.05`, at most 2,000 rounds and patience 50.
Each reference produced identical predictions across its three seeds.
Compare [scores and selected rounds](../design/robust-scores.md).

**Inputs.** Export the fitted numeric values, missing flags and category
channels with `cargo tabrivet transform`. Both workers use the same
row-major float32 bytes, 17 channels for cars and 19 for shells.
The training and validation feature hashes must each agree across label
variants. Only the targets and their training statistics change.
On the altered tables, mean validation RMSE fell from 9.2909 to 4.0921
mpg with δ 0.5 and from 4.3234 to 2.0863 rings with δ 0.25 relative to
MSE. MSE won both original grids.

**Timing.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, release CPU, one
thread, trainer `0c2c382`, XGBoost 3.4.1. The [grid measurements](../design/robust-grids.md)
cover one `tune` process per 12 neural fits. Individual neural `fit_seconds`
exclude input preflight. Tree `fit_seconds` and `tree_fit_peak_bytes` cover
the separate worker per fit. Avoid comparing these as identical scopes.
`peak_bytes` covers the fresh inference worker at exit.

Each model had one load, an initial call, 50 warm-ups and **10,000 timed
single-row calls**, cycling through the validation matrix. TabRivet uses
prebuilt `DenseMatrix` rows. The XGBoost API constructs a `DMatrix` per
request. The [response table](../design/robust-response.md) shows the
median of three process results for each field. Each process contributes
one percentile per latency column and a rate from its timed loop wall
clock. One session in fixed model order cannot establish a speed difference
between losses. The loss is only used during training.

The archive verifier reconstructs the altered inputs, checks fingerprints
and target scales, recomputes all validation metrics and timing summaries
from the 60 records and checks the four winners. A separate Rust audit
reconstructed all matrices and labels, matched checkpoints to exported
models and reproduced the 48 neural prediction vectors from raw CSV.
`cargo xtask charts` also checks the four SVGs, three tables and explorer
data against the archive.

### Paired target scales

```sh
cargo xtask robust --scaling --archive
cargo xtask robust --scaling --xgboost PATH
```

The [scaling run](results/native-scaling.json) repeats the four original
grids with `cc6da14`, then pairs each with the same grid using
`schema.target_scaling: robust`. The process order within each pair was
standard then robust. Same machine, settings and splits as above. Each
neural grid used all four losses and three seeds. The table and encoded
matrix hashes match across scales. Both share a tree baseline on raw
labels, fitted and timed once per seed. The 48 standard neural artifacts
matched the original `content_sha256` values. All 60 standard and tree
prediction vectors matched the earlier run exactly. Timings belong to
separate sessions.

The [raw records](results/native-scaling.jsonl.gz) contain all 108
prediction vectors and 1,080,000 timed calls. The verifier recomputes
the training scales from CSV, using a full sort to check quartiles. An
independent Rust audit also rebuilt the matrices, checked model and
checkpoint identities, replayed all 96 neural prediction vectors from
the CSVs and checked all eight selections. [Validation scores](../design/scaling-scores.md),
[grid time and memory](../design/scaling-grids.md) and [inference
measurements](../design/scaling-response.md) come from the same manifest.

In the [interactive study](../docs/scaling.md), hold the loss and seed
fixed to compare the two transforms. A fixed δ changes the cutoff in
target units whenever the fitted divisor changes.

### Cutoffs in rings and mpg

```sh
cargo xtask robust --cutoffs --archive
cargo xtask robust --cutoffs --xgboost PATH
```

The [cutoff session](results/native-cutoffs.json) uses the trainer in
`9b51c63` and [a second grid](../examples/abalone/cutoffs.yaml). On both
scales try MSE and cutoffs of 0.5, 1 and 2 in original units. Each fit
uses δ = cutoff / training divisor. The driver checks the two reported
units and the selected seed. The same validation splits, label edits,
seeds, inputs and tree settings apply. A separate Rust audit verified
the matrices, checkpoint and model identities, all eight selections,
96 neural prediction vectors and [1,080,000 request samples](results/native-cutoffs.jsonl.gz).
The 24 MSE and 12 tree control models and their prediction vectors
matched the scaling session exactly.

At a [one-ring cutoff](../docs/scaling.md#hold-the-cutoff-at-one-ring)
on altered shells, mean validation RMSE ↓ moved from 2.0576 to 2.0169
rings under robust scaling. At one mpg on altered cars it moved from
4.6574 to 5.0503 mpg. Each direction held across all three seeds.
[Full scores](../design/cutoffs-scores.md) · [training](../design/cutoffs-grids.md)
· [one-row inference](../design/cutoffs-response.md).

The eight 12-fit grids took 3.13–15.26 s and peaked at 10.45–11.30 MiB.
Each ran once in a fresh process with other work on the host. Keep
the two measurement sessions separate when reading times and peaks.
`cargo xtask charts` checks shared controls before merging the scores
in the explorer.

### Quartiles at the spill boundary

```sh
cargo xtask quartiles --archive
cargo xtask quartiles
cargo xtask quartiles --previous PATH
```

The first command verifies the [first session](results/native-quartiles.json)
and [repeat](results/native-quartiles-repeat.json) offline. The second
generates the fixtures and times standard and robust `check` on this
revision. To add the old robust control, use the third with a saved
release `tabrivet` executable built from `cc6da14`. The driver records
the executable hashes before measurement and checks them again at the end.

Each table has one integer feature and one signed target with ties and
extreme values. Outside the timed workers, Rust sorts all labels to
calculate reference quartiles and uses integer sums and squared sums for
the standard moments. The comparison checks CSV hashes, rows, profile,
quartiles and spill bytes for every process, including warm-ups. The
three validation labels exceed the largest training label. The old and
new robust profiles must match exactly.

Both sessions used the same release executables on the Apple M5 Pro.
For each row count the driver excludes one warm-up per mode then runs
each of the six possible orders once. Each session contributes 54 timed
processes. The [summary](../design/quartiles.md) gives separate medians
of CLI inspection time, wall time and exit peak RSS. Fixture generation
and reference sorting are outside those processes.

At 8,388,609 rows, robust exit peak RSS dropped from 15.93 to 13.98 MiB
in the first session and 16.26 to 14.03 MiB in the repeat. The spill
stayed at 33,554,436 bytes. Median **paired** wall change (new minus old)
was −101.46 ms (faster in 4/6 rounds), then +6.17 ms (3/6). Subtracting
the two independent medians instead gives +61.64 ms and −140.23 ms.
These summaries can disagree when the fastest and slowest processes
fall in different rounds. [See both sessions](../docs/scale.md#fit-a-target-scale).

## Published records

The [native test and validation comparison](results/native-quality-2026-12-14.json)
at `c58dc89` used the Rust CPU trainer and live XGBoost. The archived
manifest adds the date, revision and protocol to the run output. `pairs[].quality`
is validation, `pairs[].test` is the reserved test. They use the selected
epoch or round listed for each model in that pair.
An independent refit on the same machine reproduced all nine pairs’
scores and predictions. For SafeTensors compare `content_sha256` from
`cargo tabrivet inspect PATH` across fits: metadata key order can change
the file hash without changing the model.

The [training RAM comparison](../docs/evaluation.md#peak-ram) used the same
recipes, splits and seeds on 14 December 2026. Each revision ran 18 fits on
one Apple M5 Pro thread, macOS 26.4.1, Rust 1.100.1, release mode, XGBoost
3.4.1. To repeat it on either revision, substitute your library path
and CPU name:

```sh
cargo xtask compare --xgboost PATH --quality-only --cpu "YOUR CPU"
```

`fit-memory.csv` is archived [before](results/native-fit-ram-75510fc.csv)
and [after](results/native-fit-ram-5199d9a.csv) reusing the shuffle buffer.
On Bike Sharing, the median peak fell from 195.20 to 13.33 MiB. Across all
nine pairs, the validation predictions, selected epochs and rounds, and
scores matched. TabRivet’s best model and latest checkpoint content digests
matched per seed. The inference figures use the separate timing archive.

<p align="center">
  <img src="../docs/assets/benchmark-bike.svg" alt="Bike Sharing test RMSE: 71.03 vs 83.63 rentals per hour. MAE: 49.03 vs 58.24. TabRivet first.">
  <img src="../docs/assets/benchmark-iris.svg" alt="Iris test log loss, TabRivet vs XGBoost: binary 0.1440 vs 0.2154, multiclass 0.1400 vs 0.2634.">
</p>

The [native Rust timing run](results/native-response-2026-12-13.json) and
[earlier LibTorch run](results/response-2026-12-13.json) used XGBoost's
direct dense API. Compare their [interactive charts](../docs/latency.md)
within each run. Historical [Iris](results/iris-2026-12-13.csv) and
[Bike](results/bike-2026-12-13.csv) test tables used LibTorch. The latter
also includes CatBoost and LightGBM. Historical Linux measurements used
Docker under x86-64 emulation on Apple Silicon for
[inference](results/limited-inference-2026-12-13.json) and
[training](results/limited-2026-12-13.json).

`cargo xtask charts --write` renders benchmark SVGs from the
quality manifest, training RAM results, [native timing summary](results/native-response-2026-12-13-summary.csv),
[training replay CSV](results/native-replay.csv), [CSV scans](results/native-describe.json),
[retail study](results/native-retail-604eb12.json),
[shortlist reports](results/native-retail-shortlists.json),
[candidate trials](results/native-candidates.json),
[co-purchase graphs](results/native-related.json), [history windows](results/native-window.json),
[hybrid retrieval](results/native-hybrid.json), [index reuse](results/native-index.json),
[warm requests](results/native-requests.json),
[reranking scores](results/native-rerank.csv) and [timings](results/native-rerank-speed.json),
[MSNBC results](results/native-msnbc-be2e577.json),
[click histories](#click-history), [prediction exports](#prediction-exports),
[dataset atlas](#dataset-atlas), [paired signals](#appliance-forecasts-and-smartphone-activities),
[messages and calls](#messages-and-later-calls),
[Microsoft Web](results/native-msweb-c91c05c.json),
[peer votes](results/native-peer-votes.json),
[classifier confidence](#classifier-confidence),
[paired feature shuffles](#paired-feature-shuffles),
[notebook measurements](#notebook-runtimes) and
[CLI timing trials](results/native-timing-ram.csv). `cargo xtask charts`
checks them without writing. Both run offline. Bars start at zero
and share a linear scale per panel. The [tuning plot](../docs/tuning.md) is a separate
experiment.

### Reading the evidence

`serde_json` reads a file a byte at a time unless the caller buffers it.
We changed the reader for complete JSON files in the benchmark commands
and the inference-only verifier. This changes the cost of **checking saved
results**. Training and prediction speed are separate measurements.

On an Apple M5 Pro, macOS 26.4.1 and Rust 1.100.1, we compared release
builds `881c761` and `801793f`. Both used the same 214 figures and
archives. Median wall time ↓ fell from **5.863 to 2.709 s** for `charts`,
**282.48 to 6.68 ms** for the 972,938-byte history replay and **378.71
to 359.36 ms** for the hash-bucket replay. All 18 measured pairs were
faster. Median peak RSS ↓ was 94.117 → 92.984, 9.820 → 9.820 and
22.977 → 23.102 MiB respectively. The first two jobs met the
[adoption criteria](archive-reads-protocol.md). Both builds rejected
malformed, truncated and trailing JSON.

To repeat the [42-process run](results/native-archive-reads.csv), build
`cargo build --release --locked -p xtask --bin xtask` at each revision
and save the two executables separately. From the `801793f` checkout:

```sh
cargo run --release --locked -p xtask --example archive_reads -- \
  /path/to/old-xtask /path/to/buffered-xtask my-reads.csv
```

The output path must be new. Round zero checks both executables but is
excluded from summaries. Each later round contains one process per
version; the order alternates. The driver checks stdout hashes even for
warm-ups. The [paired table](../docs/contributing.md#check-the-benchmark-evidence-offline)
is generated from the recorded nanoseconds and exit peak bytes.

## Online Retail and notebooks

[Online Retail](../docs/retail.md) compares three shopping rules with
RankNet. The [record](results/native-retail-604eb12.json) includes input
digests, the nine validation fits, per-window rankings, the selected
checkpoint’s content digest, separate training and scoring runs, and
`cargo playbook --only retail --test` end-to-end time. The training timer
excludes input preflight; the RAM peak includes it. Latencies time encoded
128-row batches, throughput includes CSV parsing, and neither times top-k
selection. These are single runs on one Apple M5 Pro thread.

### Preparing purchase histories

```sh
cargo xtask history-speed --archive
```

The offline replay checks two comparisons against the same control
executable (`6f9bae7`). In both, the primary job prepares four complete
windows of purchase counts and labels on 2,877 products. We kept the
compact log (`991529f`). Across all 20 jobs, it cut preparation time in
**120/120** pairs, wall time in **111/120** and peak RAM in **115/120**.

| Rolling · Count | Before ↓ | Packed ↓ | Paired Δ ↓ | Lower |
| --- | ---: | ---: | ---: | ---: |
| Prepare (ms) | 24.023 | 5.729 | −18.238 | 6/6 |
| Launch to exit (ms) | 42.093 | 23.615 | −18.433 | 6/6 |
| Peak RSS (bytes) | 24,133,632 | 17,047,552 | −7,102,464 | 6/6 |
| Peak RSS (MiB) | 23.016 | 16.258 | −6.773 | 6/6 |

[Interactive rounds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/retail.html#reuse-one-log)
· [All jobs](../design/history-costs.md) · [Build, snapshots and labels](../design/history-stages.md)
· [First and follow-up peak changes](../design/history-flags.md)

**Data and clock.** The [UCI Online Retail extracts](decay-protocol.md#data-and-clock)
(CC BY 4.0) have 79,150 and 302,614 distinct shopper–product–day events
for 128 and 2,877 products. Each cutoff uses strictly earlier purchases,
then the following 61 days for labels. We varied the input order, dates,
label availability and whether to add a 60-day decay matrix. The
[common worker](native/history_speed.rs) times construction plus all
snapshots and labels in each process. Wall and peak also cover parsing,
TF-IDF, input ordering or truncation, hashing and exit. No training or
retrieval. Rust 1.100.1, release, no default features, one Apple M5 Pro
CPU caller, macOS 26.4.1.

**First comparison.** The [plan](history-speed-protocol.md) required a
lower paired median preparation time with at least five wins and a lower
paired median peak. The [eight-byte index](results/native-history-speed.json)
(`bd2b24e`) passed: 23.851 → 5.289 ms, six wins, peak 22.984 → 17.461 MiB.
But three April jobs exceeded the 1 MiB peak increase threshold. Only
91,195 events preceded April, while the index stored all 302,614.

**Follow-up.** The [second plan](history-packed-protocol.md) required
no flags. The [four-byte index](results/native-history-packed.json) met
that rule. The date and item payload shrank from 2,420,912 to 1,210,456
bytes. Logs beyond the 20-bit date range retain the eight-byte format.
The three flagged peak changes turned negative. The two full-catalog
Ordered jobs did have small paired wall increases: +0.052 ms for Count
and +0.093 ms for Decay. Each won three rounds. With the input already
sorted, the control built a log faster in all four Ordered jobs.

Each comparison kept 280 process records. Exclude one warm-up per
version and job, then alternate which runs first across six pairs.
The table shows separate medians and the median change **within pairs**.
Never subtract or pair runs across the two comparisons. An independent
Rust reconstruction from the CSVs matched the 20 job identities, including
shopper gaps, history, affinities and labels. The replay checks each
process against those identities and the earlier hybrid inputs.

To measure locally, prepare both extracts and build the control in
a separate checkout of `6f9bae7`. Save its executable outside the
current build directory. From this checkout:

```sh
cargo xtask retail --all-items
cargo xtask history-speed --previous /path/to/control/history_speed
cargo xtask history-speed --archive runs/history-speed.EXAMPLE
```

Use the printed run folder in place of `runs/history-speed.EXAMPLE`.
Build the control with `cargo build --locked --release --no-default-features
--example history_speed`. An unavailable peak stays missing.

### Shortlist length

<p align="center">
  <img src="../docs/assets/benchmark-retail-hit-rate.svg" alt="At three slots repeats matched 66.34% of eligible test shoppers vs 64.76% for RankNet. At ten, RankNet led 83.37% to 81.13%.">
  <img src="../docs/assets/benchmark-retail-recall.svg" alt="RankNet found a larger share of each shopper’s purchases on average at all four lengths. At ten it found 45.65% vs 42.20% for repeats.">
</p>

[Shortlist records](results/native-retail-shortlists.json) compare four
methods on 373,760 validation rows and 428,928 test rows. To reproduce the
model report, substitute the suffix printed by the first command:

```sh
cargo playbook --only retail --test
cargo tabrivet evaluate runs/playbook.EXAMPLE/retail/ranking/best.safetensors runs/playbook.EXAMPLE/retail/validation.csv --detailed --batch-size 37
```

Read `ranking/ranking.json` for test and `{validation,test}-top-k.json`
in its parent directory for the three rules. A separate Rust check
stably sorted all 128 products by `buyers`, `days`, `similarity` and
model prediction. Counts matched exactly and all 160 metric values
(two windows × four methods × four lengths × five scores) agreed
within 1e-12. All scores give each positive-gain shopper equal weight.

To measure reporting cost, we ran the compiled playbook with `--only
retail --test` in six fresh processes on the same Mac. The starting
build alternated between `fb8e76b` and `5bd2c8a` across three rounds.
The median **recipe** time was 2.80 vs 2.75 s; median **peak RAM**
was 9.64 vs 9.67 MiB. The wall times, including startup, were 2.83 vs
2.89 s (medians). The ranges overlap. All six runs matched on input CSV
hashes, model content digest, predictions, ranked lists, baseline summaries
and model scores at ten.

### Candidate retrieval

```sh
cargo xtask candidates
cargo xtask retail --all-items
cargo xtask candidates data/shopping/retail-full
```

The first command uses the offline 128-product catalog. The second
downloads the verified UCI workbook or uses `RETAIL_ARCHIVE` for a
[local copy](../examples/README.md#retrieve-candidates-from-a-larger-catalog).
It keeps every qualifying product with a description before 1 April.
The last command benchmarks that larger catalog. Each study saves
`runs/candidates.*/study.json`.

<p align="center">
  <img src="../docs/assets/benchmark-candidates-time.svg" alt="2,877 products, top 10: dense 106.88 ms, streamed 103.40 ms, sparse 30.60 ms. Lower is better.">
  <img src="../docs/assets/benchmark-candidates-ram.svg" alt="2,877 products, top 10: dense 64.83 MiB, streamed 30.42 MiB, sparse 10.53 MiB. Lower is better.">
</p>

The [36 trials](results/native-candidates.json) use revision `ece3157`,
Rust 1.100.1, Apple M5 Pro, macOS 26.4.1, one thread, release profile
without default features. For each catalog and limit, run three rounds
of **dense → stream → sparse**, rotating the start by one each round.
Each measurement starts a fresh process. Report medians independently.

- **Search time ↓** includes the matrix product and positive top-k
  selection. Dense and streamed methods also convert the word × product
  matrix to dense inside this timer. All start with the same sparse
  profiles and index.
- **Wall time ↓** spans process start to exit, including input, profile
  construction, validation and writing the JSON report. No CSV export.
  The worker's `total_seconds` stops before the JSON print.
- **Peak RAM ↓** is process peak RSS at exit, in MiB. The archive also
  records the worker's earlier reading in bytes. The first dense top-10
  trials took 324 ms and 412 ms wall time. Both count toward the medians.

| Products · limit | Dense wall ↓ | Stream wall ↓ | Sparse wall ↓ | Recall ↑ | Hit rate ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 · 10 | 8.03 ms | 8.21 ms | 8.01 ms | 45.05% | 85.36% |
| 128 · 50 | 8.78 ms | 8.50 ms | 8.08 ms | 74.13% | 94.23% |
| 2,877 · 10 | 126.09 ms | 122.56 ms | 49.02 ms | 15.76% | 72.56% |
| 2,877 · 50 | 125.51 ms | 114.93 ms | 49.85 ms | 31.58% | 89.77% |

Features use purchase days through July. Validation uses August–September.
All three methods matched on every shopper, item and float32 score within
each setting. The SHA-256 input is row length (`u32`) then each item ID
(`u32`) and score (`f32`) in column order, little-endian. A separate Rust
calculation rebuilt TF-IDF, evaluated **9,401,786** direct dot products,
sorted each row and matched all four CSV exports and validation summaries.
The catalogs have different vocabularies, shoppers and labels. Compare
methods within a row.

### Shared buyers

```sh
cargo xtask related
cargo xtask retail --all-items
cargo xtask related data/shopping/retail-full
```

The [40 trials](results/native-related.json) use `853cff3`, Rust 1.100.1,
Apple M5 Pro, macOS 26.4.1 and one CPU thread. Build release without
default features. For each catalog and link limit, alternate dense first
and sparse first over five rounds. Use a fresh process for each trial.
Report the median of each column, keeping the first 143.63 ms wall time.

<p align="center">
  <img width="48%" src="../docs/assets/benchmark-related-time.svg" alt="Ten links per product: dense and sparse took 0.21 and 0.58 ms for 128 products, 34.29 and 25.61 ms for 2,877. Lower is better.">
  <img width="48%" src="../docs/assets/benchmark-related-ram.svg" alt="Ten links per product: dense and sparse used 7.20 and 7.20 MiB for 128 products, 49.77 and 18.19 MiB for 2,877. Lower is better.">
</p>

| Products · links per item | Links kept | Pool rows | Dense wall ↓ | Sparse wall ↓ | Recall@50 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 · 10 | 1,280 | 103,015 | 11.17 ms | 11.56 ms | 63.81% |
| 128 · 50 | 6,400 | 146,000 | 13.60 ms | 14.09 ms | 66.93% |
| 2,877 · 10 | 28,717 | 147,435 | 70.59 ms | 58.16 ms | 33.16% |
| 2,877 · 50 | 142,659 | 156,900 | 80.78 ms | 72.42 ms | 31.73% |

- **Graph time ↓** covers co-purchase cosine and selecting the strongest
  links, excluding self-matches. Require at least one shared shopper.
  Dense materializes every cosine first. CSR counts one product’s
  neighbors at a time, including the transpose in the timer.
- **Wall time ↓** additionally covers startup, data preparation including
  the same TF-IDF catalog, history × graph, top 50, validation, hashing,
  reporting and exit. **Peak RAM ↓** is high-water RSS at exit. The
  separate `peak_rss_bytes` reading is from inside the worker.
  The current `related` example uses [event-only extraction](#extract-a-purchase-window)
  without `--model`; use the archived revision for the original preparation.
- **Quality ↑** uses the same history, labels and August–September window
  as text retrieval. A separate Rust check intersected buyer bitsets,
  summed contributions into dense rows and sorted every score. It matched
  all **179,056** links and **553,350** candidates across four settings.
  The two SHA-256 digests use the column-order encoding above.
- **Optional reranking** runs separately on the 128 products. Run
  [the related example](../examples/README.md#find-products-with-shared-buyers)
  with `--model` and the two neighbor counts. Sorting full-catalog
  validation predictions inside each pool reproduced the five
  [shortlist metrics](../docs/related.md#let-ranknet-pick-ten) within 1e-12.
  The two model runs are outside the timed study.

`cargo xtask charts` rebuilds the bundled buyer counts and both graph
digests from the source CSVs. With `--write` it also regenerates the
[interactive explorer’s data](../design/shared-buyers.json): product
names and the lower triangle of the shared-buyer matrix, including
each product’s total buyer count on the diagonal.

### Weight shared buyers with BM25

**Keep cosine as the default.** Buyer BM25 put more purchases near the
top, but two fewer buyers got a first-time match in their first ten
suggestions on the larger catalog. The [frozen comparison](buyer-bm25-protocol.md)
uses the same ten outgoing links, count queries and 50 recommendation
slots for buyer cosine and [buyer BM25](../docs/features.md#weight-repeat-orders-with-bm25).
The latter weights purchases by the shopper’s range of products and the
product’s total demand. Both allow repeats.
[Explore first-time and repeat matches at ranks 1–50](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/buyer-bm25.html#who-gets-a-match).

**October–November 2011.** Use the [UCI Online Retail extracts](../examples/README.md#retrieve-candidates-from-a-larger-catalog)
with frozen product descriptions. Fit on distinct purchase days before
1 October (day 304). In **All**, fit and query on every earlier shopper.
In **Incoming**, fit on even shopper IDs and query on odd IDs. For each
returning buyer, keep every distinct product bought over the next 61
days in the denominator, including products missing from both lists.
The cohorts overlap, as do the catalogs. Compare each row separately.

| Products · shoppers | Buyers | NDCG@10 ↑ Cosine → BM25 | Δ and paired 95% interval | Recall@50 ↑ | Buyers with a first-time hit@10 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,877 · All | 1,706 | 0.222789 → 0.228353 | +0.005564 [+0.000250, +0.010807] | 28.74% → 29.93% | 385 → 383 |
| 2,877 · Incoming | 854 | 0.213685 → 0.214762 | +0.001077 [−0.006153, +0.008257] | 26.82% → 27.91% | 205 → 203 |
| 128 · All | 1,521 | 0.244014 → 0.263284 | +0.019270 [+0.014007, +0.024766] | 59.07% → 62.94% | 422 → 434 |
| 128 · Incoming | 724 | 0.236956 → 0.250622 | +0.013665 [+0.006230, +0.021246] | 58.18% → 61.35% | 193 → 206 |

On **2,877 · All**, NDCG improved for **603** buyers, tied for **599**
and fell for **504**. The mean gain cleared 0.003, its lower bound was
positive, and the Incoming mean improved, although its interval includes
zero. Recall rose by 0.011934 [0.007710, 0.016282], clearing the −0.005
lower-bound requirement. Clipping each buyer’s lists to equal length
gave +0.011927. **Discovery failed:** 81 buyers gained a first-time match
in ten and 83 lost their last one. There were 69 more repeat hits and
12 fewer first-time hits. At 50, first-time matches reached 995 buyers
instead of 973. That deeper cutoff was not the decision rule.

The [six reports per case](results/native-buyer-bm25.json) include MAP,
coverage and separate hits at both cutoffs. The [paired results](results/native-buyer-bm25-effects.json)
use 10,000 buyer resamples with seed 42 and ties within 10⁻¹². Intervals
condition on this previously studied period and these graphs. The other
comparisons help explain the result: replacing the counts with ones
**only at fit** reduced full-catalog All NDCG to 0.21015. Peer votes
found more of the basket at 50 (31.04%). Adding TF-IDF by equal-weight
reciprocal rank fusion raised both graphs’ NDCG but reduced the number
of buyers with a first-time hit in ten to 280 and 275 respectively.

**Costs ↓ · All.** Apple M5 Pro, 64 GiB, macOS 26.4.1, Rust 1.100.1
release, inference only, `RAYON_NUM_THREADS=1`. Each [guarded pair](results/native-buyer-bm25-costs.json)
used two fresh serial processes. Verify one warm-up pair, then take six
alternating pairs per catalog, starting with cosine. All 28 processes
matched their graph and batch hashes, with zero deferrals or discarded
commands. Δ is the median of the six within-pair differences.

| Products · queries | Measure ↓ | Cosine | BM25 | Paired Δ | BM25 lower |
| --- | --- | ---: | ---: | ---: | ---: |
| 2,877 · 3,602 | Graph ms | 34.9397 | 40.1079 | +2.5671 | 2/6 |
| | Batch ms | 8.4158 | 7.8480 | −0.3195 | 3/6 |
| | Wall ms | 62.6243 | 67.6145 | +3.7641 | 2/6 |
| | Exit peak bytes (MiB) | 13,279,232 (12.664) | 13,008,896 (12.406) | −360,448 | 3/6 |
| 128 · 3,351 | Graph ms | 0.8090 | 0.9470 | +0.0591 | 2/6 |
| | Batch ms | 2.0489 | 1.9165 | −0.0846 | 5/6 |
| | Wall ms | 9.6345 | 10.0359 | +0.3981 | 2/6 |
| | Exit peak bytes (MiB) | 5,586,944 (5.328) | 5,865,472 (5.594) | +303,104 | 2/6 |

Graph and batch times cover construction and whole-cohort retrieval
separately. Wall time through exit includes CSV input, text and history
preparation and checksums. Timed workers stop at the cutoff without
scoring future purchases. Both graphs occupy **252,816 logical bytes**
on the larger catalog and **11,272** on the smaller one. Peak RSS includes
the entire process. The two methods return different answers.

**August–September rehearsal.** The [native release worker](native/buyer_bm25.rs)
scored four fixed graphs and two text hybrids on each of four cases.
Move the cutoff to day 243, keeping the cohort rules and 61-day horizon.
The [rehearsal lock](results/native-buyer-bm25-lock.json) was published at
`1aa77f1` before running the October comparison.

| Products | Shoppers | Buyers | BM25 links | Returned scores | BM25 NDCG@10 ↑ | BM25 recall@50 ↑ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 128 | All · 2,920 | 1,161 | 1,280 | 101,617 | 0.314761 | 65.28% |
| 128 | Incoming · 1,460 | 586 | 1,280 | 51,963 | 0.312120 | 64.44% |
| 2,877 | All · 3,138 | 1,290 | 28,717 | 147,257 | 0.262706 | 34.12% |
| 2,877 | Incoming · 1,569 | 660 | 27,558 | 73,866 | 0.241816 | 31.17% |

The [independent reference](implicit-bm25.py) fits `implicit` 0.7.3
`BM25Recommender` in float64 with `K` equal to the catalog width, `K1=1.2`,
`B=0.75` and one thread. This gets every link before applying a common
selection rule. Drop the diagonal, keep positive f32 links and resolve
ties by smaller product ID. Multiply the ten-link graph by original counts
in ascending source ID order, rounding each product and sum to f32.
The [August hashes](results/implicit-bm25-243.json) matched all **58,835
links** and **374,703 recommendation scores**. The [October hashes](results/implicit-bm25-304.json)
matched all **59,113 links** and **431,582 scores**. These are checks of
the weighting and retrieval rules, not library defaults or speed.

**Replay.** The four compressed traces contain 62,574 ordered lists and
2,707,326 ranked IDs:
[128 All](results/native-buyer-bm25-128-all.json.gz),
[128 Incoming](results/native-buyer-bm25-128-incoming.json.gz),
[2,877 All](results/native-buyer-bm25-2877-all.json.gz) and
[2,877 Incoming](results/native-buyer-bm25-2877-incoming.json.gz).
`--archive` checks every list, the 56 paired intervals and all process
measurements offline. Add `--json` to read the full summaries.

```sh
# Offline, no Python or full-catalog download needed.
cargo xtask buyer-bm25 --archive
cargo xtask buyer-bm25 --check-lock benchmarks/results

# Fresh study on Unix: replace EXAMPLE with the printed directory suffix.
cargo xtask retail --all-items
cargo xtask buyer-bm25
cargo xtask buyer-bm25 --score runs/buyer-bm25.EXAMPLE
cargo xtask buyer-bm25 --time runs/buyer-bm25.EXAMPLE
cargo xtask buyer-bm25 --archive runs/buyer-bm25.EXAMPLE

# Optional independent reference. Use 304 and a new file for October.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-project --python 3.12.16 \
  --with implicit==0.7.3 --with numpy==2.5.5 --with scipy==1.18.1 \
  python -B benchmarks/implicit-bm25.py 243 runs/reference-243.json
```

### History without a dense graph

The [20 trials](results/native-window.json) use the same machine,
profile and window. Before `ed1361f`, `PurchaseLog::window` always
computed the dense product similarities. A matched local Rust worker
timed the call against `02003e2` and the deferred implementation, alternating
order over five rounds. Every shopper ID, purchase-day count and label
matched. Hash each `u64` shopper ID followed by the history and label rows
in the same little-endian format as candidate retrieval.

| Products | Window ↓ | Wall ↓ | Process peak ↓ |
| --- | ---: | ---: | ---: |
| 128 · before → deferred | 2.36 → 1.96 ms | 9.39 → 8.14 ms | 6.06 → 6.05 MiB |
| 2,877 · before → deferred | 21.02 → 5.28 ms | 40.15 → 23.63 ms | 47.84 → 16.22 MiB |

The medians include all runs, including the 363 ms first deferred wall
time. [Compare the charts](../docs/related.md#when-you-only-need-history).
The [current window example](../examples/window.rs) reproduces both
output digests. `--with-pairs` builds the table just after the split,
inside the timer. That flag measures the extra work on the current build;
the archive used separate binaries.

### Hybrid retrieval

```sh
cargo xtask hybrid
cargo xtask retail --all-items
cargo xtask hybrid data/shopping/retail-full
```

The [archive](results/native-hybrid.json) contains 54 fresh release
processes at `a3f7e7e`, Rust 1.100.1, macOS 26.4.1, Apple M5 Pro, one
CPU thread, without default features. Use the [same two catalogs](#candidate-retrieval).
For each catalog, build histories before days 121, 182 and 243. Count
distinct purchases over the following 61 days. April–May and June–July
are training windows for the neural model; August–September is validation.
The study does not score October–November.

1. **Text** combines product descriptions weighted by purchase days,
   normalizes profiles and retrieves by cosine. **Buyers** builds ten
   outgoing links per product with `presence_neighbors(10, 1, ...)`,
   then weights the links by purchase days. Both keep up to 50 positive
   scores per shopper. **Hybrid** runs both, sums votes `1 / (60 + rank)`
   with one-based ranks, then keeps up to 50. Smaller IDs break ties.
2. Run three rounds of **text → buyers → hybrid** per window, rotating
   the first method. Check the shopper/history/label digest across
   methods and the full outcome within method. Each input digest in
   `hybrid.inputs` must equal the standalone candidate digest, including
   every float32 score. Report medians independently, keeping all runs.
3. In another process per window, truncate the hybrid to each shopper’s
   text length, then separately to their buyer-graph length. Keep the
   same labels and check the untrimmed hybrid against the timed runs.
   The two controls match the number of candidates a ranker would see.
   They do not equalize retrieval time.

<p align="center">
  <img width="48%" src="../docs/assets/benchmark-hybrid-matched.svg" alt="Validation recall for text, hybrid trimmed to text lengths, untrimmed hybrid: 128 items 74.13%, 75.79%, 76.77%; 2,877 items 31.58%, 35.96%, 35.96%. Higher is better.">
  <img width="48%" src="../docs/assets/benchmark-hybrid-rank.svg" alt="128 products, before and after RankNet: text 0.4560 to 0.5119, buyers 0.2979 to 0.4568, hybrid 0.3851 to 0.5127. Higher is better.">
</p>

| August validation | Recall@50 ↑ | Coverage@10 | Retrieval ↓ | Wall ↓ | Peak RAM ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 · text | 74.13% | 100.00% | 11.25 ms | 49.21 ms | 7.97 MiB |
| 128 · buyers | 63.81% | 99.22% | 8.27 ms | 49.03 ms | 7.20 MiB |
| 128 · hybrid | 76.77% | 100.00% | 28.25 ms | 73.61 ms | 10.44 MiB |
| 2,877 · text | 31.58% | 77.79% | 111.84 ms | 225.80 ms | 21.27 MiB |
| 2,877 · buyers | 33.16% | 64.72% | 157.50 ms | 291.81 ms | 19.67 MiB |
| 2,877 · hybrid | 35.96% | 73.86% | 320.81 ms | 463.34 ms | 24.22 MiB |

- **Recall** averages over buyers with a positive label. **Coverage** is
  the share of products present in any top ten, including lists for
  nonbuyers. Higher means wider exposure. [Compare hits and coverage](../docs/hybrid.md#what-counts-as-a-win).
- **Retrieval** starts after CSV input, catalog TF-IDF and history setup.
  Unlike the earlier layout study it includes profile construction and
  index transposition for text. It includes graph construction for buyers.
  Hybrid includes both and fusion. Compare within a study. The three
  expanded hybrid runs took 527.52, 320.81 and 201.97 ms.
- **Wall** includes process startup, setup, retrieval, checksumming,
  evaluation, JSON output and exit. **Peak RAM** is process peak RSS at
  exit. Timings and RAM exclude length controls and neural reranking.

An independent Rust calculation used buyer bitsets, direct description
dot products and full sorts. All **2,066,444** retrieved IDs and scores
matched. It also reproduced the two matched-length comparisons per window,
relevance metrics and distinct-product counts. For `compact_rerank`, use
the [hybrid worker](../examples/README.md#combine-text-and-purchase-history)
with `--model` for each method. The same seed-42 checkpoint as the
[retail study](results/native-retail-604eb12.json) reranked each pool.
Sorting the full-catalog predictions within each pool reproduced the
metrics for 86,875 displayed slots across the three methods.

### Reusing a hybrid index

```sh
cargo xtask index
cargo xtask retail --all-items
cargo xtask index data/shopping/retail-full
```

The [index archive](results/native-index.json) records 54 fresh release
processes at `e69a303`, Rust 1.100.1, macOS 26.4.1, Apple M5 Pro, without
default features. Use the August validation histories and the [hybrid
rule](#hybrid-retrieval) above. No training, reranking or length controls.

1. Per catalog run nine rounds, rotating which of **matrices → serial →
   parallel** starts each round. All three retain the same product vectors,
   transpose and graph. Matrices uses one thread to compute separate CSR
   lists before fusion. Serial and parallel use `HybridIndex::search` to
   combine results per shopper with one and four threads, respectively.
   All return a complete CSR pool. Only query processing runs in parallel.
2. Per process time **build** after input, TF-IDF and history preparation.
   Include the ten-link graph, transpose and pool creation. Time the
   **first** full search and three more passes separately. Each includes
   profiling shoppers, two searches, fusion and collecting scores.
   Stop each timer before hashing and release each result before the next.
   Evaluate only the last pass, after stopping its timer.
3. Compute **build + first** from each process’s two measurements.
   **Repeat** is the median of that process’s last three searches.
   **Wall** includes startup, input, build, all four searches, validation,
   JSON and exit. **Peak RAM** is process peak RSS measured at exit.
   Report each column’s median across nine processes, retaining all trials.

| Products · method | Build ms ↓ | First ms ↓ | Build + first ms ↓ | Repeat ms ↓ | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 · matrices | 1.39 | 18.35 | 19.74 | 17.55 | 102.97 | 11.02 |
| 128 · serial | 1.38 | 15.17 | 16.34 | 14.34 | 90.80 | **7.25** |
| 128 · parallel | 1.40 | 5.48 | **6.95** | **4.82** | **51.84** | 8.20 |
| 2,877 · matrices | 70.19 | 126.00 | 196.19 | 152.35 | 776.52 | 26.52 |
| 2,877 · serial | 106.76 | 189.44 | 300.02 | 199.78 | 1,100.71 | **18.33** |
| 2,877 · parallel | 118.65 | 75.99 | **194.65** | **63.19** | **554.15** | 20.20 |

<p align="center">
  <img width="48%" src="../docs/assets/benchmark-index-reuse.svg" alt="Repeat search ms, matrices, serial, parallel. 128 products: 17.55, 14.34, 4.82. 2,877 products: 152.35, 199.78, 63.19. Lower is better.">
  <img width="48%" src="../docs/assets/benchmark-index-ram.svg" alt="Peak MiB, matrices, serial, parallel. 128 products: 11.02, 7.25, 8.20. 2,877 products: 26.52, 18.33, 20.20. Lower is better.">
</p>

The parallel repeat took **58.5% less time** than matrices on 2,877
products by ratio of medians. It was fastest in seven rounds, slowest
in rounds 2 and 4, and ranged from 30.65 to 279.39 ms. Build + first
differed by just 1.54 ms at the median. Even the shared build work
varied widely. [Inspect each round](../docs/indexing.md#compare-nine-rounds)
before choosing a thread count. These full-batch timings do not measure
single-request tails.

All four passes per process matched the August hybrid digests:
**129,538** scores per compact pass and **156,550** per expanded pass,
**30,897,504** ID/score pairs across 216 passes. `cargo xtask charts`
checks the original population and candidate hashes, full quality and
exposure reports, rotating order, timers and exit peaks. It reconstructs
index bytes from the [text vectors](results/native-candidates.json),
their transpose and the [graph](results/native-related.json): 23,472
and 494,480 logical CSR bytes. Process RAM includes other allocations.

### Warm requests from new shoppers

Read the published timings offline or measure a fresh run:

```sh
cargo xtask requests --archive 2877 --deadline-us 100
cargo xtask requests --deadline-us 20
cargo xtask requests data/shopping/retail-full
```

The [archive](results/native-requests.json) includes 128 fresh release
processes at `6c70879` on an Apple M5 Pro, macOS 26.4.1, Rust 1.100.1,
`--no-default-features`. Individual durations:
[128 products](results/native-requests-128.jsonl.gz) ·
[2,877 products](results/native-requests-2877.jsonl.gz).

| Products | Shoppers/call | Method | p50 µs ↓ | p99 µs ↓ | Shoppers/s ↑ | Peak MiB ↓ |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 128 | 1 | Serial | 2.83 | 6.54 | 340,098 | 9.41 |
| 128 | 1 | Session | 2.27 | 5.75 | 423,093 | 9.42 |
| 2,877 | 1 | Serial | 14.85 | 40.67 | 62,485 | 22.17 |
| 2,877 | 1 | Session | 13.65 | 38.40 | 68,109 | 22.17 |

For batches of four, parallel had higher p50 than a session on 128
products (**14.02 vs 9.23 µs**) but lower p50 on 2,877 (**41.73 vs
56.25 µs**). On the larger catalog, **988 of 100,416** parallel calls
took longer than 100 µs. [Try a different deadline](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/requests.html#try-a-deadline)
or [inspect all 16 results](../design/request-times.md).

Use the same [August window](#reusing-a-hybrid-index), with a different
graph. For each catalog separately, even-numbered shoppers supply the
ten-link graph. Odd-numbered shoppers supply the requests. They have
prior purchases, but none contributed to the graph. IDs are local to
each extraction. The catalog still uses product text known before
April. August and September purchases are validation labels only.

1. `serial` calls `search_each` once per request. `session` calls
   `HybridSession::search` for each shopper, keeping one workspace
   across requests. `parallel` calls `search_each` with four threads
   for batches of four and sixteen. One row always runs on the caller.
2. Use eight fresh processes per round, one per method and batch size.
   Over eight rounds each case occupies each position once. Each
   ordered pair of different cases occurs once in adjacent positions
   within a round. Each worker loads the CSVs and builds its own index.
3. Warm up on one sweep through the incoming rows, wrapping to fill
   the last batch. Restart at row zero. Time **32 complete passes**,
   wrapping between passes so all requests have the same batch size.
   Every incoming shopper appears exactly 32 times, including those
   with no later purchase. All measurements use the same ID order.
4. Start the request timer **after** preparing a CSR batch. Include
   profile construction, text and graph searches, rank fusion and
   copying up to 50 best-first `(ID, score)` pairs per shopper into
   reusable buffers. Stop before comparing every returned list with
   the separately materialized matrix products. No neural reranking.
5. Each process reports nearest-rank percentiles for complete requests.
   Shoppers/s uses the sum of timed intervals. Process wall time covers
   loading, reference calculations, warm-up, input assembly, searches,
   checks, serialization and exit. Peak RAM covers that whole worker.
   Report the median of eight process values for each column, averaging
   the two middle values. Preserve slow rounds. The archive reports peak
   RSS measured at process exit. Without exit counters the tool uses
   worker peaks when available.
6. `--deadline-us N` counts durations **≤ N × 1,000 ns** across all
   eight rounds. Unlike the per-process percentiles, the percentage is
   a ratio of counts. Use `--from-run runs/requests.YOUR_RUN` to change
   the deadline without running another benchmark.

The [supervisor](../xtask/src/compare/requests.rs) checks input, graph
and output digests, ranking and exposure across all 64 processes.
It reads back `samples.jsonl.gz` in trial order to reproduce every
duration summary in `study.json`. Each compressed record contains the
round, method, batch size and the raw `ns` array in request order.

An independent Rust check reconstructed the earlier purchase days,
buyer overlaps with bit sets, TF-IDF profiles and both dense score
rows. Full sorts reproduced all **65,345** and **78,267** ranked pairs
per pass, the graph and query digests, and ranking and exposure at
10 and 50. Workers checked **294,117,376** timed ID/score pairs across
**2,277,808 requests**. A direct scan also verified all 3,712 round
counts at the explorer’s 29 deadlines, including 50,177 exact ties.
`cargo xtask charts` rechecks the archives, medians, charts,
[deadline counts](../design/request-deadlines.json) and table offline.

### Adaptive hybrid selection

[Explore the six pairs](../docs/shelves.md) or run the offline check:

```sh
cargo xtask request-speed --archive
```

This compares the pre-change `requests` example (commit `305b1d9`)
with adaptive selection on the **same** Retail-full inputs as above.
The earlier eight-round study supplies identities, not timing controls.
The 2,877 products and 1,569 odd-numbered queries produce 78,267 scores
per pass. Timings use the same 32 passes, method boundaries and full
matrix check. For session × 1, serial × 4, parallel × 4 and parallel × 16
in turn, exclude one pair, then alternate which executable runs first
for six pairs. The 56 processes contributed 941,400 measured requests
plus 156,900 in excluded processes, separate from in-worker warm-up.
Apple M5 Pro, macOS 26.4.1, Rust 1.100.1; release, inference-only.

For a new comparison, build `cargo build --release --locked
--no-default-features --example requests` in a separate checkout at
`305b1d9`. Pass that worker’s path to the current checkout:

```sh
cargo xtask retail --all-items
cargo xtask request-speed --previous ../before/target/release/examples/requests --directory data/shopping/retail-full
cargo xtask request-speed --archive runs/request-speed.YOUR_RUN
```

The [driver](../xtask/src/compare/requests/speed.rs) checks input and
executable hashes before and after timing. The [manifest](results/native-request-speed.json)
stores process order, summaries and the [raw trace](results/native-request-speed.u64.gz)
digest. Read gzip as little-endian u64 nanoseconds in sample order,
`trial.calls` values per sample, including round zero. Replay checks
every sample, including the process peak at exit. The median paired
change is the median of six **within-pair differences**.

Session p50 fell **14.83 → 7.83 µs** and p99 **49.73 → 26.00 µs**.
All 24 pairs improved p50, 23 improved p99. Four-shopper batches
used more peak RAM in all six pairs: median paired **+0.297 MiB**
serial, **+0.203 MiB** parallel. [Time](../design/shelves-time.md),
[throughput and RSS](../design/shelves-cost.md), [paired changes](../design/shelves-pairs.md).

An independent Rust replay checked all durations, hashes, schedule,
summaries and wins. A separate materialized-product comparison on
128 and 2,877 products matched 121,160 lists (11,972,947 scores) with
both session and parallel search, five list lengths, four weight
pairs and both settings of the seen-item mask. See the
[block exclusion proof](../proofs/Hybrid.lean).

### Cost of separate shopper inputs

Does adding [`HybridQuery`](../examples/hybrid_query.rs) slow down calls
that still use one history? Repeat the [paired request comparison](#adaptive-hybrid-selection)
with `50155a3` as the earlier build and `e2d859e` as the new one. Same
host, 56 processes, 941,400 measured calls, 2,877 products and 1,569
incoming shoppers. Each process checked 32 passes against independently
materialized sources. The [protocol](hybrid-age-protocol.md#time-and-ram)
sets thresholds of 5% of the earlier session p50 and p95, and 1 MiB
of peak RAM. These are investigation thresholds, not equivalence tests.

```sh
cargo xtask request-speed --archive benchmarks/results/hybrid-compat
```

Session p50 moved **7.521 → 7.604 µs**, p95 **16.834 → 16.916 µs**.
Median paired increases were **0.104 µs** and **0.062 µs**. Session
peak rose by a paired **0.180 MiB** and increased in all six pairs.
No threshold was crossed. The [four comparisons](../design/query-compat.md)
include win counts, with one win for each pair in which the new build
had the lower value. Replay verifies the [manifest](results/hybrid-compat/native-request-speed.json)
and [nanoseconds](results/hybrid-compat/native-request-speed.u64.gz).

For the new scoring inputs, an independent dense Rust check used 34
synthetic cases at each of 511, 512, 513 and 2,877 items. It matched
651,953 ID and score-bit pairs across legacy, batch, four-thread
streaming and reused-session calls, including disjoint masks, signed
scores and ties. The [property test](../src/matrix/sparse_product/hybrid.rs)
also checks the exact output limit against dense products.

### Which hybrid query should use purchase age?

**Keep Count as the starting point.** The [protocol](hybrid-age-protocol.md)
compares four ways to query one index:
Count uses distinct purchase days in both searches; Both gives recent
days more weight in both; Text and Buyers change only the named search.
The [example](../examples/hybrid_query.rs) uses the bundled data. The
[study worker](native/hybrid_age.rs) also tests the 2,877-product catalog
and incoming shoppers. Incoming means an odd shopper ID and a graph
built solely from even IDs. A shopper can have a history without having
contributed any links.

```sh
cargo xtask hybrid-age --archive
```

This verifies the [lock](results/native-hybrid-age-lock.json),
[October–November results and process records](results/native-hybrid-age.json)
and [paired effects](results/native-hybrid-age-effects.json) offline.
[Explore the changes](../docs/hybrid-age.md#change-one-search) or check
the [replay code](../xtask/src/compare/hybrid_age/replay.rs).

**Data.** UCI Online Retail, CC BY 4.0. The [fixed extracts](decay-protocol.md#data-and-clock)
have 302,614 and 79,150 distinct shopper–product–day rows. Use only
earlier orders for histories, 60-day half-life weights and ten-link
presence graphs. The pre-April product descriptions yield 1,808 and
233 TF-IDF terms. Fuse two lists of up to 50 positive results by equal
reciprocal rank votes with constant 60. Leave repeats eligible. No
additive bonus, model training or reranking. The catalogs overlap, as
do the two populations. Product IDs are local to each extract.

| Products | Design | Graph rows | Queries | Buyers | Labels | Scores per rule | Shopper lists | Warm calls |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 2,877 | All | 3,602 | 3,602 | 1,706 | 47,453 | 179,733 | [JSON](results/native-hybrid-age-2877-all.json.gz) | [ns](results/native-hybrid-age-2877-all.u64.gz) |
| 2,877 | Incoming | 1,801 | 1,801 | 854 | 23,285 | 89,858 | [JSON](results/native-hybrid-age-2877-incoming.json.gz) | [ns](results/native-hybrid-age-2877-incoming.u64.gz) |
| 128 | All | 3,351 | 3,351 | 1,521 | 11,327 | 149,465 | [JSON](results/native-hybrid-age-128-all.json.gz) | [ns](results/native-hybrid-age-128-all.u64.gz) |
| 128 | Incoming | 1,676 | 1,675 | 724 | 5,343 | 75,417 | [JSON](results/native-hybrid-age-128-incoming.json.gz) | [ns](results/native-hybrid-age-128-incoming.u64.gz) |

**Primary result: Both minus Count, all shoppers, 2,877 products.**
With the 1 October cutoff, use distinct purchases over the next 61
days. This period had been used for other comparisons. Include every
buyer’s full set of purchases in recall and the ideal ranking. Average
over buyers; include non-buyers in exposure and timing. The 95%
intervals use 10,000 paired buyer bootstrap samples with SplitMix64
state 42. These intervals condition on the graph and period.

| Metric ↑ | Count | Both | Paired change [95% interval] | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| NDCG@10 | 0.26092 | 0.26039 | −0.00053 [−0.00573, +0.00468] | 445 / 816 / 445 |
| Recall@50 | 30.35% | 30.71% | +0.36 pp [−0.10, +0.83] | 366 / 1,009 / 331 |

Four of five quality criteria failed: the NDCG change was below +0.003,
the lower bound was below zero, buyers with a first-time hit@10 fell
from 280 to 276 (50 gained, 54 lost), and incoming NDCG changed by
−0.00660. Recall cleared its −0.5 percentage point lower-bound threshold.
Every pair of lists had the same length under Count and Both. The
matched-length comparison is identical.

**Diagnostic:** Text gained **0.88 percentage points** of recall@50
[+0.53, +1.27] with **203 extra repeat hits** and **one fewer new hit**.
It lost **0.72 points** [−1.18, −0.26] on the smaller catalog. Neither
mixed rule can replace the primary test after seeing results.

[Scores and hits](../design/hybrid-age-scores.md) ·
[Paired intervals](../design/hybrid-age-pairs.md) ·
[Inactivity](../design/hybrid-age-gaps.md) ·
[First-time matches](../design/hybrid-age-changes.md) ·
[Exposure](../design/hybrid-age-exposure.md)

**Time and RAM ↓.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, one CPU
caller. For each population and workload, exclude one fresh process per
rule and use eight balanced four-rule rounds. Batch wall and peak RSS
cover launch through exit, including parsing, feature extraction, graph
and index construction, retrieval and checksums. Exclude label evaluation.
Time individual requests separately: one untimed pass, then ten passes
with query rows and index ready. Include copying the top 50. The files
above store little-endian u64 nanoseconds in process and request order,
including the excluded workers. Compute nearest ranks per process.

| 2,877 · All | Count median | Both median | Median paired change | Lower with Both |
| --- | ---: | ---: | ---: | ---: |
| Wall ms ↓ | 108.530 | 107.816 | −0.515 (−0.47%) | 5/8 |
| Warm p95 µs ↓ | 22.730 | 23.083 | +0.188 (+0.80%) | 1/8 |
| Peak bytes ↓ | 21,495,808 | 23,887,872 | +2,392,064 (+2.28125 MiB) | 0/8 |

Both stayed within the paired limits of +10% for wall and p95 and
+3 MiB for peak. The extra sparse matrix held 1,332,488 logical bytes.
Incoming selects 653,792 bytes from it. The smaller catalog uses 323,296
and 164,752 bytes respectively. Each matrix has a separate 64 MiB limit.
Ranges and paired changes: [Both](../design/hybrid-age-times-both.md),
[Text](../design/hybrid-age-times-text.md), [Buyers](../design/hybrid-age-times-buyers.md).

**Reproduce.** The [plan](hybrid-age-protocol.md) was committed in
`8e20e7a` and the lock in `15765f5` before final scoring.
The [lock](results/native-hybrid-age-lock.json) captures all three
April–September rehearsal windows, two catalogs and both cohorts before
testing on October–November. No parameter selection. The 48 pools contain
4,371,204 product scores. All match separately materialized sources.
Count matches the earlier August window, graph and candidate hashes,
including all 156,550 full-catalog scores and the 78,267 incoming scores.
An independent dense Rust calculation matched all 64 scored and ordered
pool hashes across the four cutoffs (6,349,096 product scores), including
1,977,892 final positions. Independent checks also matched 600 paired
effect values, 288 process records, 3,754,440 call durations (3,337,280
in measured workers), 96 cost comparisons and the eight decision checks.
Replay rejected 16 altered archives and kept missing peak readings null.

```sh
cargo xtask retail --all-items
cargo xtask hybrid-age
```

Use the printed rehearsal directory in place of `runs/hybrid-age.ABC123`.
The worker hash must stay the same from rehearsal through collection.
Collection creates fresh files. Replay rechecks them without retiming.

```sh
cargo xtask hybrid-age --check-lock runs/hybrid-age.ABC123
cargo xtask hybrid-age --collect runs/hybrid-age.ABC123
cargo xtask hybrid-age --replay runs/hybrid-age.ABC123
```

### Recommend what is in stock

If two searches vote on the next product, **when** should we remove an
unavailable item? Restricting both searches filled far more places in
the list, but the top-ten result was inconclusive. [Follow a buyer](../docs/hybrid-stock.md#follow-a-buyer)
or replay the [audited answers and clocks](results/native-hybrid-stock.json.gz)
without downloading the purchase data:

```sh
cargo xtask hybrid-stock --archive
cargo xtask hybrid-stock --archive --json
```

**Inputs.** The [protocol](hybrid-stock-protocol.md) was committed in
`ebf9c93` before the SDK change. Use D. Chen’s [UCI Online Retail](https://doi.org/10.24432/C5BW33)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The [two extracts](decay-protocol.md#data-and-clock) have 79,150 and
302,614 distinct shopper–product–day rows. Product descriptions were
known before April 2011. The catalogs overlap and have local IDs.
Mark every fourth ID starting at zero as available: 32 of 128 or
720 of 2,877 products. This is a simulated stock list.

Rehearse both sizes on August–September 2011, then evaluate on
October–November. These periods were used in earlier studies. At each
cutoff, shoppers with even IDs supply the graph; odd IDs with a history
are the incoming shoppers. Use earlier orders only for both. Link each
product to up to ten others by shared buyers (minimum support one).
Use TF-IDF on descriptions with at most 16,384 terms, count distinct
purchase days in both queries, and apply separate 64 MiB logical
budgets to the sparse operations and the combined index.

**Methods.** Exclude already purchased products before either search
selects its 50 highest positive scores. Keep their contribution to the
profile. Add equal votes `1 / (60 + rank)` with rank starting at one
and smaller IDs first on ties. **After** drops unavailable products
from the fused 50 without refilling. **Within** restricts each source
to available IDs before deciding the ranks and adding votes.

**Primary comparison: 2,877 products, October–November.** For 854
returning buyers, count all 23,285 distinct later purchases in the
61-day window, even though only 3,553 were available and unseen. An
empty result scores zero. Average across buyers, using 10,000 paired
bootstrap draws shared across metrics (SplitMix64, seed 42, ascending
buyer ID). Intervals condition on this catalog, graph and window.

| Metric ↑ | After | Within | Within − After [95% interval] | Better / tied / worse |
| --- | ---: | ---: | ---: | ---: |
| NDCG@10 | 0.046371 | 0.048211 | +0.001839 [−0.000840, +0.004448] | 118 / 646 / 90 |
| Recall@50 | 0.019044 | 0.041468 | +0.022424 [+0.019132, +0.026234] | 308 / 546 / 0 |

The NDCG interval crosses zero, missing the planned criterion for a
positive top-ten claim. Across all 1,801 incoming shoppers, After
showed 22,507 products (672 distinct IDs), Within 89,042 (717 distinct).
**Post-hoc check:** display the shorter of the two lengths for each
buyer, keeping the original votes. Recall ↑ was **0.019044 → 0.019752**
(Δ +0.000709 [−0.000735, +0.002198]). Most of the recall difference
was in the additional positions.

[All four populations](../design/hybrid-stock-scope.md) ·
[Scores and intervals](../design/hybrid-stock-scores.md) ·
[List coverage](../design/hybrid-stock-lists.md) ·
[Equal-length recall](../design/hybrid-stock-matched.md)

**Costs for different answers.** Apple M5 Pro, macOS 26.4.1, Rust
1.100.1, release without default features, one CPU caller. In each
October workload, run separate throughput and latency processes,
one warm-up pair then six alternating pairs per clock. Each process
makes one first call, checks every answer, then times ten passes.
Include row access, both searches, voting, filtering and output to the
same size reusable buffer. Across both workloads there are 417,120
measured calls per clock. Use nearest ranks per latency process.
Wall time and peak RSS cover the throughput process through exit,
including CSV loading, index construction and verification.

| Products | Warm µs/shopper ↓ | Paired change | Within faster | p99 µs ↓ | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 3.07 → 1.65 | −44.18% | 6/6 | 7.69 → 4.94 | 62.68 → 36.85 | 6.117 → 6.062 |
| 2,877 | 11.18 → 15.00 | +33.74% | 0/6 | 23.37 → 30.98 | 264.70 → 336.81 | 16.555 → 16.539 |

Entries are medians, After → Within. Subtract inside each pair before
taking the median change; divide by the After median for percentages.
On 2,877 products, the shared index had 487,376 logical bytes, the ID
list 2,880. Retained caller capacity fell 36,324 → 23,104 bytes. Peak
RSS was 17,358,848 → 17,342,464 bytes, lower in three of six pairs.
Missing peak counters stay null.

[Throughput](../design/hybrid-stock-warm.md) ·
[Latency](../design/hybrid-stock-latency.md) ·
[Load and setup](../design/hybrid-stock-startup.md) ·
[Bytes](../design/hybrid-stock-bytes.md) ·
[Paired costs](../design/hybrid-stock-process.md)

**Verification.** The [full-width Rust calculation](native/hybrid_stock/oracle.rs)
checked the batch, streaming and resident APIs. An independent Python
reconstruction from the CSVs matched all 294,343 displayed IDs and f32
scores across 6,505 shopper lists per method. Separate checks covered
the four archive bindings, buyer metrics, intervals, 56 retained
processes and first-clear scheduling. The [build guard](story-filter-isolation.md)
rejected one partial pair after detecting Cargo in the first full-catalog
latency round. We kept the first clear attempt in each slot. The guard
checks process names at boundaries and can miss shorter jobs.

For a fresh comparison on a quiet Unix machine:

```sh
cargo xtask retail --all-items
cargo xtask hybrid-stock --full data/shopping/retail-full --guard-builds
```

Use the printed directory as the argument to `--archive` to replay that
run. The [replay code](../xtask/src/compare/hybrid_stock.rs) checks the
original window, graph and query digests against the [requests](results/native-requests.json)
and [hybrid age](results/native-hybrid-age.json) records.

### Fill a recommendation list

[Run the three Retail comparisons on a quiet machine or a GitHub-hosted runner](retail-runner.md).

[Follow the shopping bag](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/dense-filter.html#find-the-bag) ·
[Frozen plan](dense-filter-protocol.md) · [Worker](native/dense_filter.rs) ·
[Exhaustive sort](native/dense_filter/oracle.rs) · [Offline replay](../xtask/src/compare/dense_filter.rs)

What if we recommend recently sold products the shopper has never
tried? **After** finds the global top 50 by cosine similarity, then
removes ineligible items. **Within** finds the best 50 among eligible
items. At the same precision, every surviving ID and score is identical
and in the same order. The gain comes entirely from filling empty places.

```sh
cargo xtask dense-filter --archive
cargo xtask dense-filter --archive --json > dense-filter.json
```

**Inputs.** We committed the plan in `5fc0956` before adding the search
API. We used D. Chen’s [UCI Online Retail](https://doi.org/10.24432/C5BW33)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The [extraction](../examples/README.md#retrieve-candidates-from-a-larger-catalog)
keeps 302,614 distinct shopper–product–day purchases for 4,277 shoppers.
The 2,877 products and their descriptions were known before 1 April 2011.
Check the two [CSV hashes](decay-protocol.md#data-and-clock).

Rehearse on 1 August 2011 (day 243), then evaluate on 1 October (day
304). These periods appeared in earlier studies. Use every shopper
with earlier purchases. Active means sold at least once in the previous
seven days. This approximates a recent assortment; the data do not
measure stock. Subtract the shopper’s full history from that set.
Even the shortest eligible lists had 627 and 636 items respectively.

| Cutoff | Queries | Active | Eligible pairs | Returning buyers | Eligible / all labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| August | 3,138 | 1,363 | 4,169,644 | 1,290 | 15,140 / 33,459 |
| October | 3,602 | 1,551 | 5,447,715 | 1,706 | 25,731 / 47,453 |

**Vectors.** Fit TF-IDF to catalog descriptions (16,384 term limit,
1,808 columns). Sum the product vectors in ID order, weighted by the
number of earlier days each shopper bought each product. Normalize
each sum. Use the same 64 MiB budget per matrix and keep the entire
catalog. No supervised training or selection between precisions.
Float32 widens both operands before multiplying, accumulating in
column order in f64. Int8 rounds each vector independently, with
halves away from zero, and uses integer dots. Keep zero scores and
break ties by smaller original ID.

**Outcome.** The main comparison uses Float32 in October–November.
Recall@50 ↑ rose **0.040407 → 0.066249**. The paired gain of
**+0.025842** (95% interval **[+0.023197, +0.028794]**) clears the
predeclared positive lower bound. Of 1,706 buyers, 634 improved, 1,072
tied and none lost a hit. All 3,602 lists were short with After.
Within filled all 50 places, giving 180,100 results instead of 86,924.
Of the 1,134 additional hits, four were in the first ten places.
NDCG@10 ↑ changed **0.051976 → 0.052127**. With Int8 the same two
policies gave recall@50 **0.040414 → 0.066059**. Within shared a mean
of 99.45% of IDs between precisions in August and 99.46% in October.

Each returning buyer counts once. Recall and ideal DCG include **every**
distinct product that buyer bought in the next 61 days, including
repeats and inactive items. Count an empty answer as zero. Use the
same 10,000 paired buyer resamples for the two metrics and two
precisions (SplitMix64, seed 42 per window). The 95% percentile
intervals estimate uncertainty in the mean paired difference under
buyer resampling within that window. They do not
measure uncertainty across time periods or stores.

[Scores, intervals and buyer counts](../design/dense-filter-scores.md) ·
[Results, short lists, zeros and coverage](../design/dense-filter-lists.md) ·
[Recall checks and precision](../design/dense-filter-checks.md)

**Descriptive follow-up.** After seeing the lists we inspected display
depths, precision and four example shoppers. In October Float32,
returning buyers received 39,351 → 85,300 suggestions. Mean precision@50 ↑
fell **0.038228 → 0.029555**, averaging hits divided by results actually
shown per buyer, with zero for empty lists. In the viewer each depth
reveals a prefix of the saved ranking; it never changes the search
limit. With both lists truncated to the same length for each buyer,
all IDs agree by the [prefix rule](../proofs/Within.lean).

**Cost.** The October worker uses a locked release build with
`--no-default-features`, one caller and one CPU thread. For each
precision, run the throughput clock and then the latency clock in
separate processes. Exclude one warm-up pair per clock, then alternate
six pairs with After first in round one. Report medians per side.
For paired changes subtract After from Within **inside** each round,
then take the median. The regression flags use increases above 5%
of the After median for warm time or p99, and above 1 MiB for peak RSS.

Prepare inputs, build the index, time a first call and check a complete
answer digest before the warm pass. Each pass visits all 3,602 shoppers
in order. Include looking up the profile and history, quantizing the
query for Int8, selecting, consuming and dropping each list. After
checks membership in two sorted lists. Within merges their difference
into one reusable vector, checks the IDs and scores 5,447,715 pairs
instead of 10,362,954. The two searches return different answers.

**Observed costs.** The first complete schedule ran on the original
Apple M5 Pro (18 CPUs, 64 GiB RAM, macOS 26.4.1, Rust 1.100.1).
Within won all six warm pairs and all six p99 pairs at each precision.
The percentage column uses the median paired difference divided by
the After median. No warm, p99 or peak increase crossed its threshold.

| Index | Warm µs/shopper ↓ | Paired warm Δ | p99 µs ↓ | Peak MiB ↓ | Paired peak Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 | 3,634.42 → 1,753.43 | −47.69% | 3,301.29 → 2,147.83 | 64.688 → 65.242 | +0.336 MiB |
| Int8 | 76.75 → 50.69 | −33.48% | 144.79 → 114.96 | 64.922 → 64.828 | −0.086 MiB |

[Paired time, throughput and peak RAM](../design/dense-filter-costs.md).
Use the throughput processes for startup, first call, warm ns/shopper ↓,
shoppers/s ↑, process wall time ↓ and peak RSS through exit ↓.
Take nearest-rank p50/p95/p99 ↓ within each latency process first.
Keep missing peaks and their flags null. The ID buffers occupy
12,408 → 24,816 bytes. Both policies share the same index size:
20,829,480 bytes for Float32 or 5,224,632 bytes for Int8. Both
workers prepare Float32 vectors before choosing the index type.

**Verification.** The [August](results/dense-filter-243.json.gz) and
[October](results/dense-filter-304.json.gz) traces store earlier purchase
counts, labels, active IDs, global rankings and eligible rankings.
An independent Python calculation from the CSVs matched the product
and shopper fingerprints and all **1,661,768** ID and f64 score pairs
across both precisions, windows and global/After/Within answers.
The [clock archive](results/dense-filter-clocks.json.gz) binds the plan,
worker digest, both answer fingerprints and raw attempts per precision.
The [build guard](story-filter-isolation.md) checks process names at
pair boundaries and after each side. It can miss shorter jobs.
The outer launcher stopped during the Float32 latency warm-up.
We [recorded the continuation rule](dense-filter-continuation.md)
before resuming with the original binaries. We kept all seven clear
throughput pairs and all 17 logged overlaps. Process and wait counts
exclude the interrupted, unrecorded attempt.

| Index | Clear pairs | Rejected attempts | Discarded processes | Measured + warm-up processes | Recorded one-second deferrals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 | 14 | 26 | 35 | 24 + 4 | 5,448 |
| Int8 | 14 | 2 | 3 | 24 + 4 | 441 |

The first 24 Float32 attempts reconstruct all 214,180 bytes of the
[original log](dense-filter-continuation.md). To check this with
Python 3 and the JSON replay above:

```python
import hashlib, json

with open("dense-filter.json", encoding="utf-8") as f:
    attempts = json.load(f)["timings"][0]["attempts"]
prefix = "".join(json.dumps(a, sort_keys=True, separators=(",", ":")) + "\n"
                 for a in attempts[:24]).encode()
assert len(prefix) == 214180
assert hashlib.sha256(prefix).hexdigest() == "eda3fc1473df199eb0df69af894f4aaaa8ba12dbe041c7c947907aac1477163a"
```

For a fresh collection on a quiet 64-bit Unix host with `ps`:

```sh
cargo xtask retail --all-items
cargo xtask dense-filter --full data/shopping/retail-full
cargo xtask dense-filter --archive runs/dense-filter.YOUR_ID --json
```

Interested only in the rankings and scores? Add `--quality-only` to
the second and third commands. The worker checks the two windows
against a full sort, writes the two compressed traces and stops
before any paired measurements. Replay needs only those traces. Its
JSON says `quality_only: true` and omits timings. A full replay still
requires all clock records.

Regenerating both windows from the CSVs reproduced both compressed
traces and the complete quality-only JSON byte for byte (SHA-256
`392342ad3941dbb0179d6779cced3795ccb31465a6a22d07c97366c2831f0b84`
on the original Mac). This check did not collect another timing pair.

Replace `runs/dense-filter.YOUR_ID` with the printed directory. Keep
both `*-builds.jsonl` logs with the three archives for local replay.
The [bundled lesson](../notebooks/trolley.ipynb) uses a separate
128-product extract with its own row IDs.

### Keep cosine rankings in CSR

[Reproduce on Linux or macOS](retail-runner.md) ·
[Storage calculator](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/csr-cosine.html#when-does-csr-save-space) ·
[Plan and ten fingerprints](csr-cosine-protocol.md) · [Serving worker](native/csr_cosine.rs) ·
[Allocation probe](native/csr_cosine_alloc.rs) · [Replay](../xtask/src/compare/csr_cosine.rs)

Can we keep the exact [Within answers](#fill-a-recommendation-list)
without expanding all the sparse rows? The primary comparison is
**2,877 products, Float32**. The plan, committed at `8b65e37` before
implementation, also includes the 128-product catalog and Int8.
The smaller [UCI Online Retail](https://doi.org/10.24432/C5BW33)
extract overlaps the larger one. Both are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
each has its own row IDs. No new outcome analysis or model fitting.

```sh
cargo xtask csr-cosine --archive
cargo xtask csr-cosine --archive --json > csr-cosine.json
```

**Protocol.** Verify the [source CSVs](decay-protocol.md#data-and-clock).
Use only purchases before day 304: 61,152 of 79,150 events in the
smaller extract and 227,050 of 302,614 in the larger one.
Follow the same description, history and normalization rules as the
dense study. Hash each product and shopper vector as little-endian
Float32, one row at a time. Both paths move the history out of the
snapshot and release the purchase log before computing the profiles.
Check the eligible IDs for every query.
An independent CSV implementation supplied the frozen SHA-256 digests
of each list length, original product ID and f64 score, in rank order.

| Products | Columns | Nonzero product / profile weights | Queries | Eligible pairs | Results per pass | Passes per process |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 233 | 581 / 111,212 | 3,351 | 385,429 | 167,415 | 4 |
| 2,877 | 1,808 | 12,764 / 361,977 | 3,602 | 5,447,715 | 180,100 | 1 |

**Cost.** Use one release `--no-default-features` worker and one
CPU caller. Dense expands the matrices, builds `CosineIndex` and
returns an owned list. CSR uses `SparseCosineIndex` and borrows the
result from a reusable session. Both time the first call separately,
then verify one pass before starting the warm clock. Check every list
length against `min(50, eligible)` and the timed total against the
expected number of results across all passes. Include building
and validating eligible IDs, accessing the profile, preparing the query,
scoring, selection, consumption and dropping owned results. The two paths
include different workspace management as well as different storage.
Neither side reuses timings from the earlier study.

For each catalog and precision, run throughput then latency. On each
clock exclude a warm-up pair and retain six alternating pairs under
the [build guard](story-filter-isolation.md). Take p50, p95 and p99
by nearest rank per latency process. Use throughput processes for all
other costs including peak RSS through exit. Subtract Dense from CSR
within each round, then report the median. Percent changes for warm
time and p99 use the Dense median as denominator. Flag increases above
5% for either or above 1 MiB for peak RSS. Missing peaks and their
flags stay null.

**Decision.** Require identical answers everywhere. To qualify as
faster, CSR must win at least five of six warm pairs, cut paired warm
time by at least 10%, keep the paired p99 increase at or below 5%
and keep the paired peak increase at or below 1 MiB with all counters
available. To recommend it for the primary workload also require at
least 50% less index plus profile storage and an 8 MiB reduction in
paired peak RSS. The separate allocator checks count successful
searches after verifying the answer digest and calibrating the counter
with a quiet traversal and a forced allocation, growth and free.

**Result: use CSR for the large Float32 workload.** On the
[Ubuntu runner](retail-runner.md#check-the-two-hosted-comparisons) every
ID and cosine bit matched. CSR won all six warm pairs and all six p99
pairs for **each** workload. The four separate probes recorded zero
heap events across 13,906 requests. No regression flag fired.

| Products · index | Warm µs/shopper ↓ Dense → CSR | Paired warm Δ | p99 µs ↓ Dense → CSR | Paired peak Δ MiB ↓ | Storage saved ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 · Float32 | 26.08 → 4.86 | −81.32% | 33.69 → 6.08 | +0.242 | 71.54% |
| 128 · Int8 | 10.60 → 4.81 | −54.55% | 16.28 → 6.03 | +0.020 | 70.80% |
| 2,877 · Float32 | 2,275.14 → 27.09 | −98.81% | 2,345.05 → 35.14 | −37.518 | 93.45% |
| 2,877 · Int8 | 550.54 → 26.88 | −95.12% | 598.59 → 35.04 | −39.596 | 90.34% |

The primary process peaks were **54.221 → 16.674 MiB**. On 128
products the process peaks rose slightly despite the smaller vectors.
Only the large workloads cleared the 8 MiB peak reduction. The warm
measurements assume the shopper profiles are ready.

[Storage and workspace](../design/csr-cosine-storage.md) ·
[Time, throughput and peak RAM](../design/csr-cosine-costs.md) ·
[Raw archive](results/csr-cosine.json.gz)

For a fresh measurement on a quiet 64-bit Unix host with `ps`:

```sh
cargo xtask retail --all-items
cargo xtask csr-cosine --full data/shopping/retail-full
cargo xtask csr-cosine --archive runs/csr-cosine.YOUR_ID --json
```

Use the directory printed by the second command. Keep the four
`*-builds.jsonl` logs with the archive. The local replay checks them
against the archived attempts as well as verifying the schedule, input
and output bindings, allocation counters and byte counts.

### Search by product or by word

[Protocol frozen at `aa96733`](inverted-cosine-protocol.md) ·
[Worker](native/inverted_cosine.rs) · [Shared clocks](native/csr_cosine/clock.rs) ·
[Allocation and overlap checks](native/inverted_cosine_alloc.rs) ·
[Replay](../xtask/src/compare/inverted_cosine.rs) ·
[Host and digests](retail-runner.md#check-the-inverted-cosine-comparison)

[Trace a posting list](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/inverted-cosine.html#follow-one-word)
· [Counts](../design/inverted-cosine-work.md) · [Storage](../design/inverted-cosine-storage.md)
· [All paired costs](../design/inverted-cosine-costs.md)
· [Zero scores by depth](../design/posting-slots.md) · [Lesson 40](../notebooks/spool.ipynb)

**Use Postings for the 2,877-product Float32 workload.** The median
paired warm time fell **24.93%** and p99 fell **16.91%**. The index
grew by **2,956 bytes** and each caller needed **15,784 extra bytes**.
Peak RAM rose by **0.146 MiB** in the paired comparison. Both layouts
returned the same products in exactly the same order, down to the last
bit of all **695,030** scores across catalogs and precisions.

```sh
cargo xtask inverted-cosine --archive
cargo xtask inverted-cosine --archive --json > inverted-cosine.json
```

**Inputs.** Use the [same four workloads and reference answers](#keep-cosine-rankings-in-csr)
on the overlapping [UCI Online Retail](https://doi.org/10.24432/C5BW33)
extracts (D. Chen, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The [extraction](../examples/README.md#retrieve-candidates-from-a-larger-catalog)
fixes the descriptions before April 2011. Fit TF-IDF on those names.
Before 1 October, build 3,351 and 3,602 normalized shopper profiles
from 61,152 and 227,050 distinct shopper–product–day events. Recommend
up to 50 products sold in the previous seven days but never bought by
that shopper. Recent activity is a proxy for availability. We compare
the cost of serving fixed answers, with no new purchase-quality test.

**Work.** Rows expands each query once and reads eligible CSR rows.
Postings clears a sum per product and walks the full list for each
nonzero query word, including ineligible products. Both then rank only
eligible IDs. On the full Float32 catalog, **11,087,929** posting visits
give **3,140,031** distinct eligible shopper–product overlaps. Of the
**2,307,684** eligible pairs with no overlap, **838** still make the
top 50 with score zero. Int8 removes 191 query coordinates, 955 visits
and 20 overlaps. No product coordinate rounds to zero.

Eight separate calibrated probes observed zero allocations, growth or
frees over 13,906 requests **per layout**. They verified all ranked
answers before and after counting, then searched to full eligible depth
to check the [overlap fingerprints](inverted-cosine-protocol.md#fix-the-requests-and-the-work-counts).
Caller bytes include one private eligible-ID vector. The active list
and original Float32 query matrix are shared. Setup includes conversion
from Rows for Postings.

**Measurements.** One CPU caller, locked release inference build,
both layouts timed afresh. Use four passes per process on 128 products
and one on 2,877. Measure the merge, access to the precomputed query,
validation, scoring, selection and result consumption. For each clock,
exclude a warm-up pair and keep six alternating pairs. Use nearest-rank
p99 in separate latency processes. Take peak RSS through exit from the
throughput processes. Each side is a median. Paired Δ is the median of
the six Postings minus Rows differences; percentages use the Rows median.

| Products · precision | Warm µs/shopper ↓ Rows → Postings | Paired warm Δ | p99 µs ↓ Rows → Postings | Peak MiB ↓ Rows → Postings | Paired peak Δ MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 · Float32 | 3.7188 → 3.3285 | −10.14% | 4.5865 → 4.3765 | 16.379 → 16.459 | +0.107 |
| 128 · Int8 | 3.7304 → 3.4345 | −8.02% | 4.9970 → 4.9075 | 16.398 → 16.299 | −0.057 |
| 2,877 · Float32 | 20.1797 → 15.2021 | −24.93% | 27.6915 → 22.3485 | 16.377 → 16.488 | +0.146 |
| 2,877 · Int8 | 20.9269 → 15.6200 | −25.80% | 26.4445 → 23.0045 | 16.555 → 16.670 | +0.078 |

**Decision.** Postings won every warm pair. Three workloads met the
speed rule: ≥5/6 warm wins, ≥10% paired warm reduction, paired p99
increase ≤5%, complete paired peak increase ≤1 MiB. The small Int8
case missed the 10% threshold. No regression flag fired. Only the two
large workloads also fit the 16 KiB extra caller and 10% extra index
limits. With 128 products the index grew by 20.17% for Float32 and
32.44% for Int8. Rows remains the default, especially for short candidate
lists where following whole posting lists can be wasteful.

The [raw archive](results/inverted-cosine.json.gz) includes the
attempts, bins and probes. To [measure again on a quiet host](retail-runner.md#measure-on-a-quiet-machine),
use `cargo xtask retail --all-items` and then
`cargo xtask inverted-cosine --full data/shopping/retail-full`.

### Stop at positive cosine

[Frozen plan](positive-cosine-protocol.md) · [Reproduce](retail-runner.md#check-positive-cosine-lists)
· [First eight records](results/positive-cosine.jsonl) · [Exact counts](../design/positive-cosine.md)

Should a shop fill unused places with the lowest product IDs? We checked
an opt-in rule that returns only the strictly positive prefix of the
usual top 50. It applies after the eligibility check and dot product,
before dividing by the lengths and considering an item for the heap.

| Products | Shoppers | Full → Positive results | Shortened lists | Now empty | Float32 CSV bytes ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 3,351 | 167,415 → 133,440 | 1,574 | 16 | 10,603,738 → 8,902,315 |
| 2,877 | 3,602 | 180,100 → 179,262 | 34 | 1 | 12,214,238 → 12,175,378 |

Int8 had the same list counts. The smaller catalog saved 1,701,423
CSV bytes at either precision (16.05%). The larger saved just 38,860
(0.32%). On 2,877 products, **2,307,684** eligible Float32 pairs had
zero dots. Only **838** of them reached the original output.

![Cosine divisions ↓ on the two extracts, Full to Positive.](../docs/assets/benchmark-positive-cosine-divisions.svg)
![Live CSV size ↓ in MiB, including the status rows.](../docs/assets/benchmark-positive-cosine-csv.svg)

All 16 live exports matched the archived full CSV or its independently
filtered copy. Both layouts reproduced all **625,404** retained product
IDs and score bits across the four inputs. Neither mode made a heap
request in 27,812 searches per mode. Search buffer sizes were identical
between modes within each layout. The number of normalized dots comes
from a separate pass over all eligible pairs. These counts do not
establish a speed, peak RAM or purchase prediction improvement.

Use the option if a short list is useful. If the display needs 50
suggestions, keep the default or provide another source. See [three
different outcomes](../docs/live-profiles.md#stop-at-the-last-positive-score).

### Reuse product sums across tiles

[Frozen plan](tiled-cosine-protocol.md) · [Reproduce](retail-runner.md#check-tiled-cosine-workspaces)
· [First four records](results/tiled-cosine.jsonl) · [Exact counts](../design/tiled-cosine.md)

On the same inverted index, **Whole** reserves a sum per product.
**Tiled** reserves 32 or 512 sums and reuses them across consecutive
product ranges. Both keep one global top 50. Use the day-304 profiles
of all 3,351 or 3,602 earlier shoppers and the same active, unseen IDs.

| Products · precision | Sums reserved | Caller bytes ↓ | Saved | List lookups ↓ |
| --- | ---: | ---: | ---: | ---: |
| 128 · Float32 | 128 → 32 | 4,032 → 3,264 | 19.05% | 111,212 → 444,631 |
| 128 · Int8 | 128 → 32 | 3,520 → 3,136 | 10.91% | 111,212 → 444,631 |
| 2,877 · Float32 | 2,877 → 512 | 37,424 → 18,504 | 50.56% | 361,977 → 2,171,862 |
| 2,877 · Int8 | 2,877 → 512 | 25,916 → 16,456 | 36.50% | 361,786 → 2,170,716 |

![Caller KiB ↓ including eligible IDs and top 50.](../docs/assets/benchmark-tiled-cosine-caller.svg)
![List lookups ↓ over all queries, including empty intersections.](../docs/assets/benchmark-tiled-cosine-lookups.svg)

**Use Tiled when caller memory is tight.** It passed the 50% Float32
target on the larger catalog and reduced caller bytes on every input.
The shared index stayed the same. Each side released all four buffers
on drop and made zero heap requests during its 13,906 searches. Both
reproduced 695,030 full results and 625,404 positive results bit for bit.

On the larger catalog each shopper needed six tiles. Float32 skipped
56,795 additions out of 11,087,929 (0.51%) but needed six times as many
list lookups. Keep Whole as the default. These are buffer and work
counts; [the timing and peak RAM study](#search-by-product-or-by-word)
used Whole. [Explore one shopper](../docs/inverted-cosine.md#reuse-32-product-sums).

### Look up selected shoppers

[Reproduce on Linux or macOS](retail-runner.md) ·
[Plan](selected-history-protocol.md) · [Independent CSV counts](selected-history-anchors.json) ·
[Worker](native/selected_history.rs) · [Allocation probe](native/selected_history_alloc.rs) ·
[Replay](../xtask/src/compare/selected_history.rs)

```sh
cargo xtask selected-history --archive
cargo xtask selected-history --archive --json > selected-history.json
```

Compare two ways to get **owned counts** from a `PurchaseLog`.
**Snapshot** calls `before` for each request, finds the shopper IDs
and selects their rows. **Direct** calls `history_for` with the same
IDs. If you have a snapshot cached for that cutoff, `history().row(i)`
can borrow the row instead. The comparison starts with a log only.

**Data.** Read both [UCI Online Retail extracts](decay-protocol.md#data-and-clock)
(D. Chen, [UCI](https://doi.org/10.24432/C5BW33), CC BY 4.0) in file
order. The bundled 128 products have 79,150 shopper–product–day
events. The larger 2,877 products have 302,614. Fit TF-IDF to the
descriptions fixed before April, limited to 16,384 terms. Give
`PurchaseLog::from_sparse` the **whole** event log, including future
events. Build the log once per process.

The [12 reference matrices](selected-history-anchors.json) were
frozen at `badedc3` before implementing the API. One CSV calculation
used a bit per purchase day, another sorted and deduplicated event
triples. Each request counts days strictly before **1 April** (day
121) or **1 October** (day 304). Hash every requested ID and row
length, then each product ID and Float32 count in product order.

- **Single** requests shopper 0. Snapshot uses `select_rows` after
  a binary search, as in the [earlier example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/22bac5a/examples/active_products.rs).
- **Mixed** requests eight IDs. Shopper 0 appears twice. Three rows
  are empty, including one for `u64::MAX` and one for shopper 3976,
  who has purchases only later. Snapshot binary-searches each ID and
  appends a row to a `CsrBuilder` even when there is no match.
- **All** requests every earlier shopper in ascending order. Snapshot
  uses `into_history` and discards the IDs. Both paths prepare the
  request list from the events before timing the first call.

**Heap.** Run each method and matrix in its own process with
`stats_alloc` 0.1.10. Check a quiet traversal, force allocation,
growth and release, then count one lookup through drop after a verified
first request. Require balanced allocations and frees, and equal bytes
allocated and freed. Heap requests include reallocations; allocated
bytes include positive growth. These counts differ from both the
logical CSR size and the whole process peak.

**Clocks.** Measure October only, one CPU caller, locked release
`--no-default-features`, with the allocation counter absent. Pause
first-call timing for output verification, then include dropping the
result. Repeat the same complete request 256 times, consuming and
dropping each result within the clock. Verify the total stored cell
count. A call can therefore return one, eight or thousands of rows.

Run throughput then latency in separate processes. For each clock
discard a warm-up pair, then take the first six [clear pairs](story-filter-isolation.md)
in alternating order. Report side medians and the median paired
difference, Direct minus Snapshot. Take nearest-rank p50/p95/p99 ↓
from latency processes. All other measures come from throughput
processes. Wall time ↓ and exit peak RAM ↓ include reading the CSVs,
constructing the log, answer verification and all lookups.

**Decision.** To call Direct faster, require at least five warm wins,
a median paired drop of at least 10% of the Snapshot median, a p99
increase of at most 5% and complete peak readings with an increase
of at most 1 MiB. Flag warm or p99 increases over 5% or peak increases
over 1 MiB on any workload. Missing peaks and their flags stay null.
To recommend Direct for **2,877 products, Single**, also require at
least 90% fewer allocated bytes.

**Result: use Direct for Single.** On the
[Ubuntu runner](retail-runner.md#check-the-two-hosted-comparisons) the
primary lookup went from **1,356.43 to 0.73 µs**, with six warm wins,
six p99 wins and **99.62%** fewer allocated bytes (3,281,248 → 12,548).
Median process peaks were 16.682 → 16.879 MiB. All 24 probes
balanced and all 12 Direct counts matched a separate calculation
from the input rows, initial capacities and Rust 1.100.1 vector growth.

| Products · request | Warm µs/request ↓ Snapshot → Direct | Paired warm Δ | p99 µs ↓ Snapshot → Direct | Paired peak Δ MiB ↓ | Allocated bytes saved ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 · Single | 310.46 → 0.27 | −99.91% | 345.64 → 0.53 | +0.242 | 99.91% |
| 128 · Mixed | 306.57 → 1.02 | −99.64% | 352.53 → 1.40 | −0.078 | 99.69% |
| 128 · All | 303.36 → 303.36 | +0.001% | 332.31 → 328.66 | −0.301 | 35.49% |
| 2,877 · Single | 1,356.43 → 0.73 | −99.95% | 1,416.87 → 1.06 | +0.0625 | 99.62% |
| 2,877 · Mixed | 1,360.98 → 2.69 | −99.79% | 1,420.36 → 3.35 | −0.289 | 99.40% |
| 2,877 · All | 1,364.43 → 1,112.83 | −18.95% | 1,474.81 → 1,145.55 | +0.480 | 34.84% |

Five of six requests qualified as faster. On the bundled All request
Direct won three warm pairs and the paired difference was +1.68 ns.
Neither All request cleared the 90% allocation threshold. No workload
triggered a warm, p99 or peak regression flag.

[All 24 probe readings](../design/selected-history-heap.md) ·
[Paired costs](../design/selected-history-costs.md) ·
[Raw archive](results/selected-history.json.gz)

For a fresh measurement on a quiet 64-bit Unix host with `ps`:

```sh
cargo xtask retail --all-items
cargo xtask selected-history --full data/shopping/retail-full
cargo xtask selected-history --archive runs/selected-history.YOUR_ID --json
```

Use the printed run directory in the last command. Keep its six
`*-builds.jsonl` logs together with the archive. Replay checks all
attempts against those logs, then verifies the fingerprints, allocation
records, paired measurements and decision thresholds.

### Borrow a purchase history

[Allocation protocol](history-session-protocol.md) · [Rust probe](native/history_session.rs) ·
[All 12 lists](../design/history-session.md) · [Run both catalogs](retail-runner.md#check-allocations-for-one-shopper-at-a-time)

Change the unit of work: one request now asks for **one ID**. Visit
the same 12 lists one shopper at a time, including duplicates and
empty rows. For Owned, construct and drop a one-row CSR matrix on
every request. For Borrowed, keep a `HistorySession` for the whole
catalog and consume each row before the next call. The log and session
survive the change from April to October.

Use the [same reference digests](selected-history-anchors.json) before
counting and again in reverse list order afterwards. The nested
`case.logical_csr_bytes` describes the original list as one matrix.
Here the owned control allocates two offsets each time. Both sides
consume row lengths, and we check stored counts and empty rows
inside the same process.

The [128-product](results/history-session-128.json) and
[2,877-product](results/history-session-2877.json) probes run in
separate processes with `stats_alloc` 0.1.10. Each checks a quiet
walk and forced heap activity before counting. One session retains
12 bytes per product: a four-byte counter and an eight-byte result
slot. These probes measure heap traffic; the preceding timing and
RSS comparison uses different requests.

**Observed heap traffic.** On the Apple M5 Pro (macOS 26.4.1,
Rust 1.100.1), both paths matched all 12 reference digests before and
after counting. The 11,099 lookups returned 297,807 stored counts
and 12 empty rows. Owned requested **72,539,792 bytes** across **58,107
allocations and reallocations**. All bytes were released. Borrowed
made **no allocations, reallocations or frees** after reserving
1,536 bytes for 128 products or 34,524 bytes for 2,877.

### Index purchases without product vectors

[Frozen design](event-history-protocol.md) · [Constructor probe](native/event_history.rs) ·
[Run and verify](retail-runner.md#measure-history-index-construction) ·
[Exact bytes](../design/event-history.md) · [Rust and charts](../docs/retail.md#work-from-events-alone)

How much memory does a shared history index keep **between** requests?
Use the complete [Online Retail extracts](decay-protocol.md#data-and-clock)
from D. Chen, [UCI](https://doi.org/10.24432/C5BW33), CC BY 4.0.
**Fit** learns TF-IDF from the frozen product names with a 16,384-term
limit and moves the result into a `PurchaseLog`. **Clone** copies an
existing CSR matrix into the log. **Events** builds `PurchaseHistory`
from the same purchases and catalog width. All three use the same
shopper index and count distinct days. Use a full log if you also need
product features, ages or popularity. [Labels alone](#extract-a-purchase-window)
can come directly from the event index.

| Products | Build | Heap requests ↓ | Allocated MiB ↓ | Retained KiB ↓ |
| ---: | --- | ---: | ---: | ---: |
| 128 | Fit | 1,380 | 2.287 | 383.18 |
| 128 | Clone | 16 | 2.212 | 378.73 |
| 128 | Events | 14 | 2.206 | 373.18 |
| 2,877 | Fit | 28,891 | 9.369 | 1,470.09 |
| 2,877 | Clone | 17 | 8.358 | 1,432.29 |
| 2,877 | Events | 15 | 8.238 | 1,310.09 |

**Use Events for counts.** On the primary 2,877-product catalog,
Clone → Events saved **125,136 retained bytes (8.53%)**. This equals
the logical CSR size: 2,878 offsets and 12,764 word–weight pairs,
each eight bytes. Requested bytes also fell by 125,136 (1.43%) and
heap requests by two. All three limits passed. On 128 products, the
same change saved 5,680 retained bytes (1.46%). Fit held spare matrix
capacity too, so skipping Fit saved 163,840 and 10,240 bytes respectively.
The event index itself held 62,640 and 1,904 bytes of spare capacity.

![Retained heap in KiB ↓. On 2,877 products: Fit 1,470.09, Clone 1,432.29, Events 1,310.09.](../docs/assets/benchmark-event-history-retained.svg)
![Cumulative allocated MiB ↓. On 2,877 products: Fit 9.369, Clone 8.358, Events 8.238.](../docs/assets/benchmark-event-history-allocated.svg)

Each build matched the [12 ordered requests](selected-history-anchors.json)
in both owned and borrowed form: 11,099 rows, 297,807 stored counts,
12 empty rows. The four active sets also matched independent scans.
The separate release comparison checked 264 CLI invocations including
exact and one-byte-short budgets. At day 304 the previous and current
`live_shoppers` CSVs matched byte for byte for all earlier shoppers.
So did the new `--inverted` output at the same precision. All four
[ranking digests](native/csr_cosine/design.rs) matched, covering
695,030 ranked product IDs and exact cosine bits.

These figures cover constructor heap activity. The original matrix,
input data, verification and caller buffers are outside the counters.
Each constructor copies the input events once from an iterator. Passing
an owned vector can avoid that copy. The probes measure neither peak
RSS nor elapsed time.

### Read purchases in one pass

[Frozen design](history-csv-protocol.md) · [Reproduce](retail-runner.md#measure-a-complete-purchase-import) ·
[Exact bytes](../design/history-csv.md) · [Try eight receipts](../docs/purchase-csv.md)

The previous comparison started with events in RAM. Here both methods
start with the same **file path and product count** and end with a
usable `PurchaseHistory`. **Collect** reads all the triples with the
`csv` crate and moves the vector into `PurchaseHistory::new`. **Stream**
uses `PurchaseHistory::from_csv` with a limit of one million records.
It decodes named fields and keeps one link per record rather than
repeating the full shopper ID. Each method reads the file once.

| Records | Products | Method | Heap requests ↓ | Allocated MiB ↓ | Retained KiB ↓ |
| ---: | ---: | --- | ---: | ---: | ---: |
| 79,150 | 128 | Collect | 46 | 3.404 | 373.18 |
| 79,150 | 128 | Stream | 45 | 3.139 | 371.32 |
| 302,614 | 2,877 | Collect | 49 | 13.321 | 1,310.09 |
| 302,614 | 2,877 | Stream | 48 | 7.212 | 1,248.91 |

**Use Stream to reduce allocation volume.** On the 302,614-record
file, cumulative allocated bytes fell from 13,968,272 to 7,562,850
(**−45.86%**, passing the 25% target). The smaller file saved 277,834
bytes (7.78%). Each import used three more initial allocations and
four fewer reallocations. Neither triggered the request-count flag.

![Allocated MiB ↓ on 2,877 products: Collect 13.321, Stream 7.212.](../docs/assets/benchmark-history-csv-allocated.svg)
![Retained KiB ↓ on 2,877 products: Collect 1,310.09, Stream 1,248.91.](../docs/assets/benchmark-history-csv-retained.svg)

On both files, Stream retained just the logical index size. The
4,277-shopper directory saved `(8,192 − 4,277) × 16 = 62,640` bytes
of spare capacity. The 3,977-shopper directory saved 1,904 bytes.
The extracts already have one record per shopper, product and day.
With duplicate inputs the visit buffer can retain spare slots after
deduplication. Both importers need memory proportional to input size;
the record limit is independent of the output and session budgets.

The comparison covers both the reader and the index builder. It does
not isolate either change or measure latency or peak RSS. Verification
matched all [12 count references](selected-history-anchors.json),
four weekly product lists and **695,030** day-304 ranked IDs and score
bits across the two catalogs and precisions. The streamed live CSV
matched `9573b81` byte for byte using both row and inverted search.

### Extract a purchase window

[Protocol](purchase-window-protocol.md) · [Worker](native/event_history/window.rs) ·
[Commands and hashes](retail-runner.md#measure-an-owned-purchase-window) ·
[All eight pairs](../design/purchase-window.md) · [Rust example](../docs/retail.md#export-a-purchase-window)

Given the same **in-memory event index**, return sorted earlier buyer
IDs and their purchase-day counts. **Window** also returns a binary
label matrix for the next 61 days. **Snapshot** prepares ages and
popularity, then releases them with `into_history()`. **Events** uses
`PurchaseHistory::counts_before` or `window` directly. Both return
owned buffers. Input, indexing, TF-IDF, graph construction, verification
and final drop are outside the construction counters.

| Products · cutoff | Output | Heap requests ↓ | Allocated bytes ↓ | Retained bytes ↓ |
| --- | --- | ---: | ---: | ---: |
| 128 · 1 August | Window | 79 → 6 | 625,664 → 391,896 | 491,520 → 391,384 |
| 128 · 1 October | Window | 81 → 6 | 1,018,880 → 468,048 | 753,664 → 467,536 |
| 2,877 · 1 August | Window | 87 → 6 | 3,837,368 → 1,426,564 | 2,719,744 → 1,415,056 |
| 2,877 · 1 October | Window | 87 → 6 | 3,837,368 → 1,781,260 | 2,719,744 → 1,769,752 |

**Use Events for counts and labels.** In the primary October window
on 2,877 products, allocated bytes fell **53.58%**, passing the 20%
target. Retained heap fell **34.93%**. With counts alone the reductions
were **58.15% and 37.06%**. No pair increased allocations in bytes,
heap requests or retained heap. The first pass counts unique cells
using a fixed bit set. The second fills the reserved buffers. The only
temporary heap allocation was four bytes per product for day counts.
This is a memory tradeoff: the probe measures neither latency nor peak RSS.

![Allocated MiB ↓. October, 2,877 products: Snapshot 3.660, Events 1.699.](../docs/assets/benchmark-purchase-window-allocated.svg)
![Retained heap in KiB ↓. October, 2,877 products: Snapshot 2,656.00, Events 1,728.27.](../docs/assets/benchmark-purchase-window-retained.svg)

The four windows matched independent CSV day sets, the [August rehearsal](results/native-buyer-bm25-lock.json)
and the [October holdout](results/native-buyer-bm25.json): 13,011 shopper
rows, 364,971 count cells and 101,454 labels. These are totals across
overlapping windows and catalogs, not distinct shoppers. The worker also
compared every row at the exact combined byte limit and rejected each
one-byte-short request. The release examples matched the prior graph
and pool hashes at five limits for cosine, votes and BM25. Both ID
selection modes now stream CSV columns by name, including when no
explicit input limit is supplied.

### Evaluate a sparse score matrix

[Protocol](sparse-reports-protocol.md) · [Worker](native/event_history/reports.rs) ·
[Reproduce and check](retail-runner.md#measure-sparse-reports) ·
[All 16 pairs](../design/sparse-reports.md) · [Try the three-shopper example](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/sparse-reports.html)

Given a shopper × product score matrix from the [buyer study](buyer-bm25-protocol.md),
evaluate relevance, catalog exposure and repeat vs first-time matches.
**Lists** streams `ranked_columns()` directly into `report_discovery_by_query`.
**CSR** calls the same report on the matrix. Both start with identical
scores, history and labels. Neither stores all the lists. The counters
include sorting, validation and temporary buffers. The visitor writes
to preallocated storage outside the report’s heap budget.

| BM25 · lengths 1–50 | Allocated bytes ↓ | Heap requests ↓ | Retained bytes ↓ |
| --- | ---: | ---: | ---: |
| 128 · August | 424,526 → 17,598 | 2,938 → 14 | 8,000 → 8,000 |
| 128 · October | 485,898 → 17,598 | 3,369 → 14 | 8,000 → 8,000 |
| 2,877 · August | 737,678 → 148,190 | 3,160 → 18 | 8,000 → 8,000 |
| 2,877 · October | 826,446 → 148,190 | 3,624 → 18 | 8,000 → 8,000 |

**Use the matrix methods for CSR scores.** The primary October BM25
comparison evaluated 169,449 scores for 3,602 shoppers, including 1,706
with labels. Allocated bytes fell **82.07%**, heap requests **99.50%**,
passing the 50% and 95% thresholds. Across all 16 pairs, including
cosine and the shorter `[10, 50]` report, allocated bytes fell
**79.91–97.95%** and requests **99.43–99.58%**. Each pair retained
identical report bytes. These counters measure neither latency nor peak RSS.

![Cumulative allocation ↓ on BM25, 50 lengths. Full October: 807.08 to 144.72 KiB.](../docs/assets/benchmark-sparse-reports-allocated.svg)
![Heap requests ↓ on BM25, 50 lengths. Full October: 3,624 to 18.](../docs/assets/benchmark-sparse-reports-requests.svg)

Both comparisons used a maximum cutoff of 50 on rows with at most 50
items. Both sorted the entire row. The direct path reuses its ID vector
and skips checking for duplicates and invalid IDs already ruled out by
CSR. The bounded selector for longer rows has separate correctness tests.
Keep the list functions for actual displays, custom ties and reranking.

The complete reports and **590,512** visitor records per path matched
exactly. An [independent reconstruction](sparse-reports.py) checked
1,074,055 stored scores in eight pools, all visitor hashes and 416
cutoff results. These counts include overlapping catalogs and windows.
The release examples also matched 56 earlier reports and displays across
six commands. Seven Microsoft Web methods matched the earlier shared
metrics and exposure at four cutoffs for 3,453 test visitors. With one
hidden area, all 28 MAP values equaled MRR.

### Time a top-ten report

[Frozen design](prefix-reports-protocol.md) · [Inputs](native/prefix_reports/input.rs) ·
[Timer](native/prefix_reports.rs) · [Heap probe](native/prefix_reports_alloc.rs) ·
[First hosted run](retail-runner.md#check-the-top-ten-on-long-rows) ·
[Inspect individual rounds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/sparse-reports.html#how-long-does-a-report-take)

```sh
cargo xtask prefix-reports --archive
cargo xtask prefix-reports --archive --json > prefix-reports.json
```

**Use direct CSR when the scores determine the order.** In the primary
comparison, evaluating discovery for 3,602 shoppers took **19.686 ms
with Lists and 4.841 ms with CSR**. Median throughput rose from
**50.80 to 206.58 reports/s**. The paired p99 change was **−15.086 ms**
and the paired peak RAM change was **+40 KiB**. Each report covered
lengths 1, 3, 5 and 10. The 778,916 scores were already in memory.

* **Lists** streams `ranked_columns()` into `report_shortlists` or
  `report_discovery`. It sorts every row and validates all the IDs.
* **CSR** calls those methods on the same matrix. It selects up to
  ten pairs per row, reusing buffers within a call. **Ranking** reads
  only the offsets for shoppers without labels. **Discovery** also
  tracks repeat and first-time hits, and measures exposure on all rows.

We used October **All** from the [buyer BM25 study](buyer-bm25-protocol.md).
The two overlapping UCI Online Retail extracts contain 79,150 and
302,614 events. Count purchase days before 1 October 2011, then label
each item bought in October–November. Fit ten neighbors per product
from the earlier counts (`k1 = 1.2`, `b = 0.75`). Allow repeats.
**Ten** stores the ten best scores per shopper. **Full** keeps every
nonzero score, up to 126 per shopper on 128 products and 2,117 on 2,877.
Both gave identical top tens, ranking metrics, exposure and discovery.
The stored score count still reflects the entire matrix.

| Products · Scores · Report | Warm ms ↓ Lists → CSR | Paired Δ | p99 ms ↓ Lists → CSR | Peak MiB ↓ Lists → CSR | Paired peak Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 · Ten · Ranking | 0.960 → 0.413 | −56.96% | 0.998 → 0.434 | 17.713 → 17.773 | +76 KiB |
| 128 · Ten · Discovery | 1.338 → 1.057 | −21.12% | 1.395 → 1.085 | 17.742 → 17.693 | +2 KiB |
| 128 · Full · Ranking | 3.270 → 1.058 | −67.66% | 3.387 → 1.101 | 17.828 → 17.768 | −160 KiB |
| 128 · Full · Discovery | 3.702 → 2.231 | −39.71% | 3.809 → 2.292 | 17.623 → 17.727 | +216 KiB |
| 2,877 · Ten · Ranking | 1.232 → 0.645 | −47.67% | 1.290 → 0.667 | 17.656 → 17.682 | −22 KiB |
| 2,877 · Ten · Discovery | 1.943 → 1.631 | −16.08% | 2.025 → 1.692 | 17.666 → 17.635 | +44 KiB |
| 2,877 · Full · Ranking | 18.941 → 2.395 | −87.35% | 19.123 → 2.457 | 17.803 → 17.617 | −230 KiB |
| **2,877 · Full · Discovery** | **19.686 → 4.841** | **−75.42%** | **20.032 → 5.002** | **17.646 → 17.652** | **+40 KiB** |

![Warm ms ↓ with ten scores per shopper. On 2,877 products discovery took 1.943 ms with Lists and 1.631 ms with CSR.](../docs/assets/benchmark-prefix-ten-warm.svg)
![Warm ms ↓ with every score. On 2,877 products discovery took 19.686 ms with Lists and 4.841 ms with CSR.](../docs/assets/benchmark-prefix-full-warm.svg)

Each number before or after an arrow is a median of six processes.
Subtract **within each pair** before taking the median difference;
divide by the Lists median for the percentage. All eight workloads
passed: 6/6 warm wins each, at least 10% less warm time, p99 increase
at most 5% and paired peak increase at most 1 MiB. All 48 paired p99s
also fell. The time differences include sorting, validation and buffer
management together. The two score depths are separate workloads.

In the primary comparison, cumulative allocation fell from **3,244,346
to 70,830 bytes** (−97.82%), and allocations plus reallocations from
**3,631 to 17**. Each returned report held **640 bytes**. All eight
pairs used less cumulative allocation, fewer requests and identical
retained bytes. Peak RSS includes process startup, preparing the scores
and checks through exit. It rose in five paired comparisons and fell in
three. The largest paired increase was **216 KiB**.

[All times and peaks](../design/prefix-reports-costs.md) ·
[Matrix and heap bytes](../design/prefix-reports-heap.md) ·
[Independent CSV reconstruction](sparse-reports.py) · [Raw record](results/prefix-reports.json.gz)

### Build a profile on request

[Interactive example and round explorer](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/live-profiles.html) ·
[All paired costs](../design/live-profiles-costs.md) · [Heap and caller space](../design/live-profiles-heap.md) ·
[Frozen protocol](live-profiles-protocol.md) · [One request](native/live_profiles/requests.rs) ·
[Timer](native/live_profiles.rs) · [Allocation probe](native/live_profiles_alloc.rs) ·
[First hosted run and digests](retail-runner.md#check-the-live-profile-comparison)

```sh
cargo xtask live-profiles --archive
cargo xtask live-profiles --archive --json > live-profiles.json
```

Start with an **ID**, rather than a ready-made shopper vector. On the
two [Online Retail extracts](retail-runner.md), keep only events before
1 October 2011. Fit TF-IDF on the frozen product descriptions with a
16,384-term limit. Build a purchase log, a sparse cosine index and a
shared list of products sold on days 297–303. Recent sales stand in for
availability. Visit every earlier shopper in ascending ID order:

| Products | Earlier events | Shoppers | Distinct shopper–product pairs | Profile cells | Eligible pairs | Results at 50 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 61,152 | 3,351 | 37,060 | 111,212 | 385,429 | 167,415 |
| 2,877 | 227,050 | 3,602 | 162,958 | 361,977 | 5,447,715 | 180,100 |

* **Owned** builds `history_for(304, &[id], budget)`, calls
  `mul_sparse`, normalizes the result with `normalize_rows` and drops
  both one-row matrices inside each request. The logical output limit
  is 64 MiB per matrix.
* **Borrowed** reads `HistorySession::row` and calls
  `ProductSession::normalized_row` with that slice. The two sessions
  retain space for 12 bytes per product and 8 per feature. Neither
  stores a profile for a future request.

Count all distinct purchase days. Project the counts using the
original Float32 product vectors, even when searching with Int8.
Subtract previously purchased products from the active IDs. Reuse the
eligible-ID vector and `SparseCosineSession` on both sides. Include ID
lookup, projection, normalization, eligibility, validation, top-50
selection, consumption and any releases. Verify every stage against the
[All histories](selected-history-anchors.json) and the [ten precomputed
fingerprints](csr-cosine-protocol.md#freeze-the-answers-before-changing-storage).
Each path matched all **695,030 ranked IDs and f64 cosine bit patterns**
over the four workloads. No outcomes after the cutoff enter the comparison.

**Allocation result.** The eight independent probes each count one
pass after setup. They check quiet, allocation, growth and release
controls, then verify the same fingerprints before and after counting.
Heap requests include reallocations; allocated bytes include positive
growth. On each precision the 128-product Owned pass made 23,457
allocations, 14,732 reallocations and 23,457 frees (7,522,076 bytes
allocated and released). For 2,877 products those counts were
25,214, 27,758 and 25,214 (76,578,096 bytes). Borrowed recorded **zero
events** across 13,906 requests. These are cumulative allocator calls,
separate from both retained workspace and peak resident memory.

**Clock result.** One Ubuntu CPU caller, locked release inference build.
For each catalog and precision, measure throughput and then latency in
separate fresh processes. Each process checks a pass before timing four
passes of the small catalog or one of the large. Exclude one pair per
clock, then alternate order for six measured pairs, Owned first in
round one. Each side is the median of six processes. Paired Δ is the
median of the six Borrowed minus Owned differences. Divide that by the
Owned median for the percentage change. Lower times and peaks ↓ are better.

| Products · index | Warm µs/shopper ↓ Owned → Borrowed | Paired warm Δ | p99 µs ↓ Owned → Borrowed | Paired peak Δ MiB | Extra bytes per caller |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 · Float32 | 5.68 → 5.22 | −8.18% | 9.03 → 6.93 | +0.131 | 3,400 |
| 128 · Int8 | 5.79 → 5.31 | −8.28% | 9.52 → 7.36 | −0.059 | 3,400 |
| **2,877 · Float32** | **30.31 → 29.38** | **−3.11%** | **45.39 → 40.14** | **−0.051** | **48,988** |
| 2,877 · Int8 | 29.84 → 28.80 | −3.49% | 45.61 → 40.18 | +0.004 | 48,988 |

**No workload qualified for a speed recommendation.** All four won
six warm and six p99 pairs. None reached the required **10%** paired
warm reduction. All passed the other limits: at least five warm wins,
p99 increase at most 5%, complete paired peak increase at most 1 MiB
and at most 64 KiB **extra** caller space. No regression flags fired.
On the primary 2,877-product Float32 workload, the caller retained
21,640 → 70,628 bytes and setup rose from 3.856 to 7.692 µs. Use
Borrowed to avoid request-time heap traffic when the extra buffers fit.

The [archive](results/live-profiles.json.gz) contains all probes and
attempts. Replay checks the bindings and recomputes every decision.
We also checked 69 invalid variants, including changed digests,
rebound ledgers, malformed histograms and balanced Borrowed allocations.
An additional replay with a missing peak preserved the null and
withheld qualification. To run your own study, [prepare both catalogs
and collect on a quiet machine](retail-runner.md#measure-on-a-quiet-machine).

### Reranking a smaller pool

`cargo notebooks candidates` fits the original 128-product recipe and
writes [comparison.csv](results/native-rerank.csv). This is a **validation**
experiment with the same seed-42 model, 1,161 buyers and 9,215 distinct
shopper–product purchases at all four settings. The model content and both
input CSV digests matched the [retail study](results/native-retail-604eb12.json).
Recall and NDCG use all positives, even when none reached the ranker.

The 50-item pool scored 119,852 rows vs 373,760 for all items. At ten
display slots the mean recall was 49.78% vs 50.03%; NDCG was 0.5119 vs
0.5131. A separate Rust audit compared all **148,327** rows in both
filtered pools with the same features in the full validation file.
Sorting the original model predictions within each pool reproduced all
**56,950** exported ranks and scores. Recomputed recall, NDCG and MRR
matched within 1e-12. Network row counts measure work, not speedup.

The [paired outcomes](results/native-rerank-pairs.json) include the first
single-product buyer by shopper ID in each illustrated case: a miss with
10 rescued by both larger pools, a hit only with all 128 vs 50, and a hit
only with 50 vs all 128. [Try the three examples](../docs/candidates.md).

### In-memory ranking vs CSV

Use the command printed by the notebook, replacing `EXAMPLE` with its
run suffix. The benchmark loads one fitted model; training is separate.

```sh
cargo notebooks candidates
cargo xtask rerank runs/lab.EXAMPLE/ranker/best.safetensors
```

The [27 trials](results/native-rerank-speed.json) used `b0660df`,
Rust 1.100.1, Apple M5 Pro, macOS 26.4.1, single-threaded CPU inference,
release without default features. For each pool, rotate **CSV → Direct →
Sparse** over three rounds. Start a fresh process for each measurement.
Report the median of each column independently.

<p align="center">
  <img width="48%" src="../docs/assets/benchmark-rerank-time.svg" alt="Pool 50 ranking time in ms: CSV 93.95, direct 25.25, sparse 17.77. Lower is better.">
  <img width="48%" src="../docs/assets/benchmark-rerank-ram.svg" alt="Pool 50 peak RAM in MiB: CSV 9.02, direct 8.61, sparse 8.50. Lower is better.">
</p>

| Pool | Path | Rank ↓ | Wall ↓ | Peak RAM ↓ | Temporary CSV bytes ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| 10 | CSV | 41.22 ms | 63.93 ms | 8.03 MiB | 3,658,046 |
| 10 | Direct | 7.10 ms | 19.74 ms | 7.70 MiB | 0 |
| 10 | Sparse | 5.51 ms | 20.22 ms | 7.73 MiB | 0 |
| 50 | CSV | 93.95 ms | 106.61 ms | 9.02 MiB | 10,213,167 |
| 50 | Direct | 25.25 ms | 38.82 ms | 8.61 MiB | 0 |
| 50 | Sparse | 17.77 ms | 30.43 ms | 8.50 MiB | 0 |
| All 128 | CSV | 230.31 ms | 239.06 ms | 7.34 MiB | 26,968,965 |
| All 128 | Direct | 71.77 ms | 80.55 ms | 6.92 MiB | 0 |
| All 128 | Sparse | 48.11 ms | 56.86 ms | 7.12 MiB | 0 |

- **Rank** starts with the same snapshot and pool membership. It covers
  feature generation, batches of 128, top ten and collecting scored lists.
  CSV uses dense text, writes features, reads and scores them, writes
  rankings, reparses them and deletes both files. Direct uses dense text
  with `rerank_each`. Sparse uses the same callback with CSR text.
- **Wall** includes startup, model and event loading, snapshot construction,
  retrieval for the two smaller pools, validation, reporting and exit.
  **Peak RAM** is process RSS at its high-water mark, read at exit.
  CSV bytes are the combined lengths of the two files, separate from RAM.
  For pool 10, CSV wall times ranged from 52.14 to 169.62 ms. The fastest
  ranking step did not always give the fastest end-to-end result.
- **Outputs** must match within a pool. Hash each shopper ID (`u64`),
  list length (`u32`), then every item (`u32`) and score (`f32`) in rank
  order, all little-endian. A separate Rust audit sorted the original full
  predictions within each pool. It matched all **86,150** displayed IDs
  and scores across the three settings, the file sizes and the five
  validation metrics within 1e-12. [Explore individual runs](../docs/candidates.md#time-the-ranking-step).

## Next-section prediction

The [MSNBC example](../docs/clicks.md) compares the same visitors with
popularity and two transition rules. The [record](results/native-msnbc-be2e577.json)
contains six input hashes, nine validation fits, matched test decisions,
two playbook runs, three fresh CLI refits and six inference processes.

```sh
cargo tabrivet tune examples/msnbc/next.yaml --grid examples/msnbc/ablation.yaml --run runs/click-study
cargo playbook --only msnbc
cargo playbook --only msnbc --test
cargo tabrivet train examples/msnbc/next.yaml --run runs/click-fit --quiet
cargo tabrivet benchmark runs/click-fit/best.safetensors examples/msnbc/test.csv --batch-size 1 --passes 10
cargo tabrivet benchmark runs/click-fit/best.safetensors examples/msnbc/test.csv --batch-size 256 --passes 10
```

The search selects mean validation log loss ↓ across three paired seeds.
Repeating the search reproduced all nine scores, best epochs and model
content digests. The full recipe had the lowest mean. We deployed its
first seed (42), fixed in advance. Each refit matched that checkpoint’s
`content_sha256`.

For an independent Rust check we counted training suffixes of length 0,
1 and 2, applied the [same smoothing](../docs/clicks.md#compare-the-same-visitors)
in float64 and sorted all 17 probabilities, including the exported network
predictions. All **136** top-k counts matched exactly over validation and
test. Log loss and Brier scores agreed within 2 × 10⁻⁹. On test, both the
two-section rule and the network hit 31,376 visitors at three. Another
1,154 matched only the network, 540 only the rule, and 4,206 neither.

Three runs on one Apple M5 Pro thread: **2.43 s** median CLI training
time, **15.08 MiB** median peak RSS. Training time excludes preflight,
RAM includes it. The [playbook](../examples/playbook.rs) runs a different
executable and includes file exports. Inference alternated batch order
1 → 256, 256 → 1, 1 → 256. Each process read the same 37,276-row CSV ten
times. Latency covers scoring and decoding; throughput includes CSV input.
This original run at `be2e577` stored one timing sample per batch.

## Packed training

[Watch a batch](../docs/packing.md) · [Raw timing pairs and validation fits](results/native-packed-training.json)

```sh
cargo xtask packed-training --archive
cargo xtask packed-training --previous /path/to/previous/release/tabrivet
```

The offline replay checks the evidence digest, source CSVs, recipes,
permutation and minibatch budgets, output identities, schedule and grid
selection. For fresh measurements, save a separate native release CLI
from `943729d` and run the second command in the new checkout. The
original candidate was `c3e3c21`. Use matching Rust targets, CPU settings
and build profiles. Keep both executables in place until the study ends.

For each of five workloads run one warm-up per binary, then AB/BA three
times. Measure fresh processes with seed 42. Use the recipe’s CPU
thread budget: two for Letters, one for the other workloads. Keep the fit
timer separate from process wall time and use the exit peak for RAM.
After each fit, compare training and validation fingerprints, fitted
profiles, all epoch records except timing and RAM, best and latest
`content_sha256`, and the SHA-256 of the ordered validation CSV. Export
and inspection run outside the timer. `runs/packed-training.*/` retains
the full logs, models, predictions and timing record.

Separately run the [three-size grid](../examples/msnbc/shuffle.yaml)
or use `--search runs/click-order` to reuse an existing search. The
supervisor inspects and rescores all nine saved fits. Match the two
overlapping seed-42 models to their resource runs. Minimize mean
validation log loss across seeds 42, 7 and 123; retain the first seed.
Use the [notebook](../notebooks/shuffle.ipynb) for a smaller grid on
daily rentals. Neither grid scores the test split.

## Similar shoppers

[Walkthrough](../docs/shoppers.md) · [Measured record](results/native-shoppers.json)
· [Rust lesson](../notebooks/shoppers.ipynb) · [Source and license](../examples/README.md#recommend-products-from-earlier-purchases)

```sh
cargo xtask shoppers --archive
cargo xtask shoppers
cargo xtask shoppers --include-test
```

The first verifies published evidence offline. The second creates fresh
training and validation tables, fits 12 networks and times two serving
pools. The third also prepares October–November and scores the six frozen
base and `vote200` fits on it. The commands use the same two bundled
CSVs. No network service, tree library or downloaded dataset is required.

**UCI Online Retail.** 79,150 daily purchase events, 3,977 shoppers,
128 products fixed before April. Within each 61-day window, features
and the set of eligible voters use only earlier purchases. A shopper
without both labels cannot form a training comparison but can still
vote. Each retained query includes all 128 products. Training:
241,152 rows, 1,884 queries from 1,330 distinct shoppers. Validation:
373,760 rows, 1,161 of 2,920 queries with gain. Test: 428,928 rows,
1,521 of 3,351 with gain. Only positive-gain queries enter the means.

**Design.** Use the [six-input base](../examples/retail/ranking.yaml)
and one additional feature at a time: the fraction of the weight of
the nearest 10, 50 or 200 shoppers who bought each product. Positive
binary cosine, no self, exact cross-product order then smaller shopper
ID. Accumulate in `f64`, round the ratio to `f32`. All fits read the
same CSV, ignoring unselected columns. One CPU thread, seeds 42, 7, 123,
four designs per seed, no refit after selection. Each fit chooses its
best validation epoch. Highest three-seed mean validation NDCG@10 ↑
selects 200 (0.517812 vs 0.514407). Mean MRR@10 ↑ favored 10.

**Held-out test.** Mean NDCG@10 ↑ 0.457244 → 0.464290, MRR@10 ↑
0.577766 → 0.583324. Scores are averaged, not ensembled. Bootstrap
20,000 draws of whole shopper samples, keeping each shopper’s paired
three-seed changes together. Draw with replacement from ascending IDs,
SplitMix64 state `0x243304200`, rejection before modulo. Interpolate
percentiles at `(B−1)p`. Restart the generator within each exploratory
subgroup. Intervals condition on trained models, periods, shared reference
histories and seeds; they omit selection and retraining variability.

**Reproduction checks.** A separate full sort on pre-cutoff product
sets matched all 3,131,520 exported `f32` votes bit for bit. Removing
the three vote columns recovered the original split hashes. Two runs
agreed on 12 selected model and final checkpoint content digests and
18 ordered prediction exports. A second Rust analysis checked all 18
rankings, 22 subgroup summaries and 240 bootstrap endpoints. The two
walkthroughs use the lowest validation shopper IDs with one purchase
that entered or exited the top ten at seed 42.

**Costs.** Release builds, Apple M5 Pro, Rust 1.100.1, macOS 26.4.1,
shared machine. Generating all three tables, recipes and rule reports
took 0.627 s and 8,683,520 bytes (8.28 MiB) peak RSS. Per-fit wall
includes preflight, training, validation and saves, excluding preparation,
inspection and export. Test evaluation from CSV includes model loading
and reports at 1, 3, 5 and 10. One process per measurement.

**Serving.** Use the two seed-42 checkpoints on validation. Check the
order, IDs and `f32` scores of the top ten against the CSV path before
timing sparse in-memory reranking. Each pool uses one excluded warm-up
per model and six balanced rounds. Batches of 128, both with cached
product co-purchases; time the buyer index and neighbor search inside
ranking. Whole-process wall includes loading the catalog and events,
building the snapshot, text retrieval where applicable, output checks
and exit. Peak is maximum resident RAM at exit. Full catalog: median
paired Δ rank +68.26 ms, Δ wall +68.56 ms, Δ peak +0.02 MiB. Up to 50
text matches: +69.32 ms, +68.90 ms, +0.18 MiB. Both were slower in all
six rounds. These are total times for 2,920 shoppers, not request latency.

## Same shopper model, two builds

[Charts and method](../docs/shoppers.md#same-votes-less-time) · [Raw samples](results/native-shopper-speed.json)

```sh
cargo xtask shopper-speed --archive
cargo xtask shopper-speed --previous /path/to/old/release/examples/rerank
```

The first verifies both pinned studies offline. To collect fresh timings,
build the former worker with `cargo build --locked --release --example rerank`
in a separate checkout of `85a3564`. Pass its path to the second command
in the current checkout. Use the same Rust toolchain, target and release
flags. This fits `k200` once from the bundled Retail data. Alternatively,
add `--model PATH` for the matching `run-k200-42/best.safetensors` from
`cargo xtask shoppers`. A supplied file must match the archived model
content. A local refit with a different identity is labeled separately
and must still match its own CSV reference in both workers.

**Scope.** Same Retail [validation split](#similar-shoppers), one
seed-42 model, no change to training. Compare the original heap worker
from the shopper study and a bounded buffer built on `5e6af42`. Model
content `d5edfd1d19e4237c48981e5032eacd62a5d6cd273b907f7affa4ade27778a89a`.
Both workers first export CSV shortlists outside the timings. Check
each sparse run against both exports and the original scored-list hashes,
including item IDs, order and f32 score bits. All 3,131,520 vote values
across the three regenerated split files also matched byte for byte.

**What changed.** Keep up to `2k` candidates, partition at `k−1`, then
admit only matches that beat the weakest survivor. Compare squared
cosines as integer ratios and break ties by ascending shopper ID.
Coincident buyer lists need one traversal. For two different lists, mark
the shorter and walk both when the combined length plus the shorter
length fits within the span of IDs; otherwise count over that span.
With three or more products, record only the first touch of each buyer
when visits are at most a sixth of the shopper count, or at most half
with `k ≤ visits / 128`. These are work estimates. Nearly identical
lists can still favor the heap.

**Timings.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, stock release
profile, shared machine. Per pool: two excluded warm-ups then six
alternating AB/BA rounds, fresh processes and 128-row batches. Rank
time includes indexing, neighbor search, scores and top ten. Wall adds
startup, inputs, snapshot, pool construction, validation and exit. RSS
is the maximum resident size through exit. A [paired Δ](../design/shopper-speed.md)
is the median within-round difference, new minus old, independent of
execution order. Do not subtract medians from the earlier model comparison.

| Pool | Rows | NDCG@10 ↑, both | Rank ms ↓ | Paired Δ ms | Wall Δ ms | Peak RSS Δ MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 373,760 | 0.517317 | 118.38 → 76.40 | -42.09 | -42.73 | -0.04 |
| Text top 50 | 119,852 | 0.515349 | 84.38 → 42.64 | -41.68 | -42.34 | +0.00 |

The new worker was faster in all 12 pairs. Peak RSS was lower in six.

**Separate refit check.** The [second run](results/native-shopper-refit.json)
retrained one model and used the same two binaries on a busier machine.
The checkpoint, epoch log excluding timings, selected model content and
validation predictions all matched. The buffer was faster in 6/6 full
and 5/6 text pairs. Median paired rank changes were **−68.57 ms**
and **−81.35 ms**. Peak RSS increased by **0.04** and **0.27 MiB**
respectively. [See all medians](../design/shopper-refit.md).

## RankNet pairs

[Follow a diner’s 17 comparisons](../docs/rank-pairs.md) ·
[Traversal only](results/native-rank-order.json) ·
[Traversal and deferred loss](results/native-rank-pairs.json)

```sh
cargo tabrivet check examples/restaurants/ranking.yaml --preview-query 1 --epoch 1
cargo notebooks ranking --check
cargo xtask rank-pairs --archive
cargo xtask rank-pairs --previous /path/to/previous/release/tabrivet
```

The notebook check compares every ordered pair and fitted input difference
in the viewer with the Rust training preview (432 updates, 7,566 pairs).
`--archive` verifies both pinned records offline, including the common
control, recipes, source fingerprints, sample order and result identities.
For fresh timings, build `cargo build --release --locked --bin tabrivet`
in a separate checkout of `8cfad44` and pass its path to `--previous`.
The runner builds the current release and saves all evidence in a new
`runs/rank-pairs.*/` folder. It uses training and validation data only.

| Training input | Rows | Queries | What to check |
| --- | ---: | ---: | --- |
| [Cars](../examples/cars/ranking.yaml) | 1,152 | 32 | Multiple grades per 36-option search |
| [Restaurants](../examples/restaurants/ranking.yaml) | 610 | 72 | Varying list lengths and tied ratings |
| [Online Retail](../examples/retail/ranking.yaml) | 241,152 | 1,884 | All 128 products, up to 4,096 unequal pairs per shopper |
| [Microsoft Web](../examples/msweb/ranking.yaml) | 184,928 | 5,779 | One positive and 31 sampled alternatives |
| [Generated stress case](../xtask/src/compare/rank_pairs.rs) | 524,288 | 8 | 32 grades × 2,048 candidates each; sample 32,768 of 16,642,998,272 pairs per epoch |

The runner counts unequal grades independently in CSV order. It compares
the fitted profiles, pauses the control after update 3 and finishes with
the new trainer. The second study also checks the current trainer’s pause,
including the pre-update loss. Both trainers must match the resumed fit’s
model and checkpoint `content_sha256`, all epoch metrics and ordered
validation prediction CSV. Numeric timing and memory fields are excluded
from epoch hashes. The second record stores the checkpoint losses.

Each study ran on 15 December 2026 with Rust 1.100.1, macOS 26.4.1,
Apple M5 Pro, CPU, seed 42, one thread (two for the stress case). Exclude
one warm-up per version, then time six alternating AB/BA rounds per dataset
in fresh processes. **Fit time ↓** excludes preflight. **Wall time ↓**
includes startup through exit; **peak RSS ↓** uses the process exit
counter in bytes. Data preparation, cross-version recovery, inspection
and prediction export are outside the timed fits. Compare the median
paired change within each session, keeping the original control timings
with their own candidate. Benchmark binaries are identified by SHA-256
in each record. The traversal-only build was an intermediate experiment.

## NDCG-weighted RankNet

[Explore 84 lists and the measured costs](../docs/rank-weighting.md) ·
[Frozen comparison](rank-weighting-protocol.md) ·
[Rust training kernel](../src/ranking/swap.rs) ·
[Grouped tree worker](native/rank_trees.rs) ·
[Comparison driver](../xtask/src/compare/paired/ranking.rs)

**Uniform remains the default.** Swap won validation on Retail, but
only seed 42 improved on test. Each interval below includes zero.
The table shows three-seed means on historical test splits.

| Test NDCG@10 ↑ | Uniform | Swap | XGBoost | Swap − Uniform · 95% paired interval |
| --- | ---: | ---: | ---: | ---: |
| Retail | 0.457244 | 0.456660 | 0.443890 | −0.000585 [−0.002771, +0.001675] |
| Microsoft Web | 0.556897 | 0.556745 | 0.571412 | −0.000152 [−0.001413, +0.001093] |
| Restaurants | 0.842497 | 0.832132 | 0.845882 | −0.010366 [−0.028971, +0.006407] |

Replay the [manifest](results/native-rank-weighting.json),
[ordered lists](results/rank-weighting.jsonl.gz) and
[request times](results/rank-weighting-calls.jsonl.gz) offline:

```sh
cargo xtask rank-weighting --archive
```

The 27 fits produced 54 exports containing 25,176,951 scores. An independent
Rust check sorted each complete CSV query in both tie orders. It matched
every individual score summary, query count and adoption decision; the
largest absolute difference across 582 metrics, differences and interval
endpoints was below 2 × 10⁻¹⁵. All three tree seeds produced identical
model and prediction digests within each dataset.

Run just the six restaurant networks first. Then use the official
[XGBoost 3.4.1 library](#live-xgboost) for all three datasets.

```sh
cargo xtask rank-weighting --dataset restaurants
cargo xtask rank-weighting --xgboost PATH --include-test
cargo xtask rank-weighting --archive runs/rank-weighting.EXAMPLE
```

Each fresh run prints the path to a new directory. Omit `--include-test`
to stop at validation and request timing. Omit `--xgboost` for a native
comparison. The runner builds release workers. A single fit, CSV export
or serving trial runs in its own process with one CPU thread.
The published run used Rust 1.100.1, an Apple M5 Pro and macOS 26.4.1.

| Source | Training rows / queries | Validation eligible / total | Test eligible / total | Encoded columns |
| --- | ---: | ---: | ---: | ---: |
| [Retail](../examples/retail/ranking.yaml) | 241,152 / 1,884 | 1,161 / 2,920 | 1,521 / 3,351 | 12 |
| [Microsoft Web](../examples/msweb/ranking.yaml) | 184,928 / 5,779 | 3,398 / 3,398 | 3,453 / 3,453 | 16 |
| [Restaurants](../examples/restaurants/ranking.yaml) | 610 / 72 | 23 / 28 | 26 / 28 | 38 |

Prepare the two larger datasets with the Rust playbook, without peer
votes. Each numeric feature has a value and a missing flag. Restaurants
uses eight categorical columns. Check each network against the same
training-fitted profile, then export the float32 design once per split.
The tree worker reads those values and verifies the cumulative group
boundaries returned by XGBoost. Files ending in `.groups` store a
little-endian `u32` **count** per query. `.labels` stores one little-endian
`f32` per candidate. Validation features are in `input.f32`.

All three learners keep the earliest minimum of **1 − NDCG@10 ↓**.
The tree worker computes that loss from the complete validation scores
after every round. It uses `rank:ndcg`, exponential gain, CPU histogram,
`eta=0.05`, up to 500 rounds and patience 25. The native recipes differ
only in seed and `training.rank_weighting`. Choose the native mode by
mean validation NDCG@10 ↑ over seeds 42, 7 and 123. Write `selected.json`
before preparing any test table. Verify its digest again after export.
All test sets have appeared in earlier studies.

**Read the records.** The manifest holds every validation loss, selected
step, process wall time in seconds, peak RSS in bytes, model and CSV
digests. The ordered-list trace keeps every relevance grade and all
score-tie blocks through position ten, including ties across the cutoff.
Within each block, indices start at zero in the original query. Reverse
only these blocks to check the effect of input order. Omit zero-gain
queries from relevance averages, retain them in timing. The paired
interval uses 10,000 resamples of complete test queries after averaging
the three seed differences within each query. It holds the fits fixed.

**Time and RAM ↓.** Fit and export wall time includes startup through exit.
Native workers read CSV and fit or apply preprocessing. Tree workers
start from encoded files and construct matrices. Neither includes the
playbook, compilation or separate verification. Serving starts from
identical encoded queries, including the first 128 validation queries
or all 28 diners. Time one complete query, result allocation and stable
top-ten selection per request. Tree calls construct a fresh `DMatrix`.
Exclude loading, the first call, 256 warm-ups and the full prefix check.
Rotate order over three processes per method, each timing 4,096 calls.
Use nearest-rank p50, p95 and p99 per process, then report their medians
and median requests/s ↑. The calls archive retains every nanosecond
sample and each prefix replay. RSS covers the entire worker through
exit, including verification. A missing counter is unavailable.

[Default compatibility](results/native-rank-uniform.json) uses the
[five-workload procedure](#ranknet-pairs) with `801793f` as control and
`8c3a1be` as candidate. All five cross-version resumes and 70 full fits
(including warm-ups) matched on best and latest tensor identities, epoch
metrics and ordered validation CSVs. The generated long lists exercise
sampling and recovery only. Their features encode the answer.

## Ranking ensembles

[Frozen protocol](rank-ensemble-protocol.md) · [63 native CLI reports](results/native-rank-ensemble.json) ·
[Combined tie blocks](results/rank-ensemble.jsonl.gz) · [Rust replay](../xtask/src/compare/paired/ranking/ensemble.rs) ·
[Interactive lists](../docs/rank-ensemble.md)

```sh
# Reconstruct all four cutoffs and both tie orders from the repository.
cargo xtask rank-ensemble --archive
cargo xtask rank-ensemble --archive --json > ensemble-ranks.json

# With the exact full ranking study retained locally, including its CSVs:
cargo xtask rank-ensemble --ranking runs/rank-weighting.EXAMPLE
cargo xtask rank-ensemble --archive runs/rank-ensemble.EXAMPLE --json
```

This is a retrospective replay of [NDCG-weighted RankNet](#ndcg-weighted-ranknet).
The original validation choices and previously reported test splits are
fixed. No refits. Compare **seed 42** with **the list ranked by the mean**
of scores from seeds **42, 7, 123**, added and divided in that order in
`f64`. This differs from the mean of separately measured NDCGs. Ties
keep input order. Every eligible query counts once. Zero-gain queries
still receive recommendations. The [data and feature definitions](rank-weighting-protocol.md#same-queries-three-different-questions)
apply to all three UCI datasets (CC BY 4.0).

| Dataset · RankNet rule | Training rows | Validation · rows / eligible queries | Test · rows / eligible queries |
| --- | ---: | ---: | ---: |
| [Online Retail](../docs/retail.md) · Swap | 241,152 | 373,760 / 1,161 | 428,928 / 1,521 |
| [Microsoft Web](../docs/msweb.md) · Uniform | 184,928 | 989,271 / 3,398 | 1,004,991 / 3,453 |
| [Restaurants](../docs/ranking.md) · Uniform | 610 | 238 / 23 | 251 / 26 |

Retail uses a fixed 128-product catalog, six pre-cutoff purchase and
similarity features and the next 61 days as labels. Web hides one area
and ranks all unseen areas using eight visit, text and co-visit features
from 19,522 separate reference visitors and the visible areas.
Restaurants uses eight categorical diner and venue attributes with
disjoint diners and grades 0–2. All networks use width 16, one residual
block and training-only transforms. See [settings and selection](rank-weighting-protocol.md#fit-and-select).
Official XGBoost 3.4.1 `gbtree` `rank:ndcg` uses the same encoded inputs
and its own pair construction. Its three score files are identical
within each split and dataset. It is a quality reference only.

| Dataset | Validation NDCG@10 ↑ · 42 → mean | Test NDCG@10 ↑ · 42 → mean | Test MAP@10 ↑ · 42 → mean | Test hit@1 ↑ · 42 → mean | XGBoost test NDCG@10 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retail | 0.516387 → 0.516703 | 0.460162 → 0.459056 | 0.346710 → 0.345414 | 0.459566 → 0.454964 | 0.443890 |
| Web | 0.549135 → 0.550439 | 0.557497 → 0.556835 | 0.489750 → 0.489342 | 0.361714 → 0.362583 | 0.571412 |
| Restaurants | 0.855710 → 0.868701 | 0.848130 → 0.837386 | 0.857300 → 0.855222 | 0.884615 → 0.846154 | 0.845882 |

**All three validation gains reversed on test.** The small Web hit@1
gain was three extra first-place hits. Restaurants has only 26 eligible
test diners and many ties: reversing exact ties changes Δ test NDCG@10
from −0.010743 to +0.000167. See the [quality and storage tables](../design/rank-ensemble-matches.md)
and [tie sensitivity](../design/rank-ensemble-quality.md).

**Serving.** One native inference-only release CLI on CPU, one thread,
batch size 512. Evaluate validation at 1, 3, 5 and 10 together. For each
dataset, exclude one warm-up per mode, then execute all six permutations
in order, serially. A = one resident model; B = three resident;
C = three streamed. Load includes initial verification. Evaluation includes
CSV parsing, shared preprocessing, network calls, ranking and streamed
reloads. Wall time includes startup through process exit. RSS is the
process high-water mark through exit. Each process starts fresh; the OS
file cache may be warm. These are full CSV scans, not per-request latency.

| Validation | Wall ms ↓ · A / B / C | Peak MiB ↓ · A / B / C | Paired wall ms · B − A / C − B |
| --- | ---: | ---: | ---: |
| Retail | 132.127 / 210.888 / 285.616 | 4.398 / 4.484 / 4.867 | +78.761 / +72.922 |
| Web | 503.872 / 734.988 / 1,068.776 | 4.414 / 4.523 / 4.938 | +214.414 / +315.441 |
| Restaurants | 3.743 / 4.389 / 4.832 | 4.422 / 4.539 / 4.672 | +0.624 / +0.113 |

Three resident models took longer than one in **17/18** rounds.
Streaming took longer than three resident models in **16/18** and
used more peak RAM in **18/18**. The three native files together were
only 9,732–15,348 bytes. A cap on live model weights did not translate
into a lower process peak on these small networks.

See [all medians in ms, bytes and MiB](../design/rank-ensemble-costs.md)
and [median paired differences and strict wins](../design/rank-ensemble-pairs.md).
Negative differences favor the first named mode. The JSON also contains
every measurement pair. Missing exit peaks suppress that paired memory
comparison.

**Verification.** The `--ranking` command requires the frozen study
with its original manifest. It checks CSVs, models, fitted matrices,
metadata, logs and exported scores against that study. It reconstructs
candidate means and sorts each complete query. It compares every native
score export from both modes and every top-three entry against this order,
including skipped queries. These checks are outside the timers.
Replay reads the [original grades and individual tie blocks](results/rank-weighting.jsonl.gz)
and the combined tie blocks through rank ten, including the entire last
tie. The 238 validation triples in the restaurant viewer reproduce all
three original CSV digests. Other splits keep ordered positions, not full
tail scores. The archive is sufficient to replay quality and costs;
recomputing new means from scratch requires the original columns.

Two independent Rust checks matched all **5,594,878** native mean scores,
**39,534** recommendations, **192** quality records (six metrics each),
all counts, ordered ties, 63 process reports and six paired comparisons.
Collected on Apple M5 Pro, macOS 26.4.1, Rust 1.100.1. The CLI at
`fa03b78` (`--release --no-default-features`) had SHA-256
`d883d64b182db9b37bcaa673cde09abaee63a04e6343ddd8dd12a94fc74f43d7`.

## Mean average precision at four cutoffs

[Frozen protocol](rank-map-protocol.md) · [54 CLI reports](results/native-rank-map.json) ·
[Rust replay](../xtask/src/compare/paired/ranking/map.rs)

```sh
# Reconstruct both tie orders without models, XGBoost or CSV exports.
cargo xtask rank-map --archive
cargo xtask rank-map --archive --json > map.json

# With the exact original exports from the full ranking study:
cargo xtask rank-map --ranking runs/rank-weighting.EXAMPLE
cargo xtask rank-map --archive runs/rank-map.EXAMPLE --json > local.json
```

We reused the [27 fits above](#ndcg-weighted-ranknet). The native
validation choices by NDCG@10 were Swap, Uniform and Uniform. MAP@k ↑
gives each eligible query equal weight. Add precision at every positive
rank through k and divide by `min(k, total positives)` per query.
The means below use seeds 42, 7 and 123 and earlier rows first on ties.
These are diagnostics on the same held-out lists.

| Test MAP@10 ↑ | Uniform | Swap | XGBoost 3.4.1 |
| --- | ---: | ---: | ---: |
| Online Retail | 0.344231 | 0.342623 | 0.328082 |
| Microsoft Web | 0.489048 | 0.488781 | 0.502396 |
| Restaurants | 0.865037 | 0.860125 | 0.857509 |

`runs` contains every seed and `summaries` indexes each triplet in seed
order. Both include all six metrics at 1, 3, 5 and 10. Replay checks the
SHA-256 of the [original manifest](results/native-rank-weighting.json)
and [compressed trace](results/rank-weighting.jsonl.gz), reconstructs
grades and **complete** tie blocks through position ten and reverses
only those ties. Counts must agree exactly; the absolute tolerance on
metrics is `1e-12`. An independent stable full sort in both directions
from the original CSVs agreed exactly on all 4,752 counts, cutoffs and
scores. MAP@1 equaled hit rate; on Web MAP equaled MRR at every cutoff.

Fresh measurement additionally checks all six label CSVs, 54 score CSVs,
row order against the trace and the CLI digest before and after scoring.
It requires byte-identical exports. For other exports use `cargo tabrivet
score-ranking` directly. The original files aligned by position; use
`--row-id` for an extra exact check when both files carry candidate IDs.

The first complete run used a release inference-only CLI (`4faca71`),
Rust 1.100.1 on an Apple M5 Pro with macOS 26.4.1. We ran 54 fresh
processes serially: **25,176,951** rows, **118,602** queries,
**86,238** eligible and **249,894** positive rows across repeated
exports. Reading, hashing, parsing and scoring took **4.149 s** in
total. Wall time through exit totaled **4.615 s**, including the first
process at **433.213 ms** (65.793 ms scoring). No runs were discarded.
Exit peak RSS ranged from **3,817,472 to 3,850,240 bytes** (3.641–3.672 MiB).
The CLI’s earlier snapshot precedes JSON output. The summaries use the
median of each clock and the **exit** counter across three seeds; a
missing peak makes that median null. These are costs of reading existing
predictions. See the previous section for fitting, export and serving.

## Repeated ranking IDs

[Protocol before implementation](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/529a28b/benchmarks/rank-ids-protocol.md)
· [154 process records](results/native-rank-ids.json)
· [Rust worker](native/rank_scores.rs)
· [All paired times, throughput and peak bytes](../docs/rank-map.md#when-a-query-id-repeats)

```sh
cargo xtask rank-ids --archive
cargo xtask rank-ids --archive --json > rank-ids.json
```

**Keep the change.** On the original pair of Retail files, reusing
an already checked ID won six of six wall comparisons. The secondary
Retail SDK check won all six operation comparisons. All exit peaks
were available. No paired slowdown exceeded both 5% and 0.5 ms.
Peak RSS increased at most **32,768 bytes** on the paired measure.

| Uniform 42 · test | Rows · queries | Exact repeats | MAP@10 ↑ | Two-file wall ms ↓ | Paired Δ ms · wins | Peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retail | 428,928 · 3,351 | 425,577 | 0.343326 | 96.605 → 87.199 | −9.284 · 6/6 | 3.781 → 3.766 |
| Microsoft Web | 1,004,991 · 3,453 | 1,001,538 | 0.489750 | 206.766 → 205.121 | −0.686 · 3/6 | 3.734 → 3.766 |
| Restaurants | 251 · 28 | 223 | 0.857300 | 3.154 → 3.155 | +0.031 · 3/6 | 3.750 → 3.758 |

The [original training and splits](#mean-average-precision-at-four-cutoffs)
stay fixed. The repeated ID is 31 bytes on Retail, six on Web and five
on Restaurants. Two-file scoring includes both original CSVs and their
digests. The combined CLI reads only the three fields needed to score.
The SDK preloads the combined CSV and times `new`, `push` and `finish`
on decoded inputs, checking every result outside this clock. The SDK’s
wall and RAM include those rows in memory. For example, on Web its
62.00 MiB peak includes 1,004,991 decoded rows and the file text.

| Decoded input · passes | Scoring ms ↓ | Paired Δ ms · wins | Million rows/s ↑ | Peak MiB ↓ | Paired Δ bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retail ×4 | 47.022 → 14.406 | −32.121 · 6/6 | 36.49 → 119.10 | 39.172 → 39.188 | +16,384 |
| Microsoft Web ×2 | 25.320 → 10.854 | −14.411 · 6/6 | 79.38 → 185.19 | 62.000 → 62.000 | 0 |
| Restaurants ×8,192 | 51.179 → 38.020 | −13.898 · 6/6 | 40.18 → 54.08 | 2.094 → 2.109 | +16,384 |
| Singletons ×32 | 81.217 → 85.645 | +3.462 · 1/6 | 25.82 → 24.49 | 6.414 → 6.406 | 0 |

On the 65,536 synthetic singleton queries, the extra comparison always
missed. SDK operation time rose **4.26%** (paired Δ / control median).
One-file scoring rose **0.129 ms**. For the six real CSV workloads,
paired median scoring time fell in all six; the two tiny Restaurants
files had slightly higher paired wall times. There is no reduction in
the size of the bounded ranking heap or the file buffers.

**How to repeat.** Use Rust 1.100.1. In a checkout of `7944c0a`, run
the following commands, preserving the control binaries in a separate
directory. Use `.exe` on Windows. Both binary builds are inference-only.

```sh
cargo build --locked --profile inference --no-default-features --bin tabrivet
cargo build --locked --profile inference --no-default-features --example rank_scores
mkdir runs/control
cp target/inference/tabrivet target/inference/examples/rank_scores runs/control/
```

In the checkout with the candidate (`80dee07` for these measurements),
pass that control folder and the full [rank-weighting run](rank-weighting-protocol.md).
Both workers are rebuilt with the same flags. Check the output with:

```sh
cargo xtask rank-ids --ranking runs/rank-weighting.YOUR_RUN --previous runs/control
cargo xtask rank-ids --archive runs/rank-ids.YOUR_RUN
```

First complete run on an Apple M5 Pro with macOS 26.4.1. One caller,
fresh processes in series. Warm both builds on each input, then reverse
the order every pair for six pairs. We kept **129,754,968** measured row
visits and **21,625,828** warm-up visits separately. The new CLI’s first
warm-up took **374.827 ms** wall vs **79.389 ms** inside scoring. Wall
includes startup, output and exit. Each Δ is a median of paired
differences. Throughput uses the median operation time. JSON also gives
the distribution of per-process rates. We use the exit peak where
available (macOS and Linux); missing measurements suppress the paired
RAM estimate and prevent a passing decision.

Every process reproduced the exact expected JSON apart from timing and
memory. The report hashes include file digests and SDK pass counts.
An independent Rust check verified all four binaries, ten input files,
468 score and count fields and 330 metric pairs. A separate differential
test matched 26 successful reports and 42 expected failures on both
CLIs, including Unicode IDs, signed-zero ties and misaligned files.

## CPU ranking sessions

[Compare all 12 inputs](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/rank-session.html#compare-one-round) ·
[Frozen protocol](rank-session-protocol.md) ·
[Timings and counts](results/native-rank-session.json.gz) ·
[Worker](native/rank_calls.rs) · [Allocator probe](native/rank_alloc.rs)

The session returned the same scores and indices as batch prediction
followed by `ranking::top_k`. It avoided heap activity on every warmed
pass, but met the speed criteria on **8 of 12** inputs. The primary
comparison, **Retail dense**, missed on time, faster rounds and p99.

| Median paired time change ↓ | Dense | Parsed rows | CSR | Cached vectors | Retained bytes at k = 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retail | +0.28% | +3.81% | −0.53% | **−36.03%** | 496 |
| Microsoft Web | **−3.10%** | +0.83% | **−3.45%** | **−55.45%** | 512 |
| Restaurants | **−5.50%** | **−6.21%** | **−4.60%** | **−66.55%** | 600 |

Bold meets every speed criterion. Subtract batch from session in each
round, take the median, then divide by the batch median. Require at
least five faster rounds out of six, a time drop of at least 2%, a p99
rise of at most 5% and at most 1 MiB extra peak RSS. Compare exact
integer median sums before rounding. With missing peaks the speed
decision is withheld. Peak RSS fell in **72 of 72** measured pairs.
On Retail dense the paired change was −90,112 bytes (−0.086 MiB);
p99 rose 4,521 ns. See [every warm time](../design/rank-session-time.md),
[range and rate](../design/rank-session-rates.md), [latency](../design/rank-session-latency.md),
[startup](../design/rank-session-startup.md), [wall time and RSS](../design/rank-session-process.md)
and [one-pass allocator counts](../design/rank-session-allocations.md).

```sh
# Offline: recompute from the checked-in results.
cargo xtask rank-session --archive

# Fresh: keep the complete three-dataset run, including prefix files.
cargo xtask rank-weighting
cargo xtask rank-session --ranking runs/rank-weighting.EXAMPLE
cargo xtask rank-session --archive runs/rank-session.EXAMPLE
```

Substitute the directories printed by each command. The first live
command prepares the larger datasets and trains the native models.
An existing [three-dataset comparison](#ndcg-weighted-ranknet) works
too. No XGBoost or test split is needed. The serving run requires
the original seed-42 Uniform model contents and validation inputs.
The driver verifies the CSV, group counts and encoded prefix bytes.
It checks the model file before and after collection and checks model
content and top-ten results in each timing worker.

One pass covers the first 128 Retail shoppers (16,384 candidates),
128 Web visitors (37,259) and all 28 diners (238), including zero-gain
queries. An independent stable sort of the original float32 validation
scores gives **53,881 candidates** and **2,773 returned positions**.
Check SHA-256 over all lists at both `k=10` and `k=65,536`, covering
every candidate. Exact ties retain input order, including three
restaurant ties spanning ranks ten and eleven. The [input adapter](native/rank_inputs.rs)
also compares freshly transformed rows with the fitted float32 values
bit for bit. The cached-vector comparison times only the output layer
and selection, excluding the cost of computing hidden vectors.

**Apple M5 Pro, macOS 26.4.1, Rust 1.100.1.** One caller, release
`--no-default-features`. For each input, use two independent clocks
with one excluded process per side and six alternating pairs each.
The outer loop measures elapsed time and throughput on loaded queries.
Use these processes for wall time and peak through exit. The second
clock records individual calls in exact nanosecond bins. Nearest-rank
p50/p95/p99 are per process, then summarized by their medians.
Keep all sub-tick samples: 2,853 of 86,016 measured session calls for
restaurant vectors had a zero reading. Across both clocks: **336
processes**, 48 excluded, 2,162,688 measured calls.

Each of **12 separate probes** checked silent traversal and visible
allocation, growth and release controls, then compared one warmed
pass per API. Session allocations, resizes and frees were all zero.
Retained capacity covers one encoded row, two hidden vectors, the
selection heap and the output slice. It excludes model weights and
caller-owned inputs. Use the batch API to collect scores in input order.

## Ranking ensemble sessions

[Inspect all nine inputs](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/ensemble-session.html#compare-one-request) ·
[Frozen protocol](ensemble-session-protocol.md) ·
[Scores, clocks and allocations](results/native-ensemble-session.json.gz) ·
[Collector and replay](../xtask/src/compare/rank_session/ensemble.rs)

**Eight of nine inputs met the speed rule.** Both paths used the
same three resident RankNet models. On the primary input, Retail
with parsed rows, warm time fell from **60.607 to 56.334 µs/query**.
The session won five of six rounds, with a median paired change of
**−3.749 µs (−6.19%)**. Process peak RAM fell from **3.992 to 3.906 MiB**.
The [quality comparison](#ranking-ensembles) covers whether to use
three models in the first place.

| Median paired warm time change ↓ | Parsed rows | Dense | CSR | Session bytes at k = 10 |
| --- | ---: | ---: | ---: | ---: |
| Retail · Swap | **−6.19%** | **−8.68%** | **−6.15%** | 512 |
| Microsoft Web · Uniform | −6.71% | **−5.72%** | **−5.36%** | 528 |
| Restaurants · Uniform | **−12.64%** | **−8.94%** | **−18.51%** | 528 |

Bold requires five strict warm wins or more, at least 2% less time,
at most 5% higher p99 and at most 1 MiB more peak RAM, with all peaks
available. Subtract batch from session in each pair, take the median,
then divide by the batch median for percentages. **Web · Rows** was
faster on the outer clock six times, but paired p99 rose **47.458 µs
(19.28%)**. Across all 54 pairs the session won 52 on warm time, 51
on process wall time, 38 on p99 and 54 on peak RAM. Individual peak
savings ranged from 32 to 592 KiB.

```sh
# Replay without model files. Add --json for the individual pairs.
cargo xtask ensemble-session --archive

# Fresh collection from an existing or newly generated ranking run.
cargo xtask rank-weighting
cargo xtask ensemble-session --ranking runs/rank-weighting.EXAMPLE
cargo xtask ensemble-session --archive runs/ensemble-session.EXAMPLE --json
```

Use the directories printed by the commands. Keep the original
[ranking inputs and native exports](#ndcg-weighted-ranknet), including
`prefix.groups`, `prefix.f32`, the validation CSV, and each selected
fit’s validation scores and `best.safetensors`. The collector checks
these against the original fitted inputs, model content IDs and score
digests. The [adapter](native/rank_inputs.rs) verifies that freshly
encoded rows match the dense prefix bit for bit. CSR omits zeros.
Only parsed rows include feature encoding in the warm timer.

Take the first 128 complete validation queries in file order for
Retail (16,384 candidates) and Web (37,259), plus all 28 diners (238).
Keep all 70 queries without positive grades. The archive includes
**161,643 native scores**. Recompute 53,881 means in seed order
42, 7, 123 using `f64`. A stable full sort checks all ranks and all
2,773 returned positions at `k=10`. Hash list lengths and indices
as little-endian `u32` and scores as little-endian `f64`. Each record
binds its complete clocks and probe to the request and both binaries.

**Apple M5 Pro, macOS 26.4.1, Rust 1.100.1.** One caller, release
`--no-default-features`. Kept the first complete run, serially.
[Time both APIs](native/rank_calls.rs) in fresh processes, alternating
order from batch first. Batch materializes every score and calls
`ranking::top_k`; the session returns borrowed hits. Consume every index
and score and drop owned results inside the timer. Exclude model load,
input preparation, session setup, first call, hashing and warm-up.

For each API, input and clock, discard one process and keep six.
Run 32 passes on Retail and Web (4,096 calls each process), 512 on
Restaurants (14,336). The outer clock gives warm time, throughput,
wall time and peak RSS through exit. Separate processes measure
nearest-rank p50/p95/p99 from exact nanosecond counts. **252 timing
processes**, 36 excluded, **1,622,016 measured calls** across the
two clocks. Nine [allocator probes](native/rank_alloc.rs) checked
quiet and positive controls, then one warmed pass per API. Session
capacity stayed fixed with zero allocations, resizes or frees.
Batch allocated 21,203,380 bytes across those passes. This cumulative
traffic differs from the peak live memory of any process.

## CPU projection at width 16

[Compare the two builds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/rank-projection.html#compare-the-same-call) ·
[Frozen protocol](rank-projection-protocol.md) ·
[Measurements](results/native-rank-projection.json.gz) ·
[Collector and replay](../xtask/src/compare/rank_session/projection.rs)

The [session study](#cpu-ranking-sessions) compared APIs. Here we
**hold the API fixed** and change the [packed projection](../src/model/row.rs).
At output width 16, a local array holds all sums until the last active
input. This applies to dense, residual and sparse scoring. The scalar
head, input order, float32 multiply and add, and SiLU stay the same.
We kept the change: the first complete run passed all adoption checks.

| Median paired warm time change ↓ · Batch / Session | Dense | Parsed rows | CSR | Cached vectors (control) |
| --- | ---: | ---: | ---: | ---: |
| Retail | −43.68% / **−42.86%** | −41.07% / −40.78% | −43.61% / −42.73% | −3.83% / −10.50% |
| Microsoft Web | −46.57% / −47.55% | −43.12% / −43.61% | −46.15% / −47.07% | −2.04% / −1.99% |
| Restaurants | −28.98% / −30.81% | −19.34% / −17.69% | −37.94% / −40.32% | **+2.19%** / −0.75% |

**Primary: Retail dense session.** Median time per 128-product query
fell from 14,080.1 to 7,998.6 ns. Paired Δ was −6,034.1 ns, p99
−6,979 ns, wall time −25.53 ms per process and peak RSS **+16,384
bytes** (3.188 → 3.203 MiB). Take the median of the six within-round
differences, divided by the previous median for percentages. Use signed
integer middle sums for the decision, before rounding.

- All **18/18** projected workloads had ≥5/6 wins and a drop ≥5%
  (required: primary and ≥15/18, none >2% slower). Warm and wall
  times fell in **108/108** pairs, p99 in **107/108**. No median
  paired p99 rose >5% (required for primary). All paired median
  peak changes were within the +1 MiB limit; only **43/108**
  individual pairs used less RAM.
- The six vector controls bypass both projections inside the warm
  timer. Their movement, including the slowdown in restaurant batches,
  limits attribution to the arithmetic alone. Process costs still
  include computing the vectors. These controls do not enter the decision.
- See [times](../design/rank-projection-time.md),
  [controls](../design/rank-projection-controls.md),
  [rates and ranges](../design/rank-projection-rates.md),
  [latency](../design/rank-projection-latency.md),
  [startup](../design/rank-projection-startup.md) and
  [wall time and peak RAM](../design/rank-projection-process.md).

**Scope.** One CPU caller, Apple M5 Pro, macOS 26.4.1, Rust 1.100.1,
release `--no-default-features`. Same [validation prefixes](rank-session-protocol.md#fixed-inputs)
and Uniform seed-42 models, with one width-16 residual block. Reuse
all 284 lists in order. Each process runs 32 passes for Retail and Web
(4,096 calls) or 512 for Restaurants (14,336). Each API, input and
clock has one excluded process per build, then six alternating pairs,
previous first in round one. **672 timing processes**: 96 excluded,
4,325,376 measured calls across the two clocks.

The [worker](native/rank_calls.rs) records loading, session creation
and first call separately. A full fingerprint pass precedes timing.
The warm loop includes encoding for parsed rows, scoring, stable top-ten
selection, reading indices and scores, and dropping owned outputs.
CSV parsing, input preparation, startup, verification and reporting
contribute to process wall time and peak through exit, outside that loop.
Use only outer-clock processes for those costs. Compute nearest-rank
percentiles per latency process, then take medians. Keep every tick,
including 3,806 → 3,094 zero readings for restaurant vector sessions.
In **24 separate probes**, [allocation counts, bytes and retained capacities](../design/rank-session-allocations.md)
matched across builds. Both warmed sessions had zero heap events.

```sh
# Offline: recheck the archive, reconstruct both clocks and decide.
cargo xtask rank-projection --archive

# Fresh: build the previous workers in a separate target directory.
git worktree add --detach ../rank-before f08563d
cargo build --locked --release --no-default-features --manifest-path ../rank-before/Cargo.toml \
  --target-dir ../rank-before/target --example rank_calls --example rank_alloc --bin tabrivet

# Reuse a complete three-dataset run or prepare it once with this command.
cargo xtask rank-weighting
cargo xtask rank-projection --previous ../rank-before/target/release/examples \
  --ranking runs/rank-weighting.EXAMPLE
cargo xtask rank-projection --archive runs/rank-projection.EXAMPLE
```

Substitute the printed directories. The measured workers used `f08563d`
and `54a432c`; the new driver builds the **current checkout** for the
second side. Its archive records all four executable digests. No test
split or XGBoost is required. The driver verifies model identity,
validation CSV, fitted inputs, groups and the top-ten and full rankings
as in the session study. A separate cross-build check matched all
**862,096** hidden float32 values from dense and CSR prefixes, **53,881**
scores and **2,773** returned positions. This also checks that close
scores did not change order.

To check hidden values outside the timer, export the same prefix with
both CLIs. These three CSVs have one physical line per record. Use
`msweb` with 37,260 lines or `restaurants` with 239 to repeat the
Retail example. The header is included in each count.

```sh
cargo build --locked --release --no-default-features --bin tabrivet --target-dir target
d=runs/rank-weighting.EXAMPLE/retail
head -n 16385 "$d/validation.csv" > "$d/hidden-input.csv"
../rank-before/target/release/tabrivet embed "$d/uniform-42/best.safetensors" \
  "$d/hidden-input.csv" --output "$d/before.csv"
target/release/tabrivet embed "$d/uniform-42/best.safetensors" \
  "$d/hidden-input.csv" --output "$d/after.csv"
cmp "$d/before.csv" "$d/after.csv"
```

The CSV values round-tripped to the original float32 bits. SHA-256
of the CLI exports on this host:

```text
ec29f7d2da73c08fb1fd6fbef19d0a095b4e69ae8b8182223610f02edfc78daa  retail
7cfe2347f0a31f994140b568ac357c1f86a0c42de040366d5ccf2d130b974384  msweb
7c51d43665201500e48f0b73bd8ac88fc4acce402c51199c92bfac86a4a764b4  restaurants
```

## CPU ranking with categorical inputs

[Compare the six rounds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/rank-inputs.html#compare-the-same-model) ·
[Frozen protocol](rank-inputs-protocol.md) · [Models and input identities](results/rank-inputs-fixtures.json) ·
[Measurements](results/native-rank-inputs.json.gz) · [Collector and replay](../xtask/src/compare/rank_session/inputs.rs)

`RankSession::rank` previously cleared and scanned a whole fitted row.
Now it keeps just the numeric prefix, then adds each active categorical
weight column in input order before SiLU. The two builds scored the
**same fitted model** in each row. We kept the change after the first
complete run passed the predeclared checks.

| Parsed rows | Warm µs/query ↓ | Paired change | Faster | Session bytes ↓ | Paired peak RSS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retail · Key | 21.405 → 16.377 | −24.85% | 6/6 | 1,016 → 496 | +8 KiB |
| Microsoft Web · Key | 76.590 → 42.444 | **−43.63%** | 6/6 | 1,696 → 512 | +400 KiB |
| Restaurants · Base | 1.943 → 1.889 | −2.57% | 4/6 | 600 → 448 | +8 KiB |
| Restaurants · Key | 3.052 → 2.722 | −15.13% | 5/6 | 1,124 → 448 | +40 KiB |

**Primary: Microsoft Web · Key.** Median throughput rose from 13,058 to
23,562 queries/s ↑, p99 fell from 103,250 to 64,979.5 ns ↓ (paired
−46,042 ns) and wall time from 352.68 to 207.13 ms ↓. Process peak RAM
rose from 11,165,696 to 11,591,680 bytes (10.648 → 11.055 MiB). The
median of the six differences was **+409,600 bytes**, distinct from the
difference of medians. Divide paired changes by the previous median for
percentages. Use signed integer middle sums before rounding.

* **3/4** categorical workloads including the primary met both speed
  thresholds (≥5% lower paired warm time and ≥5/6 wins). None rose >2%,
  exceeded +1 MiB paired peak or had a paired p99 increase >5%. Among
  24 individual pairs, warm time fell in 21, p99 and wall time in 19
  each, peak RSS in nine.
* The [eight controls](../design/rank-inputs-controls.md) cover numeric-only
  rows and all six precomputed CSR inputs. Web Key CSR was **0.33% slower**.
  Four controls exceeded +5% paired p99: Retail Base rows +11.53%,
  Retail Key CSR +5.28%, Restaurants Base CSR +24.24% and Key CSR +5.01%.
  They bypass the categorical lookup inside the timer.
* Both builds had **zero warmed session heap events** across 24 probes.
  The batch controls matched. Capacity fell by four bytes per fitted
  categorical channel on both APIs. See [buffers](../design/rank-inputs-buffers.md),
  [times](../design/rank-inputs-time.md), [rates and ranges](../design/rank-inputs-rates.md),
  [latency](../design/rank-inputs-latency.md), [startup](../design/rank-inputs-startup.md)
  and [process costs](../design/rank-inputs-process.md).

**Inputs.** Base reuses the [Uniform RankNet seed-42 models](rank-weighting-protocol.md).
Key appends one exact categorical feature to each training recipe. Each
run uses a width-16 network with one residual block and selects the
earliest best validation NDCG@10. No test split or predictive comparison.
Keep the first complete validation queries including zero-gain lists.

| Dataset | Training rows | Key (training levels) | Key epoch | Fitted width Base → Key | Validation queries / candidates |
| --- | ---: | --- | ---: | ---: | ---: |
| Retail | 241,152 | `item` (128) | 3 | 12 → 142 | 128 / 16,384 |
| Microsoft Web | 184,928 | `area` (294) | 2 | 16 → 312 | 128 / 37,259 |
| Restaurants | 610 | [`venue` (129)](../examples/restaurants/venue.yaml) | 19 | 38 → 169 | 28 / 238 |

A separate Rust calculation refit the input layouts from training
rows and read SafeTensors in output-major order. It reproduced **14,793,354**
float32 input cells, **107,762** scores and **5,546** returned indices
and scores across 568 model/query combinations. The restaurant prefix
includes 65 missing fields and one unknown venue, `135011`. Both builds
matched the top-ten and complete list hashes on parsed rows and CSR.
An additional per-query allocator check covered both `k = 10` and
`k = 65,536`: 4,544 warmed session calls with zero heap events. The
22,184 top-ten and 431,048 full-list index/score pairs matched batch
results bit for bit across both formats and builds.

**Clocks.** One caller on Apple M5 Pro, macOS 26.4.1, Rust 1.100.1.
Use [the two clocks](rank-projection-protocol.md#fresh-paired-experiment)
with the session API and `k = 10`. Repeat the prefix 32 times on Retail
and Web or 512 times on Restaurants. Each of the 12 workloads has two
excluded processes per clock, then six alternating pairs, previous first.
**336 timing processes**, 48 excluded, **2,162,688 measured calls**.
The outer timer includes preprocessing for parsed rows, scoring, selection
and reading all returned scores and indices. Use those processes for
wall time and peak RSS through exit, including CSV loading, input
preparation and result checks. Compute nearest-rank percentiles in
separate processes, then take their medians.

```sh
# Offline replay. Use --json with --archive for individual pairs.
cargo xtask rank-inputs --archive

# Fresh run. Keep the baseline executables outside the current build.
git worktree add --detach ../rank-inputs-before a168f28
cargo build --locked --release --no-default-features \
  --manifest-path ../rank-inputs-before/Cargo.toml \
  --target-dir ../rank-inputs-before/target --example rank_calls --example rank_alloc

# Reuse a full three-dataset rank-weighting run or create one here.
cargo xtask rank-weighting
cargo xtask rank-inputs --prepare runs/rank-weighting.EXAMPLE
cargo xtask rank-inputs --fixtures runs/rank-fixtures.EXAMPLE \
  --previous ../rank-inputs-before/target/release/examples
cargo xtask rank-inputs --archive runs/rank-inputs.EXAMPLE --json
```

Substitute the printed directories and keep other builds and benchmarks
idle during measurement. The archive used `a168f28` → `3547401`; a fresh
run compares the saved workers to the **current checkout**. Preparation
checks training and validation identities, fitted prefixes, selection
history and model content. Replay binds each observation to all four
worker digests, its model file, input format and expected response.
To reconstruct `request_sha256`, hash the UTF-8 compact JSON array
`[workers.calls, workers.alloc, model_file_sha256, output]`. `output`
is an object with keys `content_sha256`, `format`, `top_sha256` in
that order. Both worker arrays use previous then current.

## CPU projection at width 32

[Compare requests and rows](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/row-projection.html#compare-request-and-row-rates) ·
[Frozen protocol](row-projection-protocol.md) ·
[Measurements](results/native-row-projection.json.gz) ·
[Collector and replay](../xtask/src/compare/paired/piecewise/inference.rs)

**Should we extend the [width-16 change](#cpu-projection-at-width-16)
to the default width?** Yes under the advance rule. For one dense
Abalone Scalar row, the primary workload, warm time fell from **386.5
to 347.6 ns** (paired −39.9 ns, −10.31%, six wins), p99 from **459 to
417 ns** and wall time by a paired **7.004 ms** per process. Peak RSS
was **2,785,280 → 2,777,088 bytes** (2.656 → 2.648 MiB), with a
paired median difference of **zero bytes**.

| Paired warm time change ↓ | Dense · 1 | Dense · ≤64 | CSR · 1 | CSR · ≤64 |
| --- | ---: | ---: | ---: | ---: |
| Airfoil Scalar | −14.08% | −12.41% | −12.61% | −14.49% |
| Airfoil Ramp 9 | −11.59% | −13.42% | −13.13% | −15.01% |
| Abalone Scalar | **−10.31%** | −11.28% | −14.55% | −14.60% |
| Abalone Ramp 9 | −10.93% | −11.10% | −14.32% | −15.34% |
| Bank Scalar | −9.80% | −10.06% | −16.19% | −13.87% |
| Bank Ramp 9 | −8.89% | −10.60% | −14.32% | −12.32% |

- All **24/24** dense and sparse cases met the 5% reduction and five-win
  rule (required ≥20, none >2% slower). [Warm time](../design/row-projection-time.md)
  and [wall time](../design/row-projection-process.md) fell in **144/144**
  pairs. Paired median peak changes ranged from −40 to +32 KiB
  (limit +1 MiB); 62 pairs fell, 43 tied and 39 rose.
- [p99](../design/row-projection-latency.md) fell in **90/144** pairs.
  The 5% upper limit applied to the primary case. **Six** other cases
  exceeded it; the largest was Airfoil Ramp 9, CSR ≤64, at **+31.15%**.
  [All flags](../design/row-projection-flags.md) include a seventh on a
  cached-vector control. Of [12 controls](../design/row-projection-controls.md),
  six got faster and six slower. Their warm calls skip the changed layers.
  Exclude them from adoption but count vector preparation in wall time and RAM.
- For each measure take the median of six within-round differences.
  Divide that by the previous median for percentages. Apply thresholds
  to signed integer middle sums before rounding. [Rates](../design/row-projection-rates.md)
  use actual row and request totals, including the 51, 5 and 46 rows
  in the final short batches of Airfoil, Abalone and Bank.

**Scope.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, native release,
one CPU caller. Use both seed-42 encodings from [Numeric ramps](#numeric-ramps)
in file order. Repeat each validation matrix 512, 384 or 20 times,
respectively. The [worker](native/row_calls.rs) times scoring, consuming
and dropping results. [Load and first call](../design/row-projection-startup.md),
preparation of encoded inputs and one verification pass fall outside
the warm clock. Use outer-clock processes for wall time through exit
and peak RSS. Use separate processes for nearest-rank percentiles,
keeping 1,095,457 → 1,096,136 measured zero ticks.

The first complete run had **1,008 timing processes**. For each
clock and workload, exclude the first process per build, then alternate
launch order over six pairs, previous first in round one. The 864
measured processes made **72,591,552 requests covering 142,818,048
rows**. An independent Rust calculation reconstructed all 40,422
histogram bins and the decision. [72 allocator probes](native/row_alloc.rs)
matched [heap events and bytes](../design/row-projection-heap.md), model
content and prediction CSVs. An output-major reference derived the
six hidden digests from 575,872 little-endian float32 values in 17,996
rows. No tolerance or row sampling.

```sh
# Offline replay, including the twelve controls.
cargo xtask row-projection --archive

# For fresh measurements, build the old workers separately.
git worktree add --detach ../row-before c2a9623
cargo build --locked --release --no-default-features --manifest-path ../row-before/Cargo.toml \
  --target-dir ../row-before/target --example row_calls --example row_alloc

# Or reuse the printed directory of an existing piecewise run.
cargo xtask piecewise
cargo xtask row-projection --piecewise runs/piecewise.EXAMPLE \
  --previous ../row-before/target/release/examples
cargo xtask row-projection --archive runs/row-projection.EXAMPLE
```

Replace `.EXAMPLE` with the printed suffix. The measured source was
`c2a9623` → `9701f4e`; the driver builds the current checkout for side
two. Both use the same workers. No XGBoost or test export is needed.
Each process checks its output against the fixed workload. Replay also
checks a workload identifier over the four worker digests, model file
digest and expected output, so equal-length timing series cannot be
accidentally exchanged. These identifiers were added to the first run
after collection; stripping them reproduced all **656,856** original
uncompressed bytes. The published gzip has a separate pinned SHA-256.

## Shared ensemble inputs

[Frozen protocol](ensemble-inputs-protocol.md) ·
[Raw processes and histograms](results/native-ensemble-inputs.json.gz) ·
[Collector and replay](../xtask/src/compare/paired/piecewise/inference.rs) ·
[Try individual rounds](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/ensemble-inputs.html#compare-the-same-request)

**Does it pay to encode a request once for three networks?** Yes on
these workloads. On Bank Ramp 9 with up to 64 rows, the primary
comparison, warm time fell from **66.30 to 52.24 µs/request**. Paired
change **−14.31 µs (−21.59%)**, six wins. Throughput rose from
**963,176 to 1,222,543 rows/s**. The same models supplied exactly
the same probabilities. These are CPU SDK calls. CSV prediction already
encoded each batch once.

| Raw request · paired warm time change ↓ | 1 row | Up to 64 | Rows/pass | Channels |
| --- | ---: | ---: | ---: | ---: |
| Airfoil Scalar | −2.86% | −2.10% | 307 | 10 |
| Airfoil Ramp 9 | −6.09% | −4.70% | 307 | 18 |
| Abalone Scalar | −5.38% | −6.23% | 453 | 19 |
| Abalone Ramp 9 | −8.51% | −10.91% | 453 | 27 |
| Bank Scalar | −18.59% | −20.31% | 8,238 | 60 |
| Bank Ramp 9 | −20.45% | **−21.59%** | 8,238 | 68 |

- **Decision:** 9/12 [raw workloads](../design/ensemble-inputs-time.md)
  passed both speed checks (≥5% faster and ≥5/6 wins; six workloads
  required). All twelve improved on paired median time. Warm time
  fell in 70/72 pairs and [wall time](../design/ensemble-inputs-process.md)
  in 68/72. Paired peak RSS changes ranged from −112 to 0 KiB. The
  primary process went from **100.186 to 79.813 ms** and **7,872,512 to
  7,790,592 bytes** (7.508 → 7.430 MiB); paired change −90,112 bytes.
- **Latency:** primary p99 **114.604 → 79.459 µs** (paired −21.38%).
  Only the primary had a p99 limit (+5%). Abalone Scalar ≤64 had a
  **12.24% increase**, despite faster average calls. [All three flags](../design/ensemble-inputs-flags.md)
  include two single-fit controls. [Full percentiles](../design/ensemble-inputs-latency.md).
- **Controls:** hold the API fixed between builds. With three fits and a
  precomputed dense matrix, paired warm time rose in 9/12 cases
  (median change +0.46%, largest +2.41%). With only seed 42 and raw
  rows, time rose in 4/12 (median −0.36%). [Neither control](../design/ensemble-inputs-controls.md)
  had repeated encoding to remove. Neither counted toward speed adoption.
- **Allocation:** the [72 probes](native/ensemble_alloc.rs) run separately
  from the clocks, with quiet and allocating controls. Both builds freed
  every allocation and recorded zero resizes. For 129 Bank Ramp 9
  batches, **26,649 → 26,391 allocations**, **8,106,408 → 3,624,936
  bytes**. [Pass totals](../design/ensemble-inputs-heap.md) measure
  cumulative traffic. Peak RSS measures memory resident at one time.
  In a separate check, we recorded the allocation counters around
  each request, including drop. All **284** multi-row Raw calls saved
  exactly two allocations and `8 × fitted width × actual rows` bytes.
  All five counts matched on each of the other **54,556** request pairs.
  Summing by pass reproduced all 72 archived probes.

**Reconstruction.** Reuse the [numeric ramps study](#numeric-ramps)
validation files and 18 selected TabRivet checkpoints in seed order
42, 7, 123. Five numbers for Airfoil; seven numbers and one category
for Abalone; three numbers and eight categories for Bank. Verify the
raw CSVs, encoded matrices and exact member exports. Reconstruct the
means from the decimals in `f64`. An independent Rust implementation
rebuilt all six matrices from fitted profiles and performed output-major
forward passes from SafeTensors: **53,988 member predictions**, **17,996
means**, byte-identical CSVs. The collector checks the output of every
worker and binds timings to the worker hashes, ordered model files and
expected reply. The published replay also pins the compressed archive.

**Timing.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, one caller.
The [native worker](native/ensemble_calls.rs) prepares borrowed rows or
dense matrices, makes a first request and verifies one pass. The warm
clock then covers scoring, consuming and dropping results. Repeat
Airfoil 256 times, Abalone 192 and Bank 10, in file order. Count the
actual 51, 5 and 46 rows in final short batches. [Load and first call](../design/ensemble-inputs-startup.md)
are part of wall time. Use the throughput processes for wall and peak,
separate processes for nearest-rank p50, p95 and p99. Keep all readings,
including zero ticks. The first complete run used 1,008 timing processes:
exclude 144 warm-ups, then alternate order for six pairs per clock
and workload. Across both clocks, **36,295,776 requests** covered
**71,409,024 rows**. [Rates and ranges](../design/ensemble-inputs-rates.md).
Subtract within each pair before taking the median and divide by the
previous median for percentages. Apply thresholds to unrounded integer
middle sums.

```sh
cargo xtask ensemble-inputs --archive

# Fresh comparison: keep the earlier binaries in a separate directory.
git worktree add --detach ../inputs-before 27b9be2
cargo build --locked --release --no-default-features --manifest-path ../inputs-before/Cargo.toml \
  --target-dir ../inputs-before/target --example ensemble_calls --example ensemble_alloc
cargo xtask piecewise
cargo xtask ensemble-inputs --piecewise runs/piecewise.EXAMPLE \
  --previous ../inputs-before/target/release/examples
cargo xtask ensemble-inputs --archive runs/ensemble-inputs.EXAMPLE
```

Substitute the printed directories. The measured inference sources
were `27b9be2` → `bdc479e`, with identical workers. The command builds
the current checkout for side two. No test exports or external library
are required. For an application, use the [Bank example](../examples/bank_mean.rs).

## Restaurant features

[Inspect a validation pair](../docs/dining.md#try-a-pair) ·
[Input preparation and fitting](../xtask/src/compare/dining.rs) ·
[Measured record](results/native-dining.json)

```sh
cargo xtask dining --archive
cargo xtask dining
```

**Validation only.** For each of 42, 7 and 123, fit the
[same RankNet recipe](../examples/restaurants/ranking.yaml) with eight
categorical inputs, then add log distance, a cuisine match flag or both.
Keep all comparisons within a diner. Training has 610 rows, 72 diners
and 1,261 unequal-grade pairs. Validation has 238 rows, 28 new diners
and 381 pairs. Five diners gave only zeros; ranking metrics average the
other 23. Count input ties by comparing complete `transform` rows from
the seed-42 models. The preprocessing is independent of the training seed.

| Inputs | Train ties | Validation ties | Mean NDCG@10 ↑ | Mean MRR@10 ↑ | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 369 | 69 | 0.865800 | 0.960145 | 259.42 | 9.88 |
| Distance | 0 | 0 | 0.871263 | 0.971014 | 210.36 | 9.95 |
| Cuisine | 277 | 53 | 0.869609 | 0.939614 | 253.13 | 9.95 |
| Both | 0 | 0 | 0.865724 | 0.968599 | 124.53 | 9.98 |

![Change in NDCG@10 for the three paired seeds. Distance and cuisine each improved only seed 42.](../docs/assets/benchmark-dining-changes.svg)

For a new run, download the pinned [UCI archive](../examples/README.md#rank-restaurants-for-new-diners)
or set `RESTAURANTS_ARCHIVE` to a local copy. The study reads the two
bundled splits and four metadata tables. It verifies the input hashes,
checkpoint progress, best-model evaluation and ordered validation export
in `runs/dining.*/`. The archive includes all scores, epoch-log digests
and content hashes for both artifacts. `--archive` checks the published
digest, recipes and source CSVs without a network request or refit.

15 December 2026 · Apple M5 Pro · macOS 26.4.1 · Rust 1.100.1 · release
CPU, one thread. Arithmetic means of three fresh training processes.
Wall time includes startup and artifact writes; peak RAM is process RSS
at exit. Joining, transforming and scoring afterward are outside both.
Early stopping changes the work per fit. These timings describe the
runs, not a controlled speed comparison.

## Click history

```sh
cargo xtask suffix --archive
cargo xtask suffix
cargo xtask suffix --xgboost /path/to/libxgboost.dylib
```

[Interactive guide](../docs/suffix.md) · [Measurements](results/native-suffix.json) ·
[Ordered prediction evidence](results/suffix.jsonl.gz) · [Lesson 21](../notebooks/suffix.ipynb)

The first command checks the archived run offline. The other two create
fresh `runs/suffix.*/` directories, with an optional **XGBoost 3.4.1**
quality reference. The original run used the native release CLI at
`943729d`, Apple M5 Pro, macOS 26.4.1 and Rust 1.100.1.

### Select the rule on validation

Use one row per visitor. `lag5` through `lag1` are oldest first.
The 172,530 training rows contribute one `next` each at each depth.
Count the 17 labels globally, add one to each and divide by 172,547.
For each matching ending, from shortest to longest, update each probability
to `(count + strength × previous) / (matches + strength)`. Unseen endings
keep the shorter prediction. Never join visitors or count validation rows.

- Compare popularity once, then depths 1–5 with strengths 1, 17, 50,
  100, 200 and 500. Minimize **log loss ↓** on 37,053 validation visitors.
  Ties favor the first setting. Depth 5, strength 100 won (1.122222).
- Train the [network](../examples/msnbc/next.yaml) with seeds 42, 7 and
  123, selecting epochs 16, 16 and 15. Use that same history rule with
  each seed. Try history shares 0, ⅛, ¼, ½, ¾ and 1. Minimize **mean**
  validation log loss, breaking ties toward less history. A quarter won:
  1.093953 versus 1.101170 for the network and 1.094015 for a half.
- Train the [tree worker](native/trees.rs) on the same fitted 103
  channels, labels and seeds as the network. The history rule uses
  only the five event IDs. Trees use `gbtree`, `hist`, `multi:softprob`,
  one CPU thread, learning rate 0.05, up to 2,000 rounds and patience 50.
  All three selected 317 rounds and returned the same probabilities.
  XGBoost had lower loss (1.088527) than the blend. This is a
  **validation comparison**: the workflow never reads `test.csv`.

Use the raw class probabilities, including the tree worker's float32
outputs widened to float64. Log loss is mean `−ln(p[actual])`. Brier ↓
is the mean **sum** of squared errors against the one-hot answer.
Tied ranks favor the lower ID. For top 1 and 3 ↑, count fixes and
losses against the same seed's network. The blend gained 65/37/48
first choices overall but **−75/−46/+4** on switches. Switch Brier
worsened on all three seeds despite lower switch log loss.

### Replay the evidence

Each gzip JSON line has a seed, a network stream and an optional tree
stream. `values` holds distinct 17-element distributions keyed by their
exact bits. Each entry in `rows` is a zero-based index into `values`
in validation CSV order. Expand it before scoring or hashing. Stream
SHA-256 covers all 629,901 little-endian float64 probabilities in row
and then class order. The archive pins the JSON record, which in turn
pins the compressed trace, recipe, CSVs and binaries.

The verifier reconstructs every history table directly from the
training CSV, independently of the packed model. It rebuilds all
31 rules and 18 mixtures, checks every prediction digest and group
metric, and repeats both selection steps. An independent Rust audit
also checked all 27 exported CSVs, their first choices, fitted matrices,
model identities and all three reloaded tree predictions. The history
tables used **705,129 bytes**; the file used **705,937 bytes**.

### Time the validation CSV

One matched release build, seed 42, four CPU threads, batches of 512.
After one excluded process per method, run all six permutations of
network, history and blend, one permutation per round. Check all output
probabilities and winners outside the clock. Prediction includes reading
the CSV and writing predictions. Wall time includes startup, loading
and exit. Peak RAM is whole-process peak RSS at exit (1 MiB = 2²⁰ bytes).
Fit peaks are measured in each worker after saving, before the tree
worker generates reference predictions. Its wall time includes those
predictions. Matrix preparation is separate.

| Method | Median predict ms ↓ | Median wall ms ↓ | Median peak MiB ↓ | Paired predict ms | Paired peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Network | 200.66 | 208.05 | 8.95 | — | — |
| History | 142.94 | 151.81 | 9.78 | −19.55 | +0.84 |
| Blend | 201.90 | 210.37 | 10.84 | +18.35 | +1.95 |

Paired changes are medians of six **within-round** differences from
the network. History was faster in five rounds, the blend in one.
Other work ran on the machine: the network ranged from 132.89 ms in
round one to 291.20 ms in round six. The three methods have different
outputs. Compare [quality and resource costs together](../docs/suffix.md).

## Prediction exports

[First session](results/native-exports.json) · [Repeat](results/native-exports-repeat.json) ·
[Medians](../design/export-costs.md) · [Paired changes](../design/export-pairs.md) ·
[Charts](../docs/suffix.md#export-the-same-predictions)

```sh
cargo xtask exports --archive
cargo xtask exports --previous /path/to/previous/release/tabrivet
```

The first command verifies both records offline against the [click
history](#click-history) study. For a new comparison, build the control
with `cargo build --release --locked --bin tabrivet` at `aec6b57` in
a separate checkout. Pass that executable to the second command from
the new checkout. The supervisor builds the current release, fits the
two models once and exports with each executable. Allow about 560 MB
for 42 CSVs in each `runs/exports.*/` directory.

- **Fixed inputs:** 172,530 training visitors and 37,053 validation
  visitors from MSNBC, 17 classes. Seed 42, suffix depth 5, strength 100,
  history weight 0.25 in the blend. Four prediction threads, batch 512.
- **Protocol:** one warm-up per writer and method, then six rounds
  alternating which writer runs first. Each command starts a fresh
  process. Prediction time includes CSV input, scoring and atomic output
  with sync. Wall time also includes startup, model loading and exit.
  Peak RSS covers the whole process. Exclude both warm-ups from each
  comparison. Take the median of the six within-round differences
  (numeric minus general) separately from each writer’s median.
- **Correctness:** outside the clock, check the header, row count,
  17-way distributions, winning IDs, model identities and whole-file
  SHA-256, including warm-ups. Both local writers must agree byte for
  byte. Published probability hashes must also match the original study;
  a local network refit can round differently on another CPU.

An independent Rust reader checked **84 files**, **3,112,452 winners**
and **52,911,684 probabilities**. The two sessions used the same release
binaries and model content on an Apple M5 Pro. Both show lower paired
prediction times for network and history alone and **higher** times
for the blend. Other workloads were active: even within the first
session the numeric blend ranged from 161.73 to 643.73 ms. Treat these
as whole-file observations, not isolated formatting timings.

## Sparse CPU inputs

[Feature grid and measurements](../docs/sparse-inputs.md) · [Timing records](results/native-sparse-inputs.json) · [Rust worker](../examples/sparse_inputs.rs)

```sh
cargo xtask sparse-inputs --archive
cargo notebooks clicks --output runs/my-clicks
cargo xtask sparse-inputs runs/my-clicks/next/best.safetensors
```

The first command verifies the published archive. The next two reproduce
the fit and time a local comparison. The supervisor builds a native
`--release --no-default-features` worker, records its SHA-256 and checks
that it stays fixed. The archive used the same checkpoint content as
the [original classifier](#next-section-prediction): seed 42, epoch 16,
103 inputs, width 32, one residual block and 17 outputs. The **37,053
validation** visitors stay in CSV order. No training or test rows enter
the timed passes.

For each batch limit (256, 8,192, 37,053), run dense with one thread
and CSR with one and four. Exclude one warm-up per setting. Run the six
permutations of the modes once each: **54 measured processes** plus
nine warm-ups. Each process loads the model, streams the CSV and keeps
one encoded batch. The four-thread variant uses a private Rayon pool
for the network. Encoding and probability decoding stay serial.

- **Encode, predict, embed (ms ↓):** sums of worker clocks over all batches.
  Predict includes decoding; embedding runs the hidden layers again.
  The worker retains both outputs until checks finish for that batch.
- **Input bytes ↓:** maximum logical buffer length across batches.
  Dense stores four bytes per channel. CSR uses eight per nonzero
  plus eight per row offset on the measured 64-bit host.
- **Peak RAM ↓:** whole worker RSS at exit, measured by a fresh
  single-child supervisor on macOS. Raw bytes are in `peak_at_exit_bytes`.
  The supervisor also measures launch through exit as `wall_seconds`.
- **Adjusted wall (ms ↓):** subtract each worker’s `check_seconds`,
  including the dense nonzero scan or CSR traversal, three digests and
  hit counting. CSV reading and its SHA-256 are still included. Compare
  within the same round before taking the median of six differences.
  This estimates the cost without output checks; it is not a second run.

On Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, batch 8,192:

| Mode | Encode ms ↓ | Predict ms ↓ | Embed ms ↓ | Wall ms ↓ | Adjusted ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense · 1 | 5.07 | 15.45 | 9.44 | 44.10 | 35.36 | 10.33 |
| CSR · 1 | 4.26 | 14.08 | 8.00 | 36.86 | 31.60 | 7.24 |
| CSR · 4 | 4.40 | 6.33 | 2.78 | 24.15 | 18.90 | 7.47 |

The supervisor requires every report, including warm-ups, to match
before saving one shared report. We independently parsed the SafeTensors
profile and weights in Rust and reproduced all three SHA-256 digests:
in row order, each `u32` nonzero count followed by ascending `(u32, f32)`
column–value pairs, the 17 `f64` probabilities and the 32 `f32` hidden
values. All fields are little-endian. The ten example rows matched at
all 90 indices and float32 bit patterns. Validation hits were **25,432**
at one and **32,333** at three. The archive check binds the measured
record to the original validation CSV, checkpoint content and both hit
counts. New runs compare their own checkpoint across all settings.

## Reuse the last hidden layer

[Interactive vectors](../docs/embedding-reuse.md) · [Timing records](results/native-embedding-reuse.json) · [First ten visitors](results/embedding-vectors.csv) · [Worker](../examples/sparse_inputs.rs)

```sh
cargo xtask embedding-reuse --archive
cargo notebooks clicks --output runs/my-vectors
cargo xtask embedding-reuse runs/my-vectors/next/best.safetensors
```

The first command verifies the archive. The next two train and measure
locally. This is a **separate measurement session** from [sparse CPU
inputs](#sparse-cpu-inputs). The model content, validation CSV, all
333,477 nonzeros, 629,901 probabilities and 1,185,696 embedding values
match that study by SHA-256. The supervisor requires the same report
from every worker, including the six discarded warm-ups, and saves
one copy with the 36 measured trials.

Both methods encode each batch once and **embed first**. `--pass separate`
then predicts from the same encoded matrix. `--pass reuse` calls
`predict_embeddings` with the unmodified float32 vectors. Both return
and retain the embeddings and all 17 decoded probabilities until the
checks finish. No neighbor search or normalization enters this workload.
Each worker handles 37,053 visitors in four batches of 8,192 plus 4,285.

Run six pairs per configuration, alternating which goes first after
one warm-up per method. Every run uses a fresh release process with
`--no-default-features`. **Both** sums the two calls per worker before
taking the median. **Paired Δ** is the median of the six within-round
changes (reuse − separate); negative means faster. Percentages compare
the unrounded group medians. **Peak** is the median whole-process peak
RSS at exit, with exact bytes per trial in `peak_at_exit_bytes`.

Apple M5 Pro · macOS 26.4.1 · Rust 1.100.1 · separate → reuse:

| Input | Both ms ↓ | Change | Paired Δ ms ↓ | Wall ms ↓ | Peak MiB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense · 1 thread | 24.55 → 15.72 | −35.95% | −8.87 | 44.29 → 35.34 | 10.33 → 10.32 |
| CSR · 1 thread | 21.91 → 14.40 | −34.27% | −7.52 | 36.53 → 28.80 | 8.07 → 8.03 |
| CSR · 4 threads | 8.59 → 6.46 | −24.71% | −2.10 | 23.02 → 20.84 | 8.29 → 8.27 |

An independent Rust check reproduced the model content hash, worker
and input identities, all medians and all 18 paired differences.
The winner was the same in every pair. These numbers apply when the
caller already needs both outputs. For scores alone the direct route
does not need to return the 1 MiB embedding matrix for each full batch.

Separately, an independent Rust output-layer calculation checked the
binary, multiclass, regression, quantile, Poisson and ranking tasks.
Across signed, zero, repeated and reordered vectors, the native one-
and four-thread routes matched 6,253 predictions and 9,381 ordered
class–probability pairs, including 87 occurrences of an exact binary tie.

For the **vector length exercise**, we independently decoded the network
and recomputed the first ten validation embeddings from the CSV. All
320 float32 bit patterns, nearest other visitor IDs, cosines, favorite
classes and probabilities matched the notebook export. Compute lengths
in float64, divide each coordinate by its row length and round the
result to float32 for the unit-length copy. The interactive figure
compares the same neighbor and the same original class in both views.

## Letter neighbors

[Illustrated guide](../docs/letter-neighbors.md) · [Measurements](results/native-letter-neighbors.json) · [Twelve examples](results/letter-examples.csv) · [Rust worker](../examples/letter_neighbors.rs) · [Data and split](../examples/README.md#recognize-a-letter)

```sh
cargo xtask letter-neighbors --archive
cargo xtask letter-neighbors
cargo notebooks similar
```

The first command verifies the pinned archive, recipe, input hashes,
counts and schedules offline. The second builds the release trainer
and an inference-only worker, then writes `runs/letter-neighbors.*/`.
The third runs a single-seed teaching example. Measurements below:
Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, native CPU.

**Quality.** Train the [26-class model](../examples/letters/classifier.yaml)
with seeds 42, 7 and 123, changing only the seed. Keep identical inputs
in the same split. Use the 12,136 training rows as the catalog and
1,891 validation rows for early stopping and queries. Only train and
validation CSVs enter this study. All three content digests match the
corresponding classifiers in the [confidence study](../docs/confidence.md).

| Seed | Epoch | Fit wall s ↓ | Peak MiB ↓ | Input nearest ↑ | Learned nearest ↑ | Network ↑ | Learned only / network only |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 25 | 1.70 | 13.95 | 1,794 | 1,838 | 1,823 | 42 / 27 |
| 7 | 18 | 0.98 | 13.95 | 1,794 | 1,836 | 1,802 | 61 / 27 |
| 123 | 22 | 1.15 | 14.52 | 1,794 | 1,828 | 1,819 | 46 / 37 |

These are correct first choices; higher is better. The last column
counts correct answers missed by the other rule. For precision@k ↑
divide cumulative matching positions by `1,891 × k`. With seed 42,
precision@10 rose from 15,932 to 17,637 matches out of 18,910.
Standardization is fitted once per model on training data and gives
the same input vectors across seeds. The network learns 96 features
from 32 channels. Search by exact cosine without labels, preserving
earlier catalog rows on ties. No tuning on calibration or test data.

**Timing.** Use the first declared seed, 42. Run six fresh quality
checks (two spaces × three seeds) separately from the balanced series.
For each space, exclude one warm-up per method, then measure six rounds:

- Search: 512-row preparation, all six permutations of `single`,
  `batch` and `parallel`. The single-query loop calls `search` on one
  thread. `search_each` uses one or four threads. Each method appends
  all 18,910 pairs to the same kind of preallocated buffer.
- Preparation: fix four-thread search. Alternate which method runs
  first. `full` encodes one complete split at a time. `chunked` bounds
  decoded feature and activation batches to 512 rows. Both read each
  split’s CSV bytes and retain contiguous final matrices.

This gives **60 timed processes plus ten excluded warm-ups**.
Preparation includes single-thread model loading, file reads, parsing,
encoding, matrix and CSV hashing. Index time includes building the pool
when requested. Checking includes rank, tie and duplicate checks, label
counts and hashing. For embeddings it also scores the original vectors
with the network head. Wall time includes process launch and shutdown.
Peak RSS at exit includes the entire worker. The JSON keeps exact bytes
or null when unavailable; all peaks were available here.

| Space | Change | Median paired search ms ↓ | Median paired wall ms ↓ | Median paired peak MiB ↓ |
| --- | --- | ---: | ---: | ---: |
| Inputs | Batch − single | −58.913 | −58.907 | −0.039 |
| Inputs | Parallel − single | −127.304 | −126.612 | +0.203 |
| Learned | Batch − single | −404.518 | −407.816 | 0.000 |
| Learned | Parallel − single | −552.798 | −554.039 | +0.430 |
| Inputs | Chunked − full | +1.154 | +1.068 | −1.422 |
| Learned | Chunked − full | +5.585 | +6.840 | −2.328 |

Subtract **within each round**, then take the median. Negative means
less time or RAM. The [guide](../docs/letter-neighbors.md#time-and-peak-ram)
shows medians of each method instead. Don’t pool the two series just
because one configuration occurs in both.

**Checks.** The supervisor compares every worker report, including
warm-ups, with its seed and space reference before retaining timings.
The archive stores one reference per seed and space. Pair digests
concatenate a zero-based little-endian u64 training ID and a little-endian
f64 cosine for each hit in query then rank order. An independent Rust
decoder reproduced the three model content hashes, float32 matrices,
probabilities, all pair digests and all ten cumulative counts. A
separate audit checked the fit records, worker and trainer binaries,
schedule, stage bounds, peaks, medians and six paired changes per row.
The 240 illustrated hits are the first three validation queries in each
of four nearest-label outcomes at seed 42, intentionally oversampling
errors. The example CSV counts rows and ranks from one and classes from zero.

## Neighbor votes

```sh
cargo xtask neighbor-votes --archive
cargo xtask neighbor-votes
cargo xtask neighbor-votes --xgboost /path/to/libxgboost.dylib
```

[Fixed plan](neighbor-votes.md) · [Measurements](results/native-neighbor-votes.json) ·
[Predictions and ordered matches](results/neighbor-votes.jsonl.gz) ·
[Walkthrough](../docs/digit-votes.md)

The archive command recomputes outcomes without training or loading
XGBoost. The second command runs a new neural comparison, and the third
adds the [official 3.4.1 library](#live-xgboost). Run outputs go to a
fresh `runs/neighbor-votes.*/` folder. The [plan at ee2cbcd](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/ee2cbcd/benchmarks/neighbor-votes.md)
predates scoring the 1,797 test digits. The separate 1,891-letter results
are exploratory validation scores.

**Quality.** The network and trees use the same train-fitted float32
channels (32 for Letters, 128 for Digits) and original class IDs. Only
the training vectors enter the neighbor index. The full rule gives half
the mass to three training labels, one equal vote each. The selective
rule does that only below 95% network confidence. Both rules beat the
network on test log loss ↓ for all three seeds. Mean loss was **0.15505**
for the network, **0.13913** for full voting, **0.15085** for selective
voting and **0.13318** for trees. The tree worker gave the same model
and predictions at all seeds within each task. These rows are repeated
measurements of the same writers.

**Replay.** The compressed JSON lines run in dataset order (Letters,
Digits), then seed (42, 7, 123), then CSV order. Each holds the network
probabilities, three `[zero_based_training_index, cosine]` pairs and the
raw tree probabilities, or `null` without trees. Score probabilities as
returned, without clipping. The largest tree mass error was below
`8.81e-8`. Each ordered digest hashes the predicted class as little-endian
`u64` followed by the class probabilities as little-endian `f64` values,
including tree outputs widened from float32. The archive binds the trace,
input and recipe hashes, model content digests, workers and library.

An independent Rust reconstruction matched the six network probability
streams and the first three hits per row, including cosine bits. All
24 prediction hashes matched. Reloading each of the six tree files
also reproduced its predictions. Lesson 20 uses separate seed-42
validation exports: [network probabilities](results/digit-network.csv)
and [training matches](results/digit-matches.csv). All 7,690 probabilities
and 2,307 matches agreed with the independent calculation.

**Time and RAM.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1. Each timed
[native worker](../examples/neighbor_votes.rs) gets four threads and
512-row batches. Run one excluded warm-up per mode and dataset, then
six balanced rounds: 36 timed processes. Check each output against
its quality run outside the timer. Prediction covers CSV reading,
encoding, any lookup, probability calculation and publishing the output.
Model load and training index construction are separate. Wall time and
exit peak RSS cover the full process. No tree timing enters the neural
prediction comparison. Fit process times include saving models; the
single-thread tree worker also exports predictions, whereas the two-thread
neural trainer writes checkpoints.

| Seed 42 | Full → selective prediction medians ↓ | Median paired change | Faster | Median peak RSS ↓ |
| --- | ---: | ---: | ---: | ---: |
| Digits · test | 27.54 → 14.04 ms | −13.48 ms | 6/6 | 5.19 → 5.19 MiB |
| Letters · validation | 78.34 → 26.37 ms | −49.38 ms | 6/6 | 9.73 → 9.77 MiB |

Paired differences use the two observations in each round before taking
the median. Both modes retain **1,200,222** index bytes on Digits or
**4,769,448** on Letters. For the fastest path and smallest peak, use
the network alone. On Digits that took **12.26 ms** and **3.49 MiB**.

## Compact index

```sh
cargo xtask compact-index --archive
cargo xtask compact-index
```

[Guide and animated example](../docs/compact-index.md) ·
[Raw timings and scores](results/native-compact-index.json) ·
[Network probabilities and both top tens](results/compact-index.jsonl.gz)

The first command checks the archived record and replays the predictions
offline. The second writes new fits, ordered CSVs, search results and
timings under `runs/compact-index.*/`. Both datasets use **validation**
queries here: 1,891 letters against 12,136 training rows and 769 digits
against 3,054. Change only the seed (42, 7, 123) in each classifier
recipe. Stop on validation log loss. All six selected epochs and model
content digests matched the [voting study](#neighbor-votes).

**Search.** Scan all 96-coordinate embeddings in both formats. Float32
uses float64 dots. Int8 rounds `127 × x / max_abs` in float64, halfway
away from zero, for each catalog and query row separately. Sum signed
integer products exactly, and normalize using the lengths of the codes.
Break ties by earlier training row. For classification, average the
network probabilities with the label frequencies of the first three
matches. Use the original float32 vector for the network.

**Replay.** Each gzip JSON line is `[network, [float32_hits, int8_hits]]`.
Order: Letters then Digits, then seed, then CSV row. Hits are pairs of
zero-based training ID and cosine. The replay checks order and uniqueness,
uses original labels to count shared IDs and same-label hits at each
cutoff 1–10, and rebuilds the two probability vectors. Each ordered hit
digest hashes little-endian `u64` ID and `f64` cosine pairs. Predictions
use the [same digest as above](#neighbor-votes). Raw training and
validation CSVs, recipes, model contents, worker binaries and trace
are bound by SHA-256. An independent Rust calculation matched all
**159,600** hits including cosine bits, all **18** prediction streams
and every repetition. Of **7,980** validation decisions, ten had a
different vote distribution. Letters seed 42 lost one correct answer.

**Time and RAM.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1. The
[inference-only worker](../examples/neighbor_votes.rs) uses four threads,
512-row batches and seed 42. Run two separate series: top-ten lookup and
three-vote CSV prediction. Exclude one warm-up per dataset, series and
format; then alternate AB and BA three times each. That gives **48**
timed processes and **8** warm-ups. Check each output after exit.
Search time sums `search_each` calls including the copy to a reusable
batch buffer, excluding query encoding and file writes. Voting measures
model load, labeled index construction and CSV prediction separately.
Wall time and peak RSS include the entire worker.

| Median paired Int8 − Float32 | Search@10 ↓ | Build for votes ↓ | Predict ↓ | Voting wall ↓ | Voting peak ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Letters | −34.20 ms | +0.66 ms | −38.70 ms | −37.54 ms | −4.55 MiB |
| Digits | −3.36 ms | +0.27 ms | −3.13 ms | −2.83 ms | −1.04 MiB |

Take the difference **within each round**, then the median. Search
and prediction were faster with Int8 in every pair. Building the voting
index was slower in four of six Letters pairs and all six Digits pairs.
See the [individual medians](../docs/compact-index.md#is-a-smaller-index-faster).

## Recovering hidden web visits

[Microsoft Web guide](../docs/msweb.md) · [Raw results](results/native-msweb-c91c05c.json) · [Data and split](../examples/README.md#recover-a-hidden-site-area)

Run the validation playbook first. Substitute its printed output folder
for `VALID` below. The playbook expands the compact sets into candidate
tables with the same 31 sampled alternatives per training visitor.

```sh
cargo playbook --only msweb
cargo tabrivet tune VALID/msweb/study.yaml --grid examples/msweb/ablation.yaml --run runs/web-study
```

Four feature sets × three seeds, chosen by mean **validation NDCG@10 ↑**.
The stored loss is `1 − NDCG@10`. A second search reproduced all twelve
validation scores, best epochs and `content_sha256` digests. The eight
inputs won by **0.00060** over behavior alone. We fixed the first seed,
42, for test. The repeated search took 24.88 s and peaked at 10.08 MiB
at exit. Three fresh refits of the selected configuration gave the same
model digest, with median wall time 2.72 s and exit peak 9.52 MiB.

```sh
cargo playbook --only msweb --test
```

Replace `TEST` with the **new** output folder. The two runs had identical
training and validation CSVs. The scoring commands below use the same
checkpoint and all **1,004,991** unseen visitor–area pairs. From the
repository root:

```sh
cargo tabrivet train TEST/msweb/ranking.yaml --run runs/web-fit --quiet
cargo tabrivet inspect runs/web-fit/best.safetensors
cargo tabrivet benchmark runs/web-fit/best.safetensors TEST/msweb/test.csv --batch-size 32 --passes 1
cargo tabrivet rank runs/web-fit/best.safetensors TEST/msweb/test.csv --item area --batch-size 32 --top-k 10 --output runs/web-32.csv
```

For process measurements build `cargo build --locked --release --bin tabrivet`.
Replace `cargo tabrivet` above with `cargo xtask measure target/release/tabrivet`.
This Rust supervisor measures its single child through exit. Use fresh
output names for each fit and ranked CSV.

### Same rows, different batch sizes

Native Rust `c91c05c`, one CPU thread, Apple M5 Pro, macOS 26.4.1,
Rust 1.100.1. Each round ran `benchmark` then `rank` in separate processes
for each size. Six rounds covered all six orders of 1, 32 and 256.
All 18 ranked CSVs matched the playbook byte for byte, including the
34,530 scores. Separate `predict` runs also matched every candidate
score for each batch size.

| Rows/call | p50 ↓ | p95 ↓ | p99 ↓ | Rows/s ↑ | Score wall ↓ | Rank wall ↓ | Rank peak ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.166 µs | 0.167 µs | 0.209 µs | 2,764,972 | 366.38 ms | 397.32 ms | 7.90 MiB |
| 32 | 3.458 µs | 3.708 µs | 4.083 µs | 3,305,110 | 307.08 ms | 361.14 ms | 7.88 MiB |
| 256 | 27.751 µs | 29.271 µs | 33.125 µs | 3,309,185 | 307.03 ms | 358.88 ms | 7.91 MiB |

Medians of six process readings, averaging the middle two. Latencies
time an **encoded batch** including score decoding. Throughput includes
CSV parsing but excludes the first warm-up call. Wall time includes
startup. `benchmark` discards scores; `rank` reads IDs, selects ten and
writes a CSV. Neither includes feature generation. The small wall-time
difference between 32 and 256 rows changed direction in round four.

### Audit the comparison

- `source_sha256` covers all seven compact inputs and recipes. `train`,
  `validation` and `test` contain expanded row counts and digests.
  Independent Rust checks rebuilt all 37,711 visitor sets from the
  source ZIP, counted co-visits by bitset intersection, recomputed all
  **17,433,520** feature values, sorted candidates and checked the 68,510
  exported ID/score pairs across validation and test.
- `methods` compares **returned lists** against every hidden area.
  `ranking.rows` here counts returned items, whereas `ranking.json`
  in the playbook counts every scored candidate. `paired` counts
  `[neither, RankNet only, confidence only, both]` for each cutoff in
  `schema.ks`. `cohorts` splits these counts by 1, 2–3 or 4+ visible
  areas. `examples` covers the first twelve validation visitors.
- `development_comparison` records a separate pre-commit experiment.
  Five alternating pairs compared a buffered loader with the streaming
  CSR builder and fixed-size sample buffer. Full validation-playbook
  median peak RSS **at report time** fell from 13.83 to 11.92 MiB
  (−13.8%). Wall time was nearly flat, 4.130 vs 4.138 s. CSVs,
  reports and model content matched. The record identifies both
  binaries by digest; the buffered prototype is not a released revision.

Run `cargo xtask charts` to verify the source hashes, paired trials,
denominators, exposure, timings, six SVGs and the reference triangle
used by the [interactive explorer](../docs/msweb.md#read-a-co-visit-rule).

## Peer votes

[Walkthrough](../docs/peer-votes.md) · [Raw results](results/native-peer-votes.json) · [Feature grid](../examples/msweb/vote-grid.yaml)

Does a visitor who saw 20 other areas get 20 times the influence of
someone who saw one? `CsrMatrix::peer_votes` gives them equal totals.
Each voter divides one vote among the other areas. A visit to just the
source contributes neither a vote nor a count to the denominator.

Replay the archived counts for both Web splits and the six-round
timings offline. Change `--slots` from 1 to 10 to compare different
cutoffs on the same exported top tens:

```sh
cargo xtask votes --archive --slots 1
```

To train and measure locally:

```sh
cargo playbook --peer-votes
cargo xtask votes VALID
```

Replace `VALID` with the printed `runs/playbook.*/` directory. This
offline run covers validation and the bundled 128-product catalog.
To repeat the complete study, keep `VALID`, replace `TEST` with the new
test folder, and [prepare the larger catalog](#candidate-retrieval) once:

```sh
cargo playbook --peer-votes --test
cargo xtask retail --all-items
cargo xtask votes VALID --test TEST --expanded data/shopping/retail-full
```

The supervisor writes `runs/votes.*/native-peer-votes.json`. The record
includes executable and data digests, all fitted model identities and
individual timings. `cargo xtask charts` checks the archived results
offline and verifies four SVGs, two tables and the paired-rank data.

### Which feature to keep

Use the same expanded CSVs, training alternatives and seeds `[42, 7, 123]`.
The graph uses the reference set alone. The rule sums weights from all
visible areas. The neural input divides that sum by the visible count.
Select by **mean validation NDCG@10 ↑** (`1 − mean_score` in the JSON).

| Inputs | Mean ↑ | Seed 42 ↑ |
| --- | ---: | ---: |
| Original eight | 0.550301 | 0.549135 |
| All nine | 0.565708 | 0.564192 |
| Replace mean confidence with votes | **0.565960** | **0.565757** |
| Separate control: move mean confidence to the last position | 0.550227 | 0.550035 |

The original fits reproduced all three [previous model digests](results/native-msweb-c91c05c.json).
The position control checks whether moving the input to a different
initial weight accounts for the gain. The nine selection fits took
25.92 s and peaked at 10.34 MiB at exit; the three control fits took
7.39 s and 9.77 MiB. These are single process measurements.

Deploy the first declared seed, 42. On **3,453 test visitors**, the
replacement raised NDCG@10 from **0.55750 to 0.57104**. Of 2,737 hits,
110 were new; 38 old hits were lost. `ranks` stores three 11 × 11 tables
per split for 1, 2–3 and 4+ visible areas. Rows index the original
rank, columns the replacement rank; 0 means outside the top ten.
An independent Rust replay matched all 2,179,190 added feature values,
both ranked exports on each split and all 726 paired counts. Removing
the vote column restored the original three expanded CSV hashes.

The validation `shuffles` use the selected network. Over ten paired
draws, shuffling votes lowered NDCG@10 by 0.51866 on average, cosine by
0.10096 and both by 0.55242. [Shuffling](#paired-feature-shuffles)
measures the fitted network’s dependence on the feature. Retraining
with a replacement is the comparison above.

### Limiting peer links

[Interactive walkthrough](../docs/peer-votes.md#how-many-links-do-you-need) ·
[Raw timings and scores](results/native-peer-links.json) ·
[Paired ranks](results/native-peer-links.csv) ·
[Summary](../design/peer-link-times.md)

```sh
cargo xtask peer-links --archive --slots 3
cargo xtask peer-links
cargo run --locked --release --no-default-features --example peer_links -- --neighbors 10
```

The first command replays the archive. `--slots` accepts 1, 3, 5 or
10 and changes the displayed quality metrics. The second runs seven
inference-only configurations. The third tries a single graph. Pass
`--ranks` to include every hidden rank in validation row order.

Build from the 19,522 reference histories only. Keep up to 1, 5, 10,
20, 50, 100 or 293 positive outgoing links per area. Discard the
remaining weight. Sum over visible areas in ID order, exclude those
areas and return up to ten positive scores, smaller IDs first on ties.
Evaluate the rule alone against **all 3,398 validation visitors**.
Each CSV cell gives the hidden rank (0 = missed); each column uses a
different link limit. Compare every column with the last for gains
and losses. The full report matches the original peer-vote validation
rule, including the short list.

An independent dense Rust implementation reproduced **52,845 edges**,
**195,737 suggested IDs and scores**, all **23,786 ranks** and the 28
cutoff reports. Going from all links to ten cut logical CSR storage
from 151,960 to 22,792 bytes. Hits@10 fell by three (29 gained, 32 lost)
but the number of distinct suggestions rose from 128 to 142. Going from
ten links to twenty **lost another three hits**. The two cutoffs answer
different questions: how much to store per source versus how many results
to show after adding scores.

Rust 1.100.1, macOS 26.4.1, Apple M5 Pro, one CPU thread. Exclude one
warm-up per setting. Run 14 rounds in fresh processes, rotating the order
and its reverse so each limit occupies every position twice and follows
every other limit twice within rounds. Every untimed field must match
its warm-up. Search covers retrieval for all visitors. Wall time includes
startup, loading, building, searching, evaluation, both checksums, rank
output and exit. With ten links, wall time fell in **14/14 rounds**,
median paired change **−10.62 ms**. Peak RSS at exit was **6.45 vs
6.44 MiB** for ten versus all links. CSR bytes count only entries and
row offsets.

### Retrieval and exposure

Change only the product graph: shared-buyer cosine → votes. Keep the
purchase-day weights, repeat eligibility, 50 links per item at most
and 50 results per shopper. Average recall and NDCG over **buyers with
validation purchases**. Count exposure across **all** returned lists.

| Products | Buyers / shoppers | Recall@50 ↑ | NDCG@10 ↑ | Distinct products shown at 10 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1,161 / 2,920 | 66.93 → 70.84% | 0.2626 → 0.2742 | 127 → 120 |
| 2,877 | 1,290 / 3,138 | 31.73 → 33.25% | 0.2536 → 0.2342 | 1,742 → 1,060 |

On the larger catalog the pool recovered more purchases, but the top ten lost quality
and breadth. Both cosine controls match the [earlier study](results/native-related.json)
on graph digest, candidate digest and the entire validation report.

### Matched process costs

Native release workers from `8db8893`, Rust 1.100.1, macOS 26.4.1,
one Apple M5 Pro CPU thread. Per workload: exclude one warm-up for
each worker, then alternate AB/BA for six pairs. Every repeated export
or untimed report field must match its warm-up. Wall time includes
startup and exit. Peak RAM is whole-process peak RSS at exit. Read
**baseline → votes**, medians of six, averaging the middle two.

| Workload | Wall ms ↓ | Peak MiB ↓ | Median paired Δ ms | Votes faster |
| --- | ---: | ---: | ---: | ---: |
| Web validation | 372.86 → 383.12 | 7.96 → 7.95 | +9.30 | 2/6 |
| Web test | 375.51 → 382.56 | 7.96 → 7.97 | +7.01 | 2/6 |
| Retail 128 | 15.34 → 15.53 | 7.30 → 7.34 | +0.29 | 2/6 |
| Retail 2,877 | 74.65 → 75.84 | 20.27 → 20.39 | +1.03 | 1/6 |

Web runs `recommend` with batches of 256 on the same prepared CSV for
both models, writing ten rows per visitor. Retail runs `related` including
loading, graph construction, retrieval and evaluation. The change column
uses the six **within-pair** differences. Votes were slower in 17 of
24 pairs. Full playbook times and in-process peaks have a different
scope: 7.97 s / 12.38 MiB for validation including shuffles, 4.58 s /
14.08 MiB for test, each measured once.

## Reusing a product graph

[Walkthrough](../docs/graph-sweep.md) · [Raw trials and outputs](results/native-graph-sweep.json)
· [Quality](../design/graph-scores.md) · [Time and peak RAM](../design/graph-times.md)

```sh
cargo xtask graph-sweep --archive
cargo xtask graph-sweep
cargo xtask retail --all-items
cargo xtask graph-sweep --expanded data/shopping/retail-full
```

The first command checks both archived catalogs offline. The second
measures the bundled 128 products. The last two prepare 2,877 products
and measure both catalogs. For a single run or custom limits see
[the example](../examples/README.md#try-several-link-limits).

- **Inputs:** [Online Retail](../docs/retail.md), descriptions available
  before April 2011. Freeze purchase-day counts through day 242. Score
  distinct purchases on days `[243, 304)` (August–September). Repeat
  purchases are eligible. The two catalogs have different buyers and
  targets: compare methods within each catalog.
- **Methods:** cosine of binary buyer columns with at least one shared
  buyer, or [peer votes](#peer-votes). Rebuild from history at 50, 20,
  10, 5 and 1 outgoing links, or build at 50 and take each smaller
  `top_k` of the previous graph. No rescaling. For each graph multiply
  history by the graph and keep up to 50 positive results per shopper.
  Smaller IDs win ties in both selections.
- **Controls:** every untimed report must equal the first warm-up,
  including SHA-256 of each graph and pool. Hash each row’s length as
  `u32` then its column-ordered `(u32, f32)` pairs, all little-endian.
  A separate Rust implementation checked **513,928 edges** and
  **2,270,969 candidate scores** using independent bounded selection,
  full sorting and row sums. The archive checks all four 50-link
  controls against [the earlier study](results/native-peer-votes.json)
  and the complete set of 20 outputs against the audited report digest.
- **Timing:** [release worker](../examples/graph_sweep.rs) from `3b51315`,
  inference only, one Apple M5 Pro CPU thread, Rust 1.100.1, macOS 26.4.1.
  Per catalog and method, exclude one warm-up per strategy, then alternate
  AB/BA for six pairs. **48 timed processes**, eight warm-ups. Graph
  time sums the five build or trim intervals before taking the median.
  Wall time covers spawn through exit including all five retrievals,
  checksums and JSON. Peak RSS is the process high-water mark at exit.
  Each median averages the middle two observations. Paired Δ uses
  the six differences, reuse minus rebuild.
  The archived worker prepared TF-IDF; the current example uses
  [counts and labels from events](#extract-a-purchase-window).

Reuse reduced median wall time by **8.8–9.8%** on 128 products and
**50.1–53.0%** on 2,877. These are ratios of medians. The smaller
catalog’s peak rose by 0.11–0.16 MiB; the larger catalog’s fell by
0.30–0.45 MiB. These costs describe trying all five limits in one
process, not a request against an already-built graph.

## Repeat purchases and discovery

[Walkthrough](../docs/repeats.md) · [All 38 reports and raw timings](results/native-repeats.json)
· [Scores](../design/repeat-scores.md) · [Buyer changes](../design/repeat-buyers.md)
· [Time and RAM](../design/repeat-times.md)

```sh
cargo xtask repeats --archive
cargo xtask repeats
cargo xtask retail --all-items
cargo xtask repeats --expanded data/shopping/retail-full
```

Read the archived comparison offline, measure the bundled 128 products
or prepare 2,877 products and measure both. [The worker](../examples/repeats.rs)
also accepts a custom grid and slot interval.

- **Windows:** freeze the same catalogs, shopper IDs and binary targets
  as [hybrid retrieval](#hybrid-retrieval). At days 121, 182 and 243,
  build history from distinct earlier purchase days, predict the next
  61 days and count each buyer–item pair once. Exclude buyers without
  history. Exposure covers every history row; rank metrics average only
  over buyers with targets. The graph has up to 20 outgoing peer votes
  per product. This limit was informed by [validation](#reusing-a-product-graph).
- **Choice:** `H × G + w × H` in float32, history term last. Keep up to
  50 positive results, breaking ties by smaller product ID. Choose among
  `0, 0.1, 0.25, 0.5, 1` by mean macro recall@50 across the two early
  windows, smaller weight on ties. History alone is a reference. Both
  catalogs chose 1. August–September remains validation.
- **Discovery:** score hits at their original positions. Count a hit as
  new if the item is absent from that shopper’s history. Compare recall
  within buyers by counting hits@50 against the same targets. Of 828
  large-catalog buyers with at least one new hit under votes, 432 lost
  them all at weight 1. In a separate validation run, prefer the next
  unused unseen item at every third position. This reduced the losses
  to 95, while mean recall fell from 44.18% to 42.39%. Two buyers gained
  a first new hit. This follow-up is exploratory.
- **Controls:** check all six window digests against the hybrid study,
  both August plain-vote results against the graph sweep, and the report
  digest against an independent Rust reconstruction with full sorting.
  It verified **179,445 edges**, **3,853,613 candidate scores** and
  **4,133,150 ordered IDs in 98,482 lists**. Hash each list as its length
  then best-first IDs, all little-endian `u32`, even for empty lists.
  Check column-ordered scores separately. The slot control searched all
  positive candidates. Limiting its unseen source to the combined top 50
  changed the sets for 122 of 2,920 and 1,241 of 3,138 shoppers.
- **Timing:** Rust 1.100.1, macOS 26.4.1, Apple M5 Pro, one CPU thread,
  release without default features. Compare fusing the addition before
  each top-k selection with keeping the full CSR product per window.
  All 18 outcomes must agree exactly per catalog. Exclude one warm-up
  per strategy per catalog, alternate AB/BA for six pairs each: 24 timed
  processes. Run the slot control separately once per catalog. Retrieval
  sums construction of the cache, if used, and all 18 searches. Wall time
  covers process startup through exit. Peak RSS covers the whole process.
  Paired Δ is the median of six cached minus fused wall times.

Caching cut median wall time by **13.5%** and **14.1%** respectively.
It increased peak RAM in **12 of 12 pairs**. On the large catalog, peak
RSS rose from 23.59 to 30.71 MiB. These times cover a weight search,
not serving a single request.

## Purchase-day decay

[Plan](decay-protocol.md) · [Frozen selection and rehearsal](results/native-decay-lock.json)
· [Worker](native/decay.rs) · [Runnable example](../examples/decay.rs)
· [Interactive comparison](../docs/decay.md) · [Raw trials](results/native-decay.json)
· [Paired effects](results/native-decay-effects.json)

```sh
cargo xtask decay --archive
```

This offline replay checks both [128](results/native-decay-128.json.gz)
and [2,877](results/native-decay-2877.json.gz) product traces. To
reproduce the forecasts and time a local machine:

```sh
cargo xtask retail --all-items
cargo xtask decay
```

Use the study directory printed by the second command in place of
`runs/decay.ABC123` below. The directory holds the selection **before**
the later comparison. Use the same executable build for both steps.

```sh
cargo xtask decay --check-lock runs/decay.ABC123
cargo xtask decay --collect runs/decay.ABC123
cargo xtask decay --replay runs/decay.ABC123
```

`--collect` checks the lock, creates the traces once, measures costs
and analyzes them. `--replay` needs only saved results. Neither command
selects weights. Local selection, lists, reports and digests must match
the original experiment; time and RAM vary.

Data: D. Chen, [Online Retail](https://doi.org/10.24432/C5BW33) (2015),
UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [extraction](../examples/README.md#recommend-products-from-earlier-purchases)
keeps 302,614 distinct shopper–product–day events for 4,277 shoppers
in the full catalog and 79,150 for 3,977 in the smaller one. Traces use
local IDs. Each gzip file holds a JSON array in ascending shopper order:
`shopper`, days since last purchase (`gap`), historical product IDs,
future label IDs and the [seven lists](native/decay/design.rs) in method
order. Each [list](native/purchase_trace.rs) stores ordered IDs and
`[NDCG@10, recall@50]` or `null` when there is no later purchase.
Recompute with the [Rust reader](../xtask/src/compare/purchases/trace.rs).

### Choosing a bonus

The earlier [repeat comparison](#repeat-purchases-and-discovery)
selected on recall@50. This study asks which bonus puts purchases
near the top. Choose each weight separately by mean buyer **NDCG@10 ↑**
on the two early windows, using the 2,877-product catalog. For a tie
keep the smaller weight. The same weights apply to the overlapping
128 products. The graph always uses unweighted presence and 20 links.

| Bonus per product | 0 | 0.1 | 0.25 | 0.5 | 1 | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Count distinct purchase days | 0.248832 | 0.352847 | 0.373498 | 0.374947 | 0.374468 | 0.5 |
| Halve each day’s weight every 60 days | 0.248832 | 0.324443 | 0.358651 | 0.370557 | 0.370575 | 1 |
| Scale all counts equally within a shopper | 0.248832 | 0.322244 | 0.356585 | 0.372317 | 0.375656 | 1 |

The [scale control](native/decay/quality.rs) gives each shopper the
same total bonus mass as decay before the chosen multiplier, up to
float32 rounding. It preserves their relative purchase frequencies.
The two largest decay weights were close. Weight 1 won on the unrounded
early mean, so there was no tie to break.

We checked 30 grid points and 14 August–September outcomes against an
independent Rust reconstruction. It rebuilt the graph from purchase
days, scored the full catalog, sorted before truncation and checked
the score and ranked ID digests. Reserved slots have only an ID digest.
The [earlier controls](results/native-repeats.json) also matched.
The lock records the plan, input and executable hashes, the full grid
and the rehearsal before any October–November comparison.

### October–November on the locked choices

The [plan](decay-protocol.md) was committed at `a56dbb1` and the
[selection](results/native-decay-lock.json) at `e7445f8`. These months
were held back for this contrast; earlier experiments have used them.
We tested decay minus tuned count, with the same up-to-50 list lengths
for every shopper on both catalogs. Graph votes, count +1, history
alone and [reserved slots](../docs/repeats.md#reserve-every-third-slot)
are descriptive references. No choice changed after scoring.

| Products | Shoppers / buyers | Distinct labels | NDCG@10 ↑ count → decay | Recall@50 ↑ count → decay | Buyers with first-time hit@10 ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,877 | 3,602 / 1,706 | 47,453 | 0.35468 → 0.34266 | 40.23% → 39.74% | 34 → 71 |
| 128 | 3,351 / 1,521 | 11,327 | 0.44930 → 0.42476 | 77.35% → 76.81% | 178 → 249 |

**Keep decay opt-in.** The primary paired NDCG@10 change was −0.01203
(95% interval −0.01739 to −0.00670), below the required +0.003 with a
positive lower bound. The recall lower bound was −0.00787, below −0.005.
Decay lost 0.00316 NDCG against scale. It passed the discovery criterion:
38 buyers gained a first-time hit@10 and one lost their last. Versus votes
alone, 349 buyers lost every first-time hit@10 and none gained one.

[Scores](../design/decay-scores.md) · [Coverage](../design/decay-exposure.md)
· [Buyer transitions](../design/decay-changes.md) · [Inactivity slices and intervals](../design/decay-pairs.md).
The [paired bootstrap](../xtask/src/compare/resample.rs) draws whole buyers,
10,000 times per comparison from seed 42. Ties are within 10⁻¹².
Intervals condition on one period and graph. Coverage includes every
earlier shopper; ranking uses all labels for buyers only. The independent
Rust reconstruction agreed on 6,953 shopper histories, gaps and label
sets, 2,066,593 ranked IDs, 45,178 shopper scores, 672 report fields and
400 paired fields including intervals. Counts and hashes matched exactly;
absolute tolerance for quality metrics was 10⁻¹².

### Cost of the bonus

Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, `--release --no-default-features`,
one CPU caller. Each method ran first in six of 12 pairs per catalog and
workload. One extra warm-up pair per schedule was excluded. All 104
fresh processes returned matching **within-method** history, graph and
candidate score hashes. [All stage medians and ranges](../design/decay-times.md).

| Products | Wall ms ↓ | Batch peak MiB ↓ | Warm p95 µs ↓ | Extra logical CSR bytes |
| ---: | ---: | ---: | ---: | ---: |
| 2,877 | 74.016 → 74.788 | 19.062 → 22.594 | 8.562 → 9.000 | 1,332,488 |
| 128 | 11.702 → 12.022 | 7.609 → 7.992 | 1.834 → 1.854 | 323,296 |

Wall includes launch, parsing, catalog preparation, prefix, graph,
batch retrieval, checksums and exit. RAM is peak process RSS through exit.
The median paired increase of **3.539 MiB** on 2,877 products exceeded
the 3 MiB limit. Wall (+0.70%) and warm p95 (+5.90%) stayed within 10%.
The [request study](native/decay/timing.rs) uses separate processes,
prebuilt one-row inputs, one warm pass and ten timed passes. Verify every
row’s IDs and scores against the batch outside the call timer. The
1,668,720 calls in measured processes include top-50 output creation.
Take nearest-rank p50/p95/p99 per process, then medians across processes.
Paired differences and percentages are medians of within-round changes.

## Share scores across pools

[Guide](../docs/candidates.md#rerank-several-pools-together) · [Raw timings](results/native-pool-reuse.json)
· [Medians](../design/pool-times.md) · [Shelf quality](results/notebook-repeats.csv)

```sh
cargo xtask pool-reuse --archive
cargo notebooks repeats --output runs/my-shelves
cargo xtask pool-reuse runs/my-shelves/ranker/best.safetensors
```

The first command reads the archive offline. For a new measurement,
use a fresh notebook directory. Fit one six-input, seed-42 RankNet on
April–July. Use the best validation epoch from the 128-product catalog.
The [worker](../examples/pool_reuse.rs) uses native CPU inference with
batch size 128 and sparse TF-IDF product descriptions.

- **Retail:** freeze the same 2,920 histories as the repeat study. Retrieve
  up to 50 positive results each from 20-link votes, votes plus a bonus of
  1 per purchase day, and votes excluding past purchases. Pool sizes total
  126,080, 126,862 and 121,945. They share 96,350 shopper–product pairs
  across all three. The union has 152,530 pairs.
- **Overlap controls:** repeat the votes matrix three times. Separately,
  make the retail pools disjoint: give each product to the earliest pool
  containing it, in the order above, without refilling. This preserves the
  union but leaves 1,996 lists empty. Compare strategies within each case.
- **Separate vs shared:** rank each pool independently, or compute each
  shopper–product score once and send it to every eligible top-ten heap.
  A full-catalog CLI prediction supplied 373,760 independent scores.
  A separate Rust reconstruction checked all nine CSR inputs and **224,474
  returned ID/score pairs**. Each output hash covers pools in order, then
  shoppers in ascending ID order. Hash each list’s `u32` length, including
  zero, then best-first `u32` IDs and `f32` scores, all little-endian.
- **Timing:** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, release without
  default features. One excluded warm-up per strategy and scenario,
  six AB/BA pairs each, 36 timed processes. The rank clock starts with
  prepared pools and the shared co-purchase table ready. It covers
  building the per-shopper union where used, feature generation, scoring,
  heap selection and collecting scored lists. Process wall time includes
  startup, loading, retrieval, verification and exit. Peak RSS covers the
  process. Report medians and separately the median paired wall change.

On the actual pools, network rows ↓ fell **59.3%**, ranking time ↓
**53.8%** and wall time ↓ **40.8%**. Peak RAM was nearly level at
10.79 → 10.77 MiB. Without overlap, median wall time was 42.00 → 42.01 ms;
the median paired change was −0.09 ms. Neither strategy consistently won.

## Variety within a list

[Interactive shelf](../docs/diversity.md) · [Raw timings and ranking digests](results/native-diversity.json)
· [Both overlap measures](results/notebook-diversity.csv) · [Medians](../design/diversity-times.md)

```sh
cargo xtask diversity --archive
cargo notebooks diversity --output runs/my-variety
cargo xtask diversity runs/my-variety/ranker/best.safetensors
```

The [worker](../examples/diversity.rs) uses one fixed RankNet and the
same 128 products, model content and validation window as [pool reuse](results/native-pool-reuse.json).
This compares display rules after scoring. August–September selected the
epoch. No October–November labels enter the study.

- **Inputs.** Score all 373,760 shopper–item rows in batches of 128.
  Save the best 41 IDs per shopper. For ten slots, penalize overlap by
  up to 0, 2, 4, 8, 16 or 32 rank positions. Text uses normalized
  pre-April TF-IDF. Buyers uses the transposed shopper × item counts
  of distinct purchase days through July. Negative cosines count as
  zero. No pair contained a zero vector.
- **Measures.** NDCG@10 ↑ and recall@10 ↑ average over 1,161 buyers
  with purchases. Retain all positives. Split the hits by prior purchase
  history. Exposure counts all 2,920 shoppers. Overlap ↓ averages
  `max(0, cosine)` over 131,400 within-list pairs. The notebook compares
  both kinds of overlap on every list. Each timed process needs only
  the index for its own signal.
- **Independent check.** Rebuilt the training and validation tables
  and matched their recorded digests. A separate Rust search used all
  128 candidates at every step. The 12 reports matched its recomputed
  metrics and all **350,400 displayed IDs**. Each ranking SHA-256 covers
  ten little-endian `u32` IDs per shopper in display order, shoppers in
  ascending ID order, without lengths. The first shelf and both kinds
  of overlap in the notebook matched this reference too.
- **Timing.** Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, release with
  `--no-default-features`. Run text, then buyers. Per signal, exclude
  one warm-up per mode and run all six orders of three modes, for **36
  timed processes**. Check identical rankings and metrics in every
  process. Setup includes the buyers transpose, norms, optional pair
  cache and optional thread pool. The rerank clock covers all six passes
  and their returned lists. Wall time also includes loading, RankNet,
  all metrics, hashing and exit. Peak RSS covers that entire process.

Direct uses 1,024 bytes of lengths. The cached index uses 66,048 bytes
including lengths, excluding borrowed features and workers. With four
threads and the cache, median time ↓ for six reranks fell from **46.91
to 4.78 ms** for text and **1,471.12 to 2.93 ms** for buyers compared
with direct. Median peak RAM rose **8.30 → 8.78 MiB** and **8.33 → 8.76
MiB** respectively. Caching helps both reranking and the separately timed
process’s overlap calculation.

| Change | Text paired wall Δ ms ↓ | Faster | Buyers paired wall Δ ms ↓ | Faster |
| --- | ---: | ---: | ---: | ---: |
| Direct → cached | −65.17 | 6/6 | −2,671.37 | 6/6 |
| Cached → four threads | −11.17 | 5/6 | −13.65 | 6/6 |
| Direct → four threads | −73.63 | 6/6 | −2,697.87 | 6/6 |

These are medians of six within-round differences. Compare modes within
a signal. The two signals ran at different times.

## Classifier confidence

[Interactive lesson](../docs/confidence.md) · [Session 1](results/native-confidence.json)
· [Independent refit and timing repeat](results/native-confidence-repeat.json)

```sh
cargo xtask confidence --archive
cargo xtask confidence
cargo xtask confidence --from-run runs/confidence.EXAMPLE
cargo xtask confidence --previous path/to/older/tabrivet
```

The first command checks both records and the [diagram timings](#reliability-diagrams)
offline. The second trains six
classifiers and prints a new directory; use that path in the third.
The last adds a compatible earlier release CLI as an unscaled control.
The comparison changes **one probability transform on a frozen network**.
For a comparison between model families, see [TabRivet vs XGBoost](#live-xgboost).

### What was held fixed?

| Recipe | Train | Validation | Calibration | Test | Best epoch · seeds 42 / 7 / 123 |
| --- | ---: | ---: | ---: | ---: | --- |
| [Banknote](../examples/banknote/classifier.yaml) | 829 | 151 | 189 | 203 | 35 / 35 / 35 |
| [Letters](../examples/letters/classifier.yaml) | 12,136 | 1,891 | 2,963 | 3,010 | 25 / 18 / 22 |

Use the declared seed order, one training thread for Banknote and two for
Letters. Validation log loss selects each epoch. Fit one temperature in
[0.25, 4] by minimizing unweighted log loss on the calibration split alone.
Compare with T = 1 on the same test rows. The records give SHA-256 digests
for the YAML and the four CSVs in table order. An independent Rust check
found 1,348 distinct Banknote and 18,668 distinct Letters input vectors
after float32 conversion, with none shared across splits within a dataset.

- **Letters:** test log loss ↓ fell from 0.142863 to 0.139567 on average
  (−2.31%); ten-band expected calibration error ↓ fell from 0.011225 to
  0.008349 (−25.62%). Both fell for each seed. Brier score ↓ rose for
  seeds 7 and 123. The three seeds reuse the same test examples.
- **Banknote:** every seed chose the lower bound. All 203 notes were
  already correct. With seed 42, log loss fell from 0.000720 to
  2.96 × 10⁻⁸. There are no test mistakes here to measure the cost of
  sharpening a wrong answer.
- **Reproduction:** both sessions matched on all six model content
  hashes, temperatures, metrics and ranked CSV hashes. A local check
  also compares the recipe, resolved config, checkpoints, training log,
  temperature files, replay inputs and detailed test reports. It checks
  all **235,998** ranked ID/probability pairs per method against the
  original IDs and `normalize(p^(1/T))` (absolute tolerance 10⁻¹²). The
  old CLI matched the unscaled results. Accuracy, confusion matrices,
  top-k hits, binary ROC AUC and average precision were unchanged.

### Time and memory protocol

Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, native CPU release build
`626c378`, **one scoring thread**. Seed 42 was fixed before timing.
Report the median per metric over six fresh processes for each real
calibration fit and inference setting. The other seeds have one fit each.
`peak_at_exit_bytes` is the operating system’s process-wide high-water
mark at exit, including model loading. `peak_rss_bytes` is the worker’s
earlier reading. Use the exit counter when available for all trials,
otherwise use worker readings or report unavailable. 1 MiB = 1,048,576 bytes.

1. **Fit.** Time one CSV scan and all optimizer passes over the score
   cache. Session 1: 0.111 ms and 7.81 MiB for Banknote; 7.919 ms and
   8.50 MiB for Letters. Run three more fits each on 32× and 128× copies
   of the Letters calibration rows to exercise the 8 MiB spill threshold.
   These synthetic inputs contain no new examples. At 105 bytes per row
   the files held 9,955,680 and 39,822,720 bytes. Median peak RAM was
   18.30 and 18.31 MiB, respectively (repeat: 18.41 and 18.42 MiB).
2. **Inference.** Each process makes 512 complete passes over Banknote
   test or 32 over Letters test. Alternate which batch size runs first
   (1 or 32), keeping the methods together within each size. Session 1
   uses every ordering of unscaled, scaled and `8e50259` once. Session 2
   alternates unscaled/adjusted and adjusted/unscaled three times.
   A short final batch counts as one call. Percentiles measure warm
   scoring and decoding per batch. Rows/s include CSV reading, encoding
   and timing bookkeeping, excluding the warm-up. Wall seconds cover
   the full process. The records retain slow runs.
3. **Variation.** For one letter, the median paired p99 change from the
   earlier build to the current unscaled build was **+8.46%**. Comparing
   scaling on and off in the current build, batch-32 p99 medians were
   75.312 → 73.895 µs in [session 1](../design/confidence-times.md) and
   85.604 → 103.520 µs in [session 2](../design/confidence-repeat.md).
   The second session had five slower scaled rounds out of six (median
   within-round increase **18.99%**). Keep sessions separate: the median
   of paired percentage changes differs from a change in group medians.

### Reliability diagrams

[Full tables](../design/reliability-times.md) · [With control](results/native-reliability.json)
· [Independent repeat](results/native-reliability-repeat.json)

```sh
cargo xtask confidence --diagrams runs/confidence.EXAMPLE
cargo xtask confidence --diagrams runs/confidence.EXAMPLE --previous path/to/older/tabrivet
```

Use a completed `cargo xtask confidence` directory. The optional CLI must
already support `--temperature`. The supervisor verifies the saved study,
then uses its seed-42 classifiers, fitted temperatures and test CSVs.
Each run creates a new `runs/reliability.*/` directory.

- **Compare one change.** Each process evaluates a whole CSV, on one CPU
  thread with batches of 512. `--detailed` returns JSON; `--reliability`
  adds a new SVG. Check every detailed report against the saved JSON and
  every diagram against the first diagram for those inputs. Do the same
  on scaled probabilities. No fitting is timed.
- **Balance the order.** Exclude one warm-up per case and mode. Session 1
  used all six permutations of JSON, JSON + SVG and the previous build’s
  JSON (`626c378`). Session 2 used three AB/BA cycles on the independent
  refit. Across both sessions the 120 measured runs and 20 warm-ups
  matched their reference reports. All 56 SVGs matched within each case.
- **Measure the entire process.** Wall time includes launch, model loading,
  the CSV pass, stdout, file synchronization and exit. Peak RSS is the OS
  high-water mark at exit, in bytes or `null` when unavailable. The
  [tables](../design/reliability-times.md) show medians of six per mode.
  Both used the `fad6bec` release CLI on the same machine and toolchain
  as the temperature study.
- **Check paired changes.** For original Letters, saving the plot was
  slower in five of six rounds in each session. Median within-round
  changes were **+8.01 ms** and **+4.64 ms**, both **+0.078 MiB**.
  Even without a chart, the new JSON mode was slower than the historical
  build in four of six original Letters pairs (median **+2.98 ms**).
  Scaled Banknote illustrates why the difference of medians can mislead:
  in session 1 the chart median was **1.99 ms lower**, yet five of six
  paired writes took longer (median paired change **+12.79 ms**).

`cargo xtask confidence --archive` checks the schedules, model and split
identities, band counts, calibration errors, repeat hashes and both
published Letters diagrams. `cargo xtask charts` also verifies the table.

## Paired feature shuffles

[Explore ten shuffles](../docs/embeddings.md#try-a-different-shuffle) ·
[With previous CLI](results/native-shuffles.json) ·
[Repeat](results/native-shuffles-repeat.json) · [All medians](../design/shuffle-times.md)

```sh
cargo xtask shuffles --archive
cargo playbook
cargo xtask shuffles runs/playbook.EXAMPLE
```

Replace `EXAMPLE` with the printed suffix. Use the validation playbook.
The worker checks the model, seed, split digest, saved scores and Rust
`shuffles.json` reports. Add `--previous PATH` to include an older
release CLI that understands `importance --permutations`. Both CLIs
read the **same fitted weights and rows**. The historical worker here
was `e762413`; the grouped implementation was `f835a58`.

| Validation set | Rows | All individual inputs | Focused groups |
| --- | ---: | ---: | --- |
| Auto MPG | 58 | 7 | Weight, horsepower, both |
| Car Evaluation | 288 | 6 | Seats, safety, both, query fields together |
| Online Retail | 373,760 | 6 | Text, co-purchase, both |

For each dataset and method, run one warm-up and six timed **fresh
processes**. Session 1 ran all six orders of previous, current and
focused. Session 2 alternated current and focused, reversing the order
each round. The 90 recorded trials exclude 15 warm-ups. Apple M5 Pro,
macOS 26.4.1, Rust 1.100.1, release, one scoring thread, batches of 128,
seed 42, ten draws. Wall time includes startup through JSON output and
exit. Peak RAM is the worker’s resident high-water mark at exit, stored
in bytes and displayed in MiB. Missing counters stay null.

- Both CLIs returned identical individual-input reports. Each focused
  singleton matched its individual mean and population standard deviation.
  Both sessions matched on all 100 recorded loss changes. A separate Rust
  check moved **raw CSV fields** and ran `evaluate` for every draw. RMSE
  changes agreed within 0.000001 mpg, NDCG@10 within 10⁻¹². All ten
  permutations of the three query fields gave exactly zero change.
- Ranking draws reuse one donor order per eligible query for every
  requested group. All eight car searches count. Of the 2,920 retail
  shoppers, 1,759 with no relevant product contribute neither to the
  score nor to the random stream. See the [fixed ranker vs refitting](../docs/retail.md#what-does-the-fitted-ranker-use).
- On Retail, asking for three groups instead of six individual effects
  took less time in **12/12** pairs. The medians were **1.375 vs 2.684 s**
  and **1.450 vs 2.257 s**. Peak RAM was slightly higher: **8.05 vs
  8.03 MiB** and **8.06 vs 7.97 MiB**. These requests do different
  amounts of work. On Cars, the first session’s focused median was
  **17.831 ms**, slightly slower than **17.599 ms** for all inputs.

### Reusing ranking scores

[Session 1](results/native-shuffles-rank.json) ·
[Session 2](results/native-shuffles-rank-repeat.json) ·
[Medians and paired changes](../design/shuffle-rank-times.md) ·
[Charts](../docs/embeddings.md#reusing-unchanged-scores)

```sh
cargo xtask shuffles runs/playbook.EXAMPLE --rank-control PATH
```

Use a saved release CLI from `f835a58` for `PATH`. It understands the
same grouped requests and rescores every row. We compared it with
`e472d8d`, which reuses a native score when **all** selected channels
match the donor, including missing flags and one-hot levels. The
compacted scores go back in CSV order before ranking. LibTorch retains
full batches because a different matrix shape can affect rounding.

Each session used the machine and settings above. For each dataset,
compare both binaries on all singleton inputs, then on the same focused
groups. Each comparison starts with one excluded warm-up per binary,
followed by six fresh-process pairs in alternating AB/BA order. This
gives **144 timed processes and 24 warm-ups** over both sessions.
The previous section’s different workloads and timings are separate.

| Validation · ten draws | Unchanged / all singleton rows | Unchanged / focused rows |
| --- | ---: | ---: |
| Car Evaluation | 11,276 / 17,280 | 5,174 / 11,520 |
| Online Retail | 3,137,278 / 8,916,480 | 421,260 / 4,458,240 |
| Microsoft Web | 22,834,844 / 79,141,680 | 9,695,106 / 29,678,130 |

A separate Rust replay compared each encoded row with its donor for
every tested group on eligible queries. Counts exclude the baseline.
Microsoft Web uses eight single inputs or three groups: text, co-visit
cosine and both together. Text alone accounted for 8,159,747 unchanged
rows. Comparing CSV strings would miss some matches after normalization.

- Every report matched across builds. The archive check also compares
  models, validation hashes, all group draws and both earlier ranking
  reports. Microsoft Web’s 989,271 rows and baseline match the
  [seed-42 refit](results/native-msweb-c91c05c.json). An independent
  raw-feature replay rescored 30,667,401 rows including the baseline
  and reproduced all 30 draws, means and population deviations.
- **71/72** pairs ran faster with reuse. On the three Web groups, the
  median wall time fell by **26.67%** and **26.00%**. Median
  paired changes were **−1,021.5 ms** and **−975.5 ms**. Peak process
  RSS rose from **8.21 to 8.27 MiB** and **8.21 to 8.30 MiB**.
- Retail’s focused request saved only **4.33%** and **2.06%** and was
  slower once. Median peak RSS rose from **8.05 to 8.16 MiB** and
  **8.03 to 8.18 MiB**. Larger batches, more threads or fewer equal
  values can change the balance. The charts use separate full-scoring
  medians for each request in each session.

### Reusing whole queries

[First 288 timed processes](results/native-shuffles-queries.json) ·
[Web repeat · 72 processes](results/native-shuffles-web-repeat.json) ·
[Medians and paired changes](../design/shuffle-queries.md) ·
[Explore time and RAM](../docs/embeddings.md#when-a-whole-query-can-be-reused)

```sh
cargo playbook
cargo xtask shuffles RUN --query-control PATH
cargo xtask shuffles RUN --query-control PATH --web-repeat
cargo xtask shuffles --archive
```

Replace `RUN` with the validation playbook folder. For `PATH`, build
`cargo build --locked --release --bin tabrivet` in a separate checkout
of `4b022b1`. That control already reuses unchanged rows. `f9408cf`
also reuses the original NDCG@10 for any group whose encoded inputs
are constant across the query. It consumes the usual donor draws even
when every requested group is constant. Zero-gain queries count toward
the baseline but consume no draws. Each contribution enters the sum in
CSV order. The original NDCG@10 comes directly from the ranking metric,
avoiding subtraction of rounded totals.

Use the Apple M5 Pro protocol above with **1 and 4 scoring threads**.
Each process receives the same model, validation CSV, batches of 128,
seed 42 and ten draws. For each dataset and thread count measure:

1. **Singles:** every feature, one at a time.
2. **Groups:** the earlier focused requests. The synthetic example uses
   four single inputs and the `mixed,candidate` pair.
3. **Context only:** move the shared fields together, one group per dataset.

Each request uses two excluded warm-ups then six alternating AB/BA
pairs, both versions in fresh processes: 48 warm-ups and **144 pairs**
in the first session. Repeat Web separately: four threads before one,
context before groups before singles, new worker first in odd rounds.
That adds 12 excluded warm-ups and **36 pairs**.
Wall time includes process startup, loading, scoring and JSON output.
Peak RAM is the process high-water mark read at exit, in MiB.
The supervisor checks every report, including warm-ups, for exact
equality and compares both thread counts. The native scorer uses Rayon
at 64 or more rows in a scoring batch. The ten-row synthetic queries
and 36-row car searches never cross that threshold.

| Data | Eligible queries | Context fields | Other constant inputs |
| --- | ---: | --- | --- |
| Cars | 8 | `price,doors,boot` | None |
| Retail | 1,161 | `distinct_items` | None |
| Microsoft Web | 3,398 | `seen_count` | `text` in 188 queries (55,069 rows) |
| Synthetic · wide | 2,727 | `context_num,context_cat` | `mixed` in 909 queries (9,090 rows) |

An independent Rust scan of the raw and encoded validation rows found
the same constant sets in every query. The generated [wide recipe](native/query.yaml)
fits once outside the timing loop. Its training and validation sets have
1,000 and 3,000 disjoint queries of ten candidates each, sharing 1,000
categories. Every eleventh validation query has zero gain (273 in total).
Even though `mixed` varies in two thirds of eligible queries, its measured
effect was zero for this model. Constancy guarantees a zero effect, but
the reverse does not follow.

All **180 pairs** returned identical reports. Query reuse was faster
in **51/60 context-only pairs**, including all twelve on Retail and all
twelve on the wide fixture. On the fixture, median wall time fell by
72.1% with one thread and 68.5% with four configured. The other requests
were mixed: **39/60** faster for singles and **36/60** for groups.

For Web, compare runs **within** each session. Context-only time fell
by 12.7% and 14.2% with one and four threads, then by 11.2% and 14.3%
in reverse order. The corresponding peak RAM savings were 0.09, 0.11,
0.11 and 0.13 MiB. Web singles and groups used slightly more peak RAM
with query reuse in all four comparisons. With one thread the groups
took 30.6% longer, then just 0.4% longer. With four they took 37.1% less
time, then 2.7% less. These timings vary too much to count on a speedup
for the three groups.

Percent changes compare **medians**. Paired Δ measures the **median
difference** between workers within rounds. They can disagree: on Web
singles with four threads in the repeat, the ratio of medians rose by
3.6%, yet the paired difference was −77 ms and each worker won three rounds.

## Exact CSV latency percentiles

The [91 timing trials](results/native-timing-ram.csv) measure the cost of
recording response times for **one model** across three CLI builds. We
reused the 21,852-byte seed-42 model and 37,276-row MSNBC test CSV above.
The separate XGBoost study uses in-memory requests.

| Revision | Timing storage |
| --- | --- |
| `cb8c851` | One integer per call. Refused more than one million calls. |
| `a34ef40` | Count exact durations below 8,192 ns. Keep longer calls individually. |
| `e46329b` | After 2,048 calls, position the counters around their median. Keep outlying durations individually. |

Train once with `examples/msnbc/next.yaml` as above. Reuse the file
across checkouts. For example:

```sh
cargo tabrivet benchmark runs/click-fit/best.safetensors examples/msnbc/test.csv --threads 1 --batch-size 1 --passes 26
cargo tabrivet benchmark runs/click-fit/best.safetensors examples/msnbc/test.csv --threads 1 --batch-size 32 --passes 1000
```

We used Apple M5 Pro, macOS 26.4.1 and Rust 1.100.1. Each CSV row is a
fresh release process. `seconds` covers reading, encoding, scoring,
decoding and recording durations, excluding the extra warm-up.
`wall_seconds` covers the compiled CLI from launch through exit and
parsing its JSON, including model loading and percentile selection.
The CLI reads its process peak after selecting percentiles, before
writing JSON. `timing_spill_bytes` is temporary file size, blank for
the original build.

Each session compared batches of 1 (1, 10 and 26 passes) and 256
(10 passes). We alternated which build ran first and reversed the order
of workloads on even rounds. Session 1 paired the original and fixed
versions. Session 2 paired the original and adaptive versions. The
[charts](../docs/latency.md#timing-millions-of-calls) use only session 2,
five paired rounds, with a separate median per metric. Trial 0 records a
single larger run outside these pairs.

At 969,176 calls, median peak RAM fell from **17.42 to 7.86 MiB** in
session 1 and **17.61 to 8.11 MiB** in session 2. In session 2 the
throughput ranges were wide: **0.56–1.51** vs **0.72–1.46** million
rows/s. All rounds, including the slow second round, count.

For the 32-row workload, session 1 uncovered a 9,320,000-byte temporary
file. Session 2 paired the fixed and adaptive versions over three more
alternating rounds (1,165,000 calls each). The adaptive version avoided
the file in all three rounds. Its peak ranged from 8.58 to 14.84 MiB vs
18.89 to 19.09 MiB. Its throughput was lower in all three pairs.

Across all three builds at batch sizes 1, 32 and 256, all test
classification reports matched. The exported predictions and shortlists
matched the playbook output byte for byte. The shared order-statistic
code also reproduced both Abalone calibration files byte for byte.

| Identity | SHA-256 |
| --- | --- |
| Model `content_sha256` | `712379f39999b588a5dbb69e4a7f712e3dc38be6530b9dcd2f9f18e0827b9081` |
| Test CSV | `8d842d4085dfd0631a52ea91242d4122dd3cc889eb19488d15ee79ca971ef75c` |
| Predictions | `d66174611450495314169fc1c480e84e4b44d6daa318dee2b3e181e6bb14dcc4` |
| Top three | `843891a0c477e6de514542448b777fed79a4800c8abc7a473d1fd1910a6c6253` |

## Notebook runtimes

```sh
cargo notebooks --check --output runs/lesson-study
```

[Time and RAM charts](../docs/notebooks.md#time-and-memory) · [Exact CSV](results/notebooks-prism.csv)

The 43 lessons run sequentially in fresh processes. Training uses each
recipe’s thread count. Choose a new directory. `lessons.csv`
collects each child’s `lesson.json` into one table. The child measures
lesson execution through the final output write, excluding compilation,
startup, counting the artifacts, exporting editor states and writing the timing report. Peak RAM
is process RSS at that point, in bytes and MiB. Unknown peaks stay blank.

On the Apple M5 Pro we counted **116 fits** (113 best neural models and
three logistic classifiers) and **121 lesson SVGs**.
The history table in lesson 21, two search indexes in lesson 37,
two product graphs in lesson 42 and temperature in lesson 43 are
separate from the model count.
The two additional plots in the parent directory, `time.svg` and `ram.svg`,
matched the child reports. `cargo xtask charts` checks the archived
counts and memory units. The [same renderer](../xtask/src/compare/charts/lessons.rs)
verifies the table, figures and time and RAM values quoted in the chapters.
Other work ran on the machine during this session. Use these times as
a guide for a single run, not a speed comparison against earlier suites.

- The 43 lessons took **107.790 s**. [Prism](../notebooks/prism.ipynb)
  took **1.046 s** with **14,499,840 bytes (13.83 MiB)** peak RSS.
  It reproduces the [Digits seed 42 recipe](#calibrate-the-shared-mean)
  on the same 3,054 training, 364 selection, 405 calibration and 1,797
  test rows. All 17,970 test ranks matched the hosted fit before and
  after scaling. The largest absolute probability differences were
  **1.865 × 10⁻⁶** and **1.953 × 10⁻⁶** or less, respectively. The
  local T was 0.96022078, versus 0.96022106 on Ubuntu. Test log loss ↓
  rose from 0.135040 to 0.138132. Independent checks reproduced each
  row’s penalty and both contributions to mean loss. The five CSVs,
  temperature JSON and three SVGs matched the standalone and Evcxr
  0.23.0 runs byte for byte. Seven edits to `example` gave ten charts
  including the originals. All 168 bar values and 512 ink counts
  matched their text alternatives. The first complete suite retained
  all 101 previous CSVs and 340 decoded tensor files. Of the 118
  earlier charts only `candidates/elapsed.svg` and `hybrid/reuse.svg`
  changed, both timing plots.
- The [42 lessons through Snap](results/notebooks-snap.csv) took **108.187 s**. [Snap](../notebooks/snap.ipynb)
  took **17.933 ms** with **8,126,464 bytes (7.75 MiB)** peak RSS.
  It built the 128-product October **All** case of the [buyer study](#weight-shared-buyers-with-bm25)
  directly from 79,150 purchase records. Both graphs used **11,272 bytes**.
  Cosine and BM25 returned 118,626 and 116,960 suggestions across 3,351
  shoppers. An independent calculation from the CSV and [archived lists](results/native-buyer-bm25-128-all.json.gz)
  matched all 100 rows of `depths.csv` (maximum score difference
  `1.12e-16` or less), all 30 positions for shopper 2738 and both kinds of
  hits for all 1,521 returning buyers at ten. BM25 found two fewer
  first-time purchases but reached twelve more buyers. The three CSVs
  and three SVGs matched the standalone Cargo run byte for byte.
  Across the previous 41 lessons, all 98 CSVs and 340 decoded tensor
  files matched. Only `candidates/elapsed.svg` and `hybrid/reuse.svg`
  changed among the previous 115 charts. We used the first complete run.
  In Evcxr 0.23.0, changing `slots` from 10 to 1, 4, 5, 20, 50 and
  back to 10 reproduced the per-buyer counts at each cutoff. All 21
  charts matched their text alternatives. The six final files again
  matched Cargo byte for byte.
- The [41 lessons through Kettle](results/notebooks-kettle.csv) took **130.794 s**. [Kettle](../notebooks/kettle.ipynb)
  took **881.108 ms** with **9,666,560 bytes (9.22 MiB)** peak RSS.
  It fits the two native histories for fold 0, seed 42. The selected
  epochs (7 and 3), decoded models and all **2,016 forecasts** matched
  the [five-week archive](#five-later-weeks-of-electricity-readings).
  A separate calculation from the original training rows and archive
  verified the six split CSVs, both label boundaries, every forecast
  and the ten chart values. Evcxr 0.23.0 ran all 11 code cells and five
  edits to `gap` and `offset`. The nine CSVs and three SVGs matched
  the standalone and suite runs byte for byte. All three charts
  returned the same values in plain text.
  Across the first 40 lessons, all 89 CSVs and 334 decoded tensor files
  matched the previous suite. Only `candidates/elapsed.svg` and
  `hybrid/reuse.svg` changed among the 112 earlier charts. We used the
  first complete run; an earlier attempt stopped at the notebook-source
  check for Kettle and contributed no measurements.
- The [40 lessons through Spool](results/notebooks-spool.csv) took **110.476 s**. [Spool](../notebooks/spool.ipynb)
  took **36.439 ms** with **7,897,088 bytes (7.53 MiB)** peak RSS.
  All 87 earlier CSVs matched byte for byte and all 334 earlier tensor
  files matched in decoded headers and exact payloads. Only the Candidates
  and Hybrid timing plots changed among the previous 109 charts.
  An independent calculation from the two bundled CSVs reproduced
  all 101 visits, 100 ranks and cosine scores, and 12 plotted counts
  and byte budgets. The lesson checks 167,415 Float32 results against
  a row scan. `cargo xtask guide` also counts zero scores at five depths
  directly from the words shared by the products. Evcxr 0.23.0 ran
  all 11 code cells and four edits to `rank`. The two CSVs and three
  SVGs matched both standalone and suite Cargo runs byte for byte.
  Each chart also returned all its labels and values in plain text.
- The [39 lessons through Trolley](results/notebooks-trolley.csv) took **130.893 s**. [Trolley](../notebooks/trolley.ipynb)
  took **246.365 ms** with **15,843,328 bytes (15.11 MiB)** peak RSS.
  All 86 earlier CSVs matched byte for byte and all 334 earlier tensor
  files matched in decoded headers and exact payloads. Only the Candidates
  and Hybrid timing plots changed among the previous 107 charts.
  A separate calculation from both CSVs matched every product ID, score,
  hit and shared-prefix marker on the 100 exported rows, plus all ten
  values on the two Trolley plots. The standalone run reproduced both
  SVGs and the CSV byte for byte. Evcxr 0.23.0 executed all 14 code
  cells, including three edits to `places`. Its two SVGs and CSV
  matched Cargo, and both chart cells returned all labels and values
  as a plain-text alternative.
- The [38 lessons through Petals](results/notebooks-petals.csv) took **164.092 s**. [Petals](../notebooks/petals.ipynb)
  took **3.520 s** with **8,126,464 bytes (7.75 MiB)** peak RSS.
  All 86 earlier CSVs matched byte for byte. All 322 earlier tensor files
  matched in decoded headers and exact payloads. Only the Candidates and
  Hybrid timing plots changed among the previous 104 charts. The standalone
  lesson reproduced all 12 Petals checkpoints and three plots.
  Eight inference-only exports independently confirmed both probability
  means on all 30 validation flowers × three species and all 16 plotted values.
  Evcxr 0.23.0 ran all ten code cells. The four best models and three
  SVGs matched Cargo, with a text alternative for each chart. Editing
  the flower to 13, then 30 and back to 1 reproduced the original chart.
- The [37 lessons through Harbor](results/notebooks-harbor.csv) took **130.521 s**. [Harbor](../notebooks/harbor.ipynb)
  took **43.443 ms** with **4,915,200 bytes (4.69 MiB)** peak RSS.
  All 82 shared lesson CSVs matched byte for byte after matching the
  generated Digits folder names. The 320 existing SafeTensors files
  matched in decoded headers and exact payloads. Only two timing plots
  changed among the 102 earlier charts. A separate count-based calculation
  matched all 12 Harbor scores and ranks. Evcxr 0.23.0 ran all 13 code
  cells and three query edits, matching the two SVGs with text alternatives,
  two index contents and four exported CSVs from Cargo.
- The [36 lessons through Bus stops](results/notebooks-stops.csv) took
  **105.949 s**. [Bus stops](../docs/cross-validation.md)
  took **2.656 s** with **9,404,416 bytes (8.97 MiB)** peak RSS.
  All 65 shared CSVs and 299 tensor files matched the previous suite
  after accounting for generated paths and metadata order. The extra
  scoring weights preserved all five Motion models and unweighted
  scores. Mean log loss ↓ across the 17 individual people matched
  `weighted.pooled` at **0.493031857320**. After adjusting cell scopes
  for Evcxr, version 0.23.0 ran nine code cells, tried three edits and
  reproduced the three Cargo SVGs, 17 CSVs, seven models and scores.
- The [35 lessons through Listeners](results/notebooks-listeners.csv) took **91.026 s**. [Listeners](../docs/weighted-evaluation.md)
  took **1.034 s** with **9,224,192 bytes (8.80 MiB)** peak RSS. Both
  models, 1,750 validation predictions and 875 weighted rows matched
  the ensemble and weighted studies. All 62 shared CSVs and 293 tensor
  files matched the previous suite after accounting for generated paths
  and metadata order. Evcxr 0.23.0 ran eight cells, checked three edits
  and reproduced both SVGs with text alternatives and all three CSVs.
- The [34 MAP-era lessons](results/notebooks-map.csv) took **82.914 s**. [Bookmarks](../docs/rank-map.md) took
  **0.19 s** with **7,028,736 bytes (6.70 MiB)** peak RSS. The model and
  238 validation scores matched the paired ranking study. All 61 shared
  CSVs and 290 tensor files matched the previous suite after accounting
  for generated paths and metadata order. After moving a borrowed CSV
  mapping into its cell’s closure for Evcxr, Cargo reproduced both SVGs
  and the CSV exactly. Evcxr ran eight cells, verified six edits and
  reproduced both SVGs with text alternatives.
- The [33 ensemble-era lessons](results/notebooks-ensemble.csv) took **81.674 s**. [Three predictions](../docs/ensemble.md)
  took **4.53 s** with **7,569,408 bytes (7.22 MiB)** peak RSS. Evcxr
  ran eight code cells, checked rows 1, 17 and 171, and reproduced both
  Cargo SVGs. Batches of 1, 32 and 512 needed 921, 30 and 3 model reloads
  after verification and produced identical validation metrics. Three
  model content digests and 1,228 predictions matched the paired study.
  All 61 shared CSVs and 281 tensor files matched the previous suite
  after accounting for generated paths and metadata order.
- The [32 ramp-era lessons](results/notebooks-ramps.csv) took **89.735 s**. [Ramps](../docs/piecewise.md) took
  **3.71 s** with **7,569,408 bytes (7.22 MiB)** peak RSS. All three
  seed-42 model content digests and 921 validation predictions matched
  the paired study. The previous suite's 58 CSVs and 272 tensor files
  matched after accounting for metadata ordering and generated paths.
- The [31 ranking-era lessons](results/notebooks-ranking.csv) took **82.007 s**. [Ranking](../docs/rank-weighting.md)
  took **0.98 s** with **6,832,128 bytes (6.52 MiB)** peak RSS. All six
  selected epochs, model content digests and 1,428 validation predictions
  matched the paired study. Evcxr ran 11 code cells, changed the last
  venue’s score and matched Cargo’s ranked CSV and three SVGs. All 58
  CSVs and 257 tensor files shared with the previous suite agreed after
  accounting for metadata ordering and the new grid paths.
- The [earlier 31 lessons](results/notebooks-buckets.csv) took **94.284 s**. [Hash buckets](../docs/hash-buckets.md)
  took **1.23 s** with **23,658,496 bytes (22.56 MiB)** peak RSS. All
  three model content digests and 92,838 validation predictions matched
  the seed-42 benchmarks. Evcxr ran ten code cells and the 512-bucket
  edit, matching both CSVs and three SVGs. The previous 56 CSVs and
  248 tensor files matched after accounting for metadata ordering.
- The [30 review lessons](results/notebooks-reviews.csv) took **85.041 s**. [Reviews](../docs/reviews.md)
  took **17.33 ms** with **4,423,680 bytes (4.22 MiB)** peak RSS. All
  80 edits matched both reloaded classifiers. Evcxr ran nine code cells
  and five edits. The earlier 56 CSVs and 246 tensor files agreed with
  the previous run after accounting for SafeTensors metadata order.
- The [29 headline-era lessons](results/notebooks-headlines.csv) took **88.103 s**. [Headlines](../docs/headlines.md)
  took **14.90 ms** with **3,981,312 bytes (3.80 MiB)** peak RSS. Both
  models and the validation SVG matched the standalone lesson. Cargo
  checked 64 word combinations; Evcxr ran ten code cells and four edits.
- The [28 Airfoil-era lessons](results/notebooks-airfoil.csv) took **112.257 s**. Airfoil took **4.07 s** with
  **7,307,264 bytes (6.97 MiB)** peak RSS. Both models and all 614
  predictions matched the seed 42 validation exports. Evcxr ran eight
  code cells. All 21 sweeps had matching SVG and text values.
- The [27 shopper-era lessons](results/notebooks-shoppers.csv) took **74.802 s**. Similar shoppers took **4.61 s**
  with **10,010,624 bytes (9.55 MiB)** peak RSS. Its two best models and
  all 747,520 ranked scores matched the seed 42 validation comparison.
- The [26 review-era lessons](results/notebooks-review.csv) took **76.980 s**. Spambase took **0.48 s** with
  **9,060,352 bytes (8.64 MiB)** peak RSS. Bank Marketing took **0.82 s**
  with **7,159,808 bytes (6.83 MiB)**. Both models matched the paired
  seed 42 fits. Evcxr ran nine code cells in each lesson and reproduced
  both validation CSVs and all seven SVGs after nine edits and resets.
- The [24 sensor-era lessons](results/notebooks-signals.csv) took **98.320 s**. Appliance forecasts took **0.62 s**
  with **9,355,264 bytes (8.92 MiB)** peak RSS. Phone activities took
  **0.73 s** with **9,125,888 bytes (8.70 MiB)**. Evcxr reproduced both
  prediction CSVs, the 18 slice scores and all eight SVGs. We tried four
  edits in lesson 23 and six in lesson 24, then restored the defaults.
- In the [shuffle suite](results/notebooks-packed.csv), the first 64 neural content digests matched the [click history suite](results/notebooks-suffix.csv).
  That run took **82.148 s**. Shuffle blocks took **4.91 s** with
  **6,848,512 bytes (6.53 MiB)** peak RSS. All nine model digests and
  the full `fits.csv` matched an independent run of the same grid.
  Evcxr ran all eight code cells, reproduced the three SVGs and CSV
  byte for byte, and displayed the edited seeds and block sizes.
- In the click history suite, the first 63 neural content digests matched the [neighbor votes suite](results/notebooks-neighbor-votes.csv).
  That run took **87.285 s**. Click history took **3.30 s** with
  **16,744,448 bytes (15.97 MiB)** peak RSS. Its network and history
  content digests matched the [study](#click-history). Evcxr ran all
  14 code cells and reproduced the three SVGs and validation CSV byte
  for byte. Five edited configurations matched 45 independent
  group-by-method comparisons, including popularity and pure history.
- In the neighbor votes suite the first 62 model content digests matched the [similar letters suite](results/notebooks-letter-neighbors.csv).
  The full run took **62.766 s**. Handwritten digits took **0.50 s**
  with **12,222,464 bytes (11.66 MiB)** peak RSS. Its model matched
  the playbook. Evcxr ran all ten code cells and reproduced the four
  SVGs and both CSVs byte for byte. All five edited examples and their
  15 training labels matched the independent validation calculation.
- In the similar letters suite the first 61 model content digests matched the [embedding reuse suite](results/notebooks-embedding-reuse.csv).
  Lesson 19 reproduced lesson 14’s classifier. The full run took **62.608 s**.
  Similar letters took **1.33 s** with **16,252,928 bytes (15.50 MiB)**
  peak RSS. Evcxr ran all 11 cells and matched Cargo’s three SVGs and
  240 exported neighbors byte for byte. One and four threads gave the
  same 37,820 ordered pairs. Changing the letter and depth reproduced
  all 24 edited bars and text alternatives. Lesson 10’s `related_each`
  search also reproduced all five SVGs and both CSVs in Evcxr.
- In the embedding reuse suite all 61 model content digests matched the [sparse suite](results/notebooks-sparse-inputs.csv).
  The embedding reuse suite took **62.852 s** combined. Lesson 10 took
  **2.68 s** with **12,206,080 bytes (11.64 MiB)** peak RSS.
- In the sparse suite all 61 model content digests matched the [diversity suite](results/notebooks-diversity.csv).
  That suite took **62.456 s** combined. Lesson 10 took **2.56 s** with
  **12,107,776 bytes (11.55 MiB)** peak RSS. Evcxr ran 13 code cells.
  All four default SVGs and `channels.csv` matched Cargo byte for byte.
  Editing the batch size reproduced the six input sizes in SVG and text;
  the first ten visitors matched all 90 archived column–value pairs.
- In the diversity suite, the first 60 model content digests matched the [robust regression suite](results/notebooks-robust.csv).
  Lesson 18 reproduced the lesson 16 ranker. All 18 lessons took
  **61.884 s** combined. Diversity took **2.50 s** and **11,616,256
  bytes (11.08 MiB)** peak RSS. Evcxr ran all 11 code cells and matched
  Cargo’s three CSVs and three SVGs byte for byte. We checked the
  [full-catalog reference](#variety-within-a-list) against 180 displayed
  IDs from three shoppers × six edited penalties and all 48 bar values
  in SVG and text, including the alternative buyer overlap view.
- The first 36 model content digests matched the [repeats suite](results/notebooks-repeats.csv).
  The 24 additional digests and scores matched the Abalone grids in the
  [label error study](#regression-under-label-errors). In that earlier suite, lesson 17 took
  **10.94 s** and **7.03 MiB** peak RSS. Evcxr ran all nine cells with
  each dataset. Editing step 6 reproduced all 36 paired RMSE labels in
  the charts and plain text. Lesson 2 also checks a transformed row
  against the mixed-input API.
- The original 17-lesson timings predate the extra scale comparison in step 3 of
  lesson 17. With that edit, four independent Evcxr runs (two datasets
  × two scales) matched the [paired study](#paired-target-scales) on
  all 96 seeds, epochs and validation score sets. The four cutoff bars
  in each run matched the fitted divisors times δ. Editing step 6
  reproduced all 72 RMSE labels in both SVG and text.
- After adding original units, `cargo notebooks robust --check` took
  **10.60 s** and **7,159,808 bytes (6.83 MiB)** peak RSS for 24 fits.
  Eight fresh Evcxr runs crossed cars and shells, both scales and both
  threshold units. All 192 fit records matched their respective studies,
  including the resolved thresholds. We checked all 32 preview bars and
  144 edited RMSE labels against the recorded values.
- The first 35 model content digests matched the [graph sweep suite](results/notebooks-graph-sweep.csv).
  Repeats trained the same ranker as Links. The first 34 models match the
  [peer-vote suite](results/notebooks-peer-votes.csv).
  Links trained the same ranker as Hybrid. The [Web shuffle suite](results/notebooks-web-shuffles.csv)
  predates the [seed-42 peer-vote ranker](#peer-votes).
  The [earlier shuffle run](results/notebooks-shuffles.csv) predates Web step 10.
  The [reliability suite](results/notebooks-reliability.csv) predates paired shuffles.
  The [earlier Confidence run](results/notebooks-confidence.csv) predates the reliability diagrams.
  The [thirteen-lesson suite](results/notebooks-shift.csv) predates Confidence.
  The [prior run](results/notebooks-msweb.csv) predates the calendar and format charts and the single-shopper
  session exercise in Hybrid.
- Repeats: Evcxr 0.23 ran all 11 code cells and reproduced the three
  default SVGs and three CSVs byte for byte. Replay steps 6–8 with `every`
  from 1 through 10. The [combined CSV](results/notebook-repeats.csv)
  keeps the three single-source rows once per order, followed by each
  interval. All 26 rows matched an independent reconstruction using
  373,760 full-catalog CLI scores. All 160 edited bar values matched
  their text alternatives and CSVs. [Try the controls](../docs/repeats.md#let-ranknet-fill-the-shelf).
- Links: Evcxr 0.23 ran all ten code cells, displayed three SVGs with
  text alternatives and matched Cargo’s default charts and CSVs byte
  for byte. Change `choice` in step 7 to 50, 20, 10, 5 and 1. The
  [combined CSV](results/notebook-links.csv) contains those five
  `display-*.csv` exports with a single header. A separate Rust check
  constructed ten pools and ranked their IDs using 373,760 scores
  from `predict` on the full validation CSV. All 20 NDCG@10 values
  and distinct counts agreed. [See the study](#reusing-a-product-graph).
- Regression and Retail: both `shuffles.svg` plots matched the
  [paired shuffle study](#paired-feature-shuffles). All 30 rows in the
  regression lesson’s `shuffles.csv` agreed on input names, round, RMSE
  increase and resulting RMSE. Ten older CSVs and charts were byte-identical.
  Evcxr 0.23 ran all 22 code cells, returned seven SVGs with text
  alternatives and reproduced both models and the same files. Editing
  Regression step 8 to show rounds 1, 5, 9, 10 and the mean reproduced
  the archived scores in both the chart and text. The Evcxr process
  reported peaks of 16.12 and 23.16 MiB in that order; the table above
  uses separate Cargo processes for each lesson.
- Classification: the extra reliability plot shows one validation
  flower in the 80–90% band. Its first guess (82.01%) was the only
  error. All 30 correct species appeared in the first two guesses.
- Confidence: the model, temperature and all 18 comparison fields matched
  the [seed-42 study](#classifier-confidence). All three earlier SVGs
  matched byte for byte. The two new diagrams matched the CLI. See
  [checking ranks in batches](#checking-ranks-in-batches) for paired runs.
- Evcxr 0.23 ran all 19 code cells across Classification and Confidence.
  Its seven SVGs had text alternatives. Re-running the last example for
  rows 1, 3,010 and 12 matched the CLI’s top three IDs and displayed
  probabilities before and after scaling.
- Counts and Retrieval: Cargo and Evcxr matched the CLI calendar chart
  and all 12 rows of the [format comparison](../design/shelf-formats.csv).
  The quarterly deviance chart, six recommendations, nine embedding
  vectors and cosine chart were byte-identical to the earlier run.
- Microsoft Web: both networks read the same [nine-column feature tables](results/native-peer-votes.json)
  (1,174,199 candidates). The two model content digests and 67,960
  top-ten ID/score pairs matched the validation playbooks. All 192
  original comparison fields matched the [first Web study](results/native-msweb-c91c05c.json).
  The 30 changes and scores in `shuffles.csv` matched the [ranker study](#reusing-ranking-scores).
  Step 11 adds `peer-votes.csv`. A separate Rust calculation rebuilt
  confidence and votes directly from the reference visits and checked
  all 90 fields against the two rules and the paired rank counts.
  In the [previous run](results/notebooks-peer-votes.csv) the two fits took **4.66 s** and **4.57 s**, and the
  shuffles took **4.74 s**. The full lesson took **15.75 s** and peaked
  at **13.83 MiB**. The earlier lesson trained only one model.
- Evcxr 0.23 ran all 24 Web code cells and returned six SVGs with text
  alternatives. Switching `signal` reproduced all 33 shuffle values.
  Changing `top` from 1 through 10 reproduced 40 NDCG values in both
  SVG and text, plus all ten pairs of gains and losses. Both input
  tables, ranked exports and three comparison CSVs matched Cargo byte
  for byte. The kernel process peaked at **28.58 MiB** including prior cells.
- Hybrid: all 230 measurements in 23 CSV rows and the model content digest
  matched the [archive](results/native-hybrid.json). Step 10 reproduced
  the [request study](results/native-requests.json) on 1,460 incoming
  shoppers: 65,345 scores, 77.95% recall@50 and 0.3881 NDCG@10.
- The [previous twelve-lesson run](results/notebooks-index.csv) predates
  Microsoft Web and the suite summary.

Since the [first hybrid lesson](results/notebooks-hybrid.csv), step 8
also warms up one- and four-thread indexes, then alternates the order of
five timed repeats each in the same process. Every pool and all 129,538
streamed scores in step 9 matched the reference. Use the [fresh-process
study](#reusing-a-hybrid-index) to compare RAM by method. The
[previous run](results/notebooks-direct.csv) predates the hybrid lesson.
The [first eleven-lesson run](results/notebooks-candidates.csv)
used a CSV handoff for both shorter pools. The current candidate notebook
scores three pools in memory and saves an extra timing plot. Compare paths
using the matched trials above. The [ten-lesson run](results/notebooks-clicks.csv)
predates two-stage retrieval. The [nine-lesson run](results/notebooks-analysis.csv)
predates the MSNBC example. The [earlier run](results/notebooks-2026-12-14.csv)
predates the regression heatmap and additional retail shortlist plot.

### Checking ranks in batches

[Session 1](results/notebooks-rank-batches.csv) · [Session 2](results/notebooks-rank-batches-repeat.csv)
· [Medians and paired changes](../design/lesson-batches.md)

```sh
cargo xtask confidence --lesson-control path/to/earlier/notebooks
cargo xtask confidence --archive
```

Build the control in a separate checkout of `b994165` with
`cargo build --locked --release --example notebooks`. Keep that checkout
in place: the executable reads its bundled Letters recipe and splits from
there. Pass its `target/release/examples/notebooks` executable to the
first command in the current checkout. The second command checks the
published measurements offline.

- **Full** retains two rankings for every test letter. **Batched** checks
  the same 78,260 ranks in blocks of 256 letters, including the 194-row
  tail. It reopens the CSV to score row 12 and also writes two reliability
  plots. Both use seed 42, two training threads and the validation-selected
  network. These are complete lessons with different outputs.
- Run six pairs of new release processes per session, alternating AB/BA.
  Include every run. **Lesson time** comes from `lesson.json`. **Fit + load**
  uses the timer printed in milliseconds to one decimal place. Subtract
  it from lesson time within each process for an estimate of everything
  else, including calibration, test passes and plots. **Whole process**
  includes startup and exit. **Peak RAM** uses the lesson's OS high-water
  mark, converted from bytes before computing medians.
- The control executable was identical in both sessions. Session 1 used the
  batched lesson with a notebook-local text table. Session 2 used `e762413`,
  which shares the terminal and SVG rounding rules for near-zero gaps.
  The suite CSV above is from the first version.
- Report each session separately. **Paired change** is the median of six
  batched-minus-full differences. **Lower in** counts rounds in which
  the batched measurement was smaller. Subtracting the two group medians
  can give a different result.

Peak RSS fell in **all 12 pairs**. The median fell by **16.44%** and
**15.66%** in sessions 1 and 2. Lesson time rose **12.98%** in the first
session and fell **5.25%** in the second. The median paired time change
was positive in both. Even after subtracting fit and load, the median
paired difference changed sign, from **+5.63 ms** to **−4.94 ms**.
Treat this as evidence of a memory saving. There was no consistent
speed improvement. All 24 fits matched the archived model identity,
temperature, comparison CSV and three original plots. The 24 extra
plots matched the two [published diagrams](#reliability-diagrams).
