# CPU inference benchmarks

For an interactive request, check **p99 latency ↓**. For a file of
predictions, check **rows per second ↑**. For a memory budget, check
**peak RAM ↓**. Compare the same task and batch size.
[See held-out prediction quality](evaluation.md).
For recommendation searches, [set a deadline and count late calls](requests.md#try-a-deadline).
For a ranker, [time a complete list](rank-weighting.md#time-one-query) including top-ten selection.
For the width-16 CPU change, [compare each API across builds](rank-projection.md#compare-the-same-call).
For categorical IDs, [compare session buffers and peak RAM](rank-inputs.md#compare-the-same-model).
At the default width of 32, [compare single rows and short batches](row-projection.md#compare-request-and-row-rates).
On Apple silicon, [check 64-wide networks and the cost of halving the width](bench-atlas.md#can-the-same-network-answer-faster).
For three models, [measure the cost of encoding raw inputs](ensemble-inputs.md#compare-the-same-request).
For three members in one model, [compare calls/s with rows/s](shared-speed.md#compare-one-call-with-a-batch).
For a list of likely classes, [compare owned and borrowed results](class-speed.md#time-the-same-list).
For a wide classifier, [compare dense and sparse inputs](sparse-inputs.md#choose-a-batch)
on the same rows with one or four scoring threads.
When you also need embeddings, [time both outputs together](embedding-reuse.md#time-both-outputs).
For the cost of reading and writing a whole file, [compare two CSV writers](suffix.md#export-the-same-predictions).
For a file of short texts, [time word lookup and CSV export](#how-much-does-word-lookup-cost).
For one text at a time, [count how many calls meet a deadline](messages.md#try-a-deadline).
For model startup, [compare loading with checking the file](bundles.md#measure-save-and-load).

## Native Rust and XGBoost

Try **Iris · Binary → All sizes → Throughput**. On these repeated
validation rows, TabRivet handled more rows per second at 1 and 32
rows per call. XGBoost led at 512.

<div class="tr-response">
<template><!--
{{#include ../benchmarks/results/native-response-2026-12-13-summary.csv}}
--></template>
</div>

One **call** scores a whole batch. **µs** means microseconds.
p50 is the median call. In 20,000 timed calls, [p99 is the 19,800th
shortest time](metrics.md#is-p99-the-slowest-call). The chart takes the median of those process results,
not the percentile of all calls pooled together.

| Warm p99 ↓ · 1 row per call | TabRivet | XGBoost trees |
| --- | ---: | ---: |
| Iris · binary | 0.292 µs | 6.291 µs |
| Iris · multiclass | 0.334 µs | 10.541 µs |
| Bike Sharing | 1.042 µs | 64.875 µs |

These in-process times exclude startup, CSV parsing, queueing and
network traffic. Each worker loads its model once. [All measurements
as CSV](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-response-2026-12-13-summary.csv)
· [Metric definitions](metrics.md#speed-and-memory).

### Peak RAM by batch size

Choose **All sizes → Peak RAM (RSS)** above. Each number below is the
median of nine process peaks, in **MiB ↓**. The columns show rows per call.

| Task | Model | 1 | 32 | 512 |
| --- | --- | ---: | ---: | ---: |
| Iris binary | TabRivet | 2.45 | 2.41 | 2.39 |
| Iris binary | XGBoost | 5.69 | 5.58 | 5.61 |
| Iris multiclass | TabRivet | 2.47 | 2.41 | 2.39 |
| Iris multiclass | XGBoost | 6.44 | 6.45 | 6.58 |
| Bike Sharing | TabRivet | 4.23 | 4.22 | 4.92 |
| Bike Sharing | XGBoost | 28.72 | 28.94 | 28.45 |

At 512 rows on binary Iris, XGBoost processed more rows per second
but used **5.61 MiB** against TabRivet’s **2.39 MiB**. Peak RAM includes
model loading, runtime libraries, inputs, timing samples and output checks.
The workers stored 20,000, 5,000 and 2,000 timings respectively, so small
changes do not isolate the cost of a larger batch.
[Compare training RAM](evaluation.md#peak-ram).

### What was measured?

The default Rust trainer and predictor ran on one Apple M5 Pro CPU thread,
macOS 26.4.1, Rust 1.100.1. XGBoost 3.4.1 used its native dense tree API.
The release build used the Rust library at `25b1691`. Each cell in the
chart is the median of nine fresh processes: three seeds and three trials.
All 162 processes passed prediction checks. The 1,458,000 calls returned
65,016,000 rows, cycling through a small validation split.

| Validation metric ↓ · lower is better | TabRivet | XGBoost |
| --- | ---: | ---: |
| Iris binary log loss | 0.0998 | 0.1029 |
| Iris multiclass log loss | 0.1008 | 0.1330 |
| Bike Sharing RMSE, rentals per hour | 61.29 | 74.13 |

Both models classified 29 of 30 **validation** flowers correctly per task.
Log loss penalizes confident mistakes. RMSE gives large misses more weight.
These rows selected the best epoch or tree round. The [separate test
comparison](evaluation.md#prediction-quality-on-held-out-rows) uses later
hours and different flowers.

TabRivet had lower single-row p99 for all three tasks in these runs.
For binary Iris at 512 rows per call, XGBoost had higher throughput
(4.85 million vs. 4.47 million rows/s). Try different batch sizes on
[your own data](predict.md#in-process-latency). Run `cargo xtask verify`
to check the published records and charts.

## How much does word lookup cost?

**67,257 headlines, the same predictions.** Turning the titles into
sparse rows took **69.96 → 19.56 ms**. Starting with a CSV, reloading
the model, scoring and writing a new CSV took **112.45 → 60.94 ms**.
The two output files matched byte for byte.

**Before**, the encoder searched a sorted list for every word or
three-character window. **After**, it builds a small [lookup table](features.md#reuse-a-word-dictionary)
and checks every candidate against the full term. The loader also avoids
building a second set of names when they are already in strict order.

<div class="tr-figures">
<img src="assets/benchmark-text-encode.svg" alt="Encode time per row ↓. Reviews: 1.12 to 0.45 µs for words and 4.95 to 1.43 µs with triples. Headlines: 1.04 to 0.29 µs.">
<img src="assets/benchmark-text-ram.svg" alt="Peak RAM for CSV export ↓. Reviews: 4.42 to 4.38 MiB for words and 4.73 to 4.66 MiB with triples. Headlines: 6.64 to 6.53 MiB.">
</div>

### When you already have the text

Load a `text::Predictor` **once**. Call `model.vocabulary().transform(...)`
on text in memory. The chart divides the time for the whole file by its
row count. The table gives totals in **microseconds** (1,000 µs = 1 ms).
Peak RAM includes the input strings and the complete sparse matrix.

{{#include ../design/text-speed-sdk.md}}

The new table costs eight bytes per column. That is **184,832 bytes**
for 23,104 words, while the process peak stayed at **19.06 MiB** to
two decimals. The table is only one allocation in the process.

### When you start from a CSV

`text predict` reads up to 128 rows at a time here. **Export** includes
model loading, reading, encoding, scoring and saving the file. **Wall**
also includes process startup, argument parsing, reporting and exit.
Lower times and lower peak RAM are better.

{{#include ../design/text-speed-cli.md}}

**Small files can take longer.** Encoding six words-only examples saved
less than a microsecond, yet the export took longer in five of six pairs.
Each run creates and syncs a file. For a single message, keep the model
open and call [`predict_one`](predict.md#predict-one-document).

<details>
<summary>Paired differences, first build and measurement conditions</summary>

For each pair, subtract **before** from **after**, then take the median
of the six differences. Negative means less time or RAM. For the 412
words-only reviews, four exports got faster even though the median
export time rose from 7.99 to 8.39 ms.

{{#include ../design/text-speed-pairs.md}}

The first experiment changed lookup alone. Building the index increased
median model load time on all five workloads. The second experiment
above also simplified name validation. Both use the same baseline;
compare within each experiment.

{{#include ../design/text-speed-index.md}}

We ran seed 42 logistic models on [six invented examples](reviews.md),
[412 Amazon and IMDb validation reviews](sentiment.md) and
[June’s news headlines](news.md). One CPU thread, Apple M5 Pro, macOS
26.4.1, Rust 1.100.1. Each build ran once to warm up, then six times
in alternating order, always in fresh processes. The SDK and CLI have
separate runs. Small differences can vary with other work on the machine.

</details>

Replay these two comparisons and the later [batch regression check](messages.md#what-about-a-whole-file)
offline with `cargo xtask text-speed --archive`.
[See the inputs, commands and raw measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#frozen-text-lookup).

## Timing millions of calls

How much RAM does it take to **measure** latency? We scored the same
[MSNBC test visitors](clicks.md#runtime-and-peak-ram) with the same
Rust model. **Before**, the CLI stored a duration for every batch.
**After**, it [counts common durations](predict.md#how-exact-percentiles-fit-in-memory)
and keeps the others individually. Every call still counts.

<div class="tr-figures">
<img src="assets/benchmark-timing-ram.svg" alt="Median peak MiB before and after: 37,276 calls 8.11 to 7.81; 372,760 calls 13.02 to 7.91; 969,176 calls 17.61 to 8.11; 1,460 calls of up to 256 rows 8.12 to 8.09. Lower is better.">
<img src="assets/benchmark-timing-rate.svg" alt="Median million CSV rows per second before and after: 37,276 calls 1.357 to 1.356; 372,760 calls 1.368 to 1.409; 969,176 calls 1.379 to 1.362; 1,460 calls of up to 256 rows 1.606 to 1.620. Higher is better.">
</div>

At **969,176 single-row calls**, median peak RAM fell **54%**. Median
p99 was **0.667 µs** in both builds. CSV throughput fell **1.2%**,
with wide variation between runs. For **1,460 batches** the memory
difference was just **0.03 MiB**.

Each bar is the median of five fresh CLI processes on one Apple M5 Pro
thread. We alternated the build order. The timer includes CSV input for
throughput and only scoring and decoding for latency. Predictions and
top-three suggestions matched byte for byte.

### Beyond the old one-million-call limit

One run completed **37,276,000 single-row calls** in **30.70 s** of
CSV processing, with **8.44 MiB** peak RAM and zero temporary bytes.
That’s 1,000 passes over 37,276 rows.

For larger batches we compared **two counter layouts**. A fixed table
starting at zero missed the typical 32-row call. Centering it on the
first 2,048 calls’ median saved RAM and avoided a temporary file in all
three paired runs, but throughput was lower each time.

| 1,165,000 calls · up to 32 rows | Fixed | Adaptive |
| --- | ---: | ---: |
| Peak RAM ↓ | 19.03 MiB | 10.44 MiB |
| Temporary bytes ↓ | 9,320,000 | 0 |
| Rows/s ↑ | 1,482,386 | 1,419,605 |
| p99 per batch ↓ | 20.417 µs | 22.333 µs |
| Wall time ↓ | 25.17 s | 26.26 s |

These are three-run medians. Wall time includes startup and finding the
percentiles. On other machines, a wider spread of times can still require
a temporary file. Check `timings.timing_spill_bytes` on your workload.

[Download all 91 measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-timing-ram.csv)
· [Repeat the comparison](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#exact-csv-latency-percentiles).

## Earlier LibTorch comparison

This earlier run used LibTorch for training and multi-row batches.
The **Standalone Rust** and **Previous Rust build** entries use the
same weights. Keep these results separate from the native run above.

<details>
<summary>Explore historical latency, memory and throughput</summary>

<div class="tr-response">
<template><!--
{{#include ../benchmarks/results/response-2026-12-13-summary.csv}}
--></template>
</div>

### Single-row response times

Each latency is in **microseconds per warm request**. In a process with
20,000 calls, p50 is the median and p99 is the 19,800th shortest duration.
The table reports the median of nine process results per cell.

| Task | Implementation | p50 µs ↓ | p95 µs ↓ | p99 µs ↓ | Rows/s ↑ | Peak MiB ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Iris binary | TabRivet | 0.250 | 0.292 | 0.334 | 3,677,147 | 92.9 |
| | XGBoost trees | 5.083 | 5.625 | 6.584 | 191,462 | 5.7 |
| | Standalone Rust | 0.250 | 0.292 | 0.334 | 3,500,252 | 2.5 |
| Iris multiclass | TabRivet | 0.250 | 0.292 | 0.334 | 3,418,609 | 92.9 |
| | XGBoost trees | 9.167 | 10.083 | 11.375 | 107,492 | 6.5 |
| | Standalone Rust | 0.292 | 0.292 | 0.375 | 3,183,151 | 2.5 |
| Bike Sharing | TabRivet | 0.750 | 0.875 | 1.000 | 1,273,956 | 94.6 |
| | XGBoost trees | 44.709 | 52.125 | 68.458 | 21,650 | 29.1 |
| | Standalone Rust | 0.792 | 0.875 | 1.000 | 1,212,250 | 4.3 |

On Bike Sharing, individual process p99s ranged from 0.875 to 1.541 µs for
TabRivet, 54.125 to 388.500 µs for XGBoost and 0.958 to 1.208 µs for
standalone Rust. A single median hides scheduling noise. The host clock
resolution was about 0.042 µs. Differences of one tick between fast calls
are inconclusive. Treat these numbers as observations on this workload.

### Choosing a build

For a memory-constrained application that scores one row at a time, start
with the standalone build. On Bike Sharing it peaked at 4.3 MiB while the
full build peaked at 94.6 MiB. Load the model once and reuse it.

| Bike Sharing, one row | File size ↓ | Model load µs ↓ | First call µs ↓ | Warm p99.9 µs ↓ |
| --- | ---: | ---: | ---: | ---: |
| TabRivet | 53,500 B | 173.8 | 1.9 | 1.208 |
| XGBoost trees | 5,363,154 B | 7,846.5 | 236.0 | 128.792 |
| Standalone Rust | 53,500 B | 120.6 | 1.8 | 1.167 |

For larger batches the full build had the highest throughput in this
experiment. The table below counts **rows per second ↑ at 512 rows per
request**. XGBoost handled more rows than standalone Rust on binary Iris.

| Task | TabRivet | XGBoost trees | Standalone Rust |
| --- | ---: | ---: | ---: |
| Iris binary | 10,537,134 | 5,225,706 | 4,789,617 |
| Iris multiclass | 9,179,445 | 1,782,820 | 4,095,032 |
| Bike Sharing | 5,120,842 | 138,222 | 1,215,579 |

### Running under a 64 MiB limit

Both standalone Rust and XGBoost finished all three Bike Sharing runs in
separate one-CPU Linux containers with swap disabled. Per seed, each
worker scored 2,000 batches of 512 repeated validation rows. Peak cgroup
memory ranged from **12.3 to 13.6 MiB** for standalone Rust and **46.5 to
47.6 MiB** for XGBoost. This includes the shell and can include cached
file pages. The check used x86-64 emulation on Apple Silicon. Its memory
accounting differs from the native macOS process measurements above.

For a new Linux run, add `--cgroup DIR` to the Rust comparison command.
Use a delegated cgroup v2 parent with the CPU and memory controllers.
Each worker gets one CPU, 64 MiB and no swap. The new method measures
per-process scopes directly on Linux; the numbers above include Docker.

### What changed

The previous build used general tensor operations on each row. The new
[CPU path](architecture.md#two-inference-builds) packs small networks
once, writes normalized features directly into the input buffer and
reuses softmax weights. Single-row p50 fell from 2.958 to 0.250 µs on
binary Iris, 2.917 to 0.250 µs on multiclass Iris and 4.583 to 0.750 µs
on Bike Sharing. At 512 rows the Bike Sharing p50 went from 116.458 to
102.292 µs. We kept the standard LibTorch path for multi-row batches
in the full build.

</details>

## Run a local comparison

Use `cargo xtask compare --task binary` for an offline check after fetching
the Rust dependencies. It times TabRivet locally and labels the archived
XGBoost validation scores. For **live timings of both models**, provide the
official XGBoost 3.4.1 shared library and install libclang for the optional
Rust binding. Replace `PATH` with the actual library filename.

```sh
cargo xtask compare --xgboost PATH --trials 3 --batches 1x20000 32x5000 512x2000
```

Open `report.html` in the new `runs/compare.*/` directory. It includes
interactive timings, peak RAM and validation scores with their three-seed
ranges. Fresh fits also produce `fit-memory.csv`, one row per training
process. With `--include-test`, held-out results get their own charts.
The Rust XGBoost worker
creates a fresh `DMatrix` for each request to avoid prediction caching.
This adds work compared with the earlier direct dense API. Keep results
from the two protocols separate. For an inference change, reuse the inputs,
models and validation scores by supplying the original `pairs/` folder.
To compare with an earlier implementation, first save its `response`
executable outside the build tree. Substitute your actual paths below.

```sh
cargo xtask compare --xgboost PATH --reuse runs/compare.EXAMPLE/pairs --previous /path/to/old-response
cargo xtask verify runs/compare.EXAMPLE
```

For training changes, omit `--reuse` to fit new models. See the full
protocol in `benchmarks/README.md`.

### Measurement conditions

The following details describe the **earlier LibTorch run**. See the
[native run above](#native-rust-and-xgboost) for the Rust trainer.

- The December 13, 2026 run used an Apple M5 Pro, macOS 26.4.1, Rust
  1.100.1, LibTorch 2.15.0 and XGBoost 3.4.1. The candidate was `819c83d`,
  the original timing worker was `143a0bd`. Both were release builds.
- Every task used three training seeds and three timing trials with
  alternating process order, one CPU compute thread and one caller.
  The 324 fresh processes measured 2,916,000 requests. Each process
  made 50 warmups and then 20,000, 5,000 or 2,000 timed requests for
  batches of 1, 32 or 512. The validation rows repeat in order.
- The workers call the native Rust and XGBoost APIs on prepared inputs.
  The clocks cover model-specific transforms, computation and returning
  owned scores, including class probabilities. Throughput uses the
  entire timed loop. Peak process RSS includes framework libraries,
  buffers and checking outputs. Model loading and first prediction have
  their own timers. The filesystem cache was left intact.
- All classification decisions matched their corresponding reference.
  Across all builds, the largest probability difference was below
  0.0000003 and the largest regression difference was below 0.00023
  rentals. The benchmark stops on a changed class or an absolute
  difference over 0.000002 probability or 0.001 rentals.
- These are **in-process CPU times**. They exclude program startup,
  CSV input, queueing, concurrency, network calls and serialization.
  The neural and tree models have different sizes and training budgets.
  The repeated 30 Iris and 2,208 Bike Sharing validation rows do not
  represent arbitrary production traffic or accelerator performance.

Run `cargo xtask verify` to recompute the checked-in summary. The process
records, summary and run manifest are in `benchmarks/results/` with
prefix `response-2026-12-13`. The compressed raw timings stay in the
local run directory.
