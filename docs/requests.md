# Will the batch finish on time?

You have **100 microseconds** to find up to 50 products for each of
**four shoppers**. Can you finish at least 99% of requests on time?
On a warm index of 2,877 products, four threads cleared that target
overall, but missed it in two of eight rounds.

<img class="tr-cover" src="assets/requests.webp" width="1200" height="400" alt="A stopwatch between a single shopping basket and a batch of four.">

```sh
cargo xtask requests --archive 2877 --deadline-us 100
```

This reads the bundled timings offline. For a new measurement on
your machine, run `cargo xtask requests --deadline-us 20` on the
included 128 products.

These eight rounds compare ways to **send** requests on the earlier
index. A [separate six-round comparison](shelves.md) measures what
changed **inside** the index with the same buyers and products.

## Try a deadline

Start with **4 shoppers** and switch to **Late calls**. Then try **16**.
One call finishes when the last shopper’s results are ready.

<div class="tr-response" data-deadlines hidden>
<template><!--
{{#include ../design/request-deadlines.json}}
--></template>
</div>

| Method | What happens on each call | Late at 100 µs ↓ · 4 shoppers |
| --- | --- | ---: |
| Serial | Search the batch on one thread. | 3,732 |
| Session | Search one shopper at a time, keeping the same buffers across calls. | 3,032 |
| Parallel | Split the batch across four threads and return results in order. | 988 |

Each method handled **100,416 calls** on the larger catalog. Parallel
finished **99,428** on time (**99.02%**). In round six, it finished
12,227 of 12,552 on time (**97.41%**). The explorer counts every call
that took **at most** the selected time, including ties.

**What did the stopwatch cover?** Starting with prepared histories,
build a profile, search product text and shared buyers, [combine their
votes](hybrid.md) and copy the lists. This measures local Rust search
on an Apple M5 Pro. Budget separately for waiting to fill a batch,
network traffic, preparing inputs and [neural reranking](candidates.md#time-the-ranking-step).

## When the next request arrives before you finish

The stopwatch above starts at search. A customer also waits for a caller
to become free. To measure that wait, send one four-shopper request every
100 µs, even when the previous request is still running. Allow eight
waiting requests. If the queue is full, drop the new request and count
it as a deadline miss.

- **One caller:** give a single request all four search threads.
- **Four callers:** let each caller search its own batch on one thread.

Both use the same read-only index and one extra producer thread. The
producer spins to the next scheduled time and attempts admission without
blocking. It keeps the original schedule if it falls behind. Each worker
checks the serial answers for a complete cycle of prepared batches, warms
the chosen method, then checks every completed list against independent
matrix products. Checking starts after the finish timestamp and can delay
the next dispatch. A drop has no returned list.

### Read the clocks

The trace records the scheduled time, the actual submission attempt,
dispatch and completion. **Submit delay** is the first interval, including
any time the producer spent off CPU. **Queue time** runs from the attempt
to dispatch, including admission and wake-up. Together they form **wait**.
**Service** runs from dispatch through copying the last list. End-to-end
time is wait plus service for the same request. Percentiles of separate
intervals need not add up.

### Did 99% finish within 100 µs?

**No on the 2,877-product catalog.** Neither arrangement reached the
target in any of 12 rounds at 10,000 offered requests/s. In the last
round, four callers completed all 12,552 requests and still missed
3,166 deadlines. Queue time at p99 was 43.6 µs, service was 148.8 µs
and end-to-end time was 172.0 µs.

Here is the last of three series on that catalog, in execution order.
Each row is a fresh process with 32 passes over the incoming shoppers.
Every round offers **12,552 requests per arrangement**. A finish exactly
at 100 µs counts as on time. Misses include both drops and late finishes.
The three end-to-end percentiles use completed requests only, in µs.
Completed requests/s uses the full arrival window plus any time needed
to drain it. Peak MiB covers the whole worker, including preparation.

| Round | Callers | Done/s | Drops | Late | Misses | p50 | p95 | p99 | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 9,998.4 | 2 | 3,161 | 3,163 | 79.1 | 178.3 | 354.6 | 23.62 |
| 1 | 4 | 4,395.2 | 7,026 | 5,366 | 12,392 | 268.0 | 5,606.0 | 23,831.0 | 22.92 |
| 2 | 4 | 10,000.0 | 0 | 4,015 | 4,015 | 86.4 | 147.5 | 191.0 | 23.91 |
| 2 | 1 | 9,964.9 | 44 | 3,749 | 3,793 | 81.5 | 212.3 | 680.9 | 23.14 |
| 3 | 1 | 4,845.1 | 6,335 | 5,316 | 11,651 | 493.6 | 4,847.1 | 22,487.5 | 23.95 |
| 3 | 4 | 9,996.0 | 5 | 7,931 | 7,936 | 110.5 | 195.0 | 277.0 | 23.11 |
| 4 | 4 | 10,000.0 | 0 | 3,166 | 3,166 | 82.3 | 135.5 | 172.0 | 22.89 |
| 4 | 1 | 9,992.0 | 10 | 2,847 | 2,857 | 77.2 | 160.4 | 524.5 | 26.30 |

[Download all 48 process summaries (CSV)](assets/request-queue.csv),
including submission, queue, wait and service p99 for both catalogs.
On 128 products each process offered **11,680** requests. Four callers
met the deadline target in four of 12 rounds; one caller met it in none.
Across 581,568 arrivals, the worker checked every shortlist in the
**457,186** completed four-shopper requests. All IDs and scores matched.

**The host was shared.** On this 18-core Apple M5 Pro (macOS 26.4.1,
Rust 1.100.1), one-minute load averages at the start of the three
series were 139, 43 and 22. Even in the last series, the producer’s
submission delay reached 81.9 **milliseconds** at p99 in round one with
four callers. These runs show how to account for contention. Repeat the
test under your own arrival rate and CPU load before choosing a caller
count or promising a deadline.

### Repeat or rescore

```sh
cargo xtask request-queue --interval-us 100 --capacity 8 --deadline-us 100
cargo xtask request-queue data/shopping/retail-full --interval-us 100 --capacity 8
cargo xtask request-queue --from-run runs/request-queue.YOUR_RUN --deadline-us 75
```

Use `cargo xtask retail --all-items` first for the larger catalog.
`--output` accepts a new directory with an existing parent. Keep
`study.json` beside `arrivals.jsonl.gz`. Replay checks the trace digest,
catalog and query identities, round order, timing and coverage. It needs
neither the original CSVs nor another worker run. The summary tests run
offline with `cargo test -p xtask compare::requests::queue`.

## One shopper at a time

Use [one session per caller](indexing.md#one-shopper-at-a-time) when
histories arrive individually. It keeps the temporary storage used to
score products. It does not carry the last shopper’s preferences over
to the next one.

<div class="tr-figures">
<img src="assets/benchmark-requests-p50.svg" alt="One shopper, p50 microseconds, serial vs session: 128 products 2.83 vs 2.27; 2,877 products 14.85 vs 13.65. Lower is better.">
<img src="assets/benchmark-requests-p99.svg" alt="One shopper, p99 microseconds, serial vs session: 128 products 6.54 vs 5.75; 2,877 products 40.67 vs 38.40. Lower is better.">
</div>

**p50 ↓** describes a typical request. **p99 ↓** is the time by which
99% finished in a process. The charts show the median of eight process
results. On 2,877 products a session took **13.65 µs** at p50 and
**38.40 µs** at p99. Both methods peaked at **22.17 MiB** to two decimals.

## When do four threads help?

On **128 products**, a session finished a four-shopper batch in **9.23 µs**
at p50. Parallel took **14.02 µs**. Splitting so little work across
threads cost more than it saved. With **2,877 products** the order
reversed: **56.25 vs 41.73 µs**. Compare within each chart; their scales differ.

<div class="tr-figures">
<img src="assets/benchmark-requests-compact.svg" alt="128 products. Batch p50 in microseconds, serial, session, parallel. Four shoppers: 9.96, 9.23, 14.02. Sixteen: 38.04, 37.25, 26.96. Lower is better.">
<img src="assets/benchmark-requests-expanded.svg" alt="2,877 products. Batch p50 in microseconds, serial, session, parallel. Four shoppers: 57.90, 56.25, 41.73. Sixteen: 229.12, 228.94, 100.06. Lower is better.">
</div>

At **16 shoppers per call**, parallel processed the most shoppers per
second on both catalogs. On 2,877 products that meant **153,293 shoppers/s**
and **22.70 MiB** peak RAM. Only **49.22%** of these calls finished within
100 µs. Choose the batch size for the wait you can afford.

<div class="tr-figures">
<img src="assets/benchmark-requests-rate.svg" alt="Thousands of shoppers per second, batches of 16, serial, session, parallel. 128 products: 414.78, 422.95, 586.28. 2,877 products: 68.16, 68.08, 153.29. Higher is better.">
<img src="assets/benchmark-requests-ram.svg" alt="Peak process RAM in MiB, batches of 16, serial, session, parallel. 128 products: 9.49, 9.50, 9.93. 2,877 products: 22.03, 22.02, 22.70. Lower is better.">
</div>

## Did the recommendations change?

**No.** Each method returned exactly the same product IDs and scores
for a given shopper. We built the buyer graph from even-numbered
shoppers and sent requests from odd-numbered shoppers. Both groups had
purchase histories before August 2011. Only later purchases in August
and September count as validation matches.

| Products | Incoming shoppers | Buyers | Scores per pass | Recall@50 ↑ | NDCG@10 ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1,460 | 586 | 65,345 | 77.95% | 0.3881 |
| 2,877 | 1,569 | 660 | 78,267 | 34.95% | 0.3062 |

**Recall** averages the share of purchases found per buyer. **NDCG**
rewards earlier matches. The timers include shoppers who made no
later catalog purchase; the relevance scores skip them. Compare
methods within a row. The [full-batch study](indexing.md) used
all the shoppers to build its graph and searched for all of them.

## All timings and peak RAM

**µs ↓** for a complete request · **shoppers/s ↑** over timed intervals ·
**peak MiB ↓** and **wall seconds ↓** for the entire worker, including
setup, warm-up, 32 passes and verification. Each cell is the median
of eight processes. [How to read the metrics](metrics.md#speed-and-memory).

{{#include ../design/request-times.md}}

## Reproduce the study

```sh
cargo xtask requests
cargo xtask retail --all-items
cargo xtask requests data/shopping/retail-full
```

Only the second command needs the [optional UCI archive](candidates.md#run-the-larger-catalog).
For another deadline, pass the printed output folder to
`cargo xtask requests --from-run runs/requests.YOUR_RUN --deadline-us 75`.
Or use `--archive 128` or `--archive 2877` to check the published samples.
[Protocol and raw timings](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#warm-requests-from-new-shoppers).

Data: D. Chen (2015), [Online Retail](https://doi.org/10.24432/C5BW33),
UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
