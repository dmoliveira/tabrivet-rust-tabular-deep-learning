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
