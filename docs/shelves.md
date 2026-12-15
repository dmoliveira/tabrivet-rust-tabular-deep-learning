# Find the same products faster

For one shopper, a typical search took **7.83 µs instead of 14.83 µs**.
The index returned exactly the same products in the same order. What
changed was how it picked the best 50.

<img class="tr-cover" src="assets/shelves.webp" width="1200" height="400" alt="Spotlights pick out a teapot and a mug on two shelves of kitchenware.">

```sh
cargo xtask request-speed --archive
```

This replays the measurements offline. If you already use
[`HybridIndex`](indexing.md#one-shopper-at-a-time), the new selection
rule runs automatically.

## Compare a pair

Start with **Session · 1 shopper**. Switch from p50 to **p99** to see
how long 99% of calls took to finish. Then try **Parallel · 4 shoppers**
and **Peak RAM**. Choose a round to see the two processes side by side.

<div class="tr-response" data-adaptive hidden>
<template><!--
{{#include ../design/shelves.json}}
--></template>
</div>

**Session** keeps buffers between requests. **Serial** takes a whole
batch on one thread. **Parallel** splits the batch among four threads.
One call ends when every shopper’s list has been copied.

## Who was in the study?

| Online Retail · validation | Count |
| --- | ---: |
| Products available before August 2011 | 2,877 |
| Incoming shoppers with purchase histories | 1,569 |
| Of those, buyers in August–September | 660 |
| Product scores returned in one pass | 78,267 |
| Passes per process | 32 |

Earlier purchases from **even-numbered shoppers** built a graph
of shared buyers. **Odd-numbered shoppers** sent requests. Each
request searches descriptions and the graph, then [combines the two
lists by rank](hybrid.md). All shoppers count for time. Only buyers
count for relevance: **recall@50 ↑ 34.95%** and **NDCG@10 ↑ 0.3062**
for both versions.

## Why can we skip a shelf?

Imagine you want the best **two** items. Group consecutive product IDs
into shelves of 16. Suppose each shelf’s highest eligible score is:

| Shelf | Product IDs | Best score ↑ | Keep? |
| --- | --- | ---: | --- |
| A | 0–15 | 9 | Yes |
| B | 16–31 | 7 | Yes |
| C | 32–47 | 7 | No |

One product on A beats everything on C. One on B beats or ties
everything on C **and has a smaller ID**. So C cannot place in the
top two. Both winners could still be on A. We check every score of
at least 7 on A and B before picking the final two.

When few products match, the index just keeps a short list of touched
IDs. For a broad match it can reuse the ID lookup table for scores
and apply the shelf rule. It still adds every contribution in the same
order, checks every score and removes excluded products before choosing
winners. The shortcut saves selection work after scoring.

## How long did a call take?

Read each cell as **before → adaptive**. Lower is better throughout.
These are medians of six process results for each version, on an Apple
M5 Pro. p99.9 requires at least 10,000 calls per process; batches of
16 have only 3,138.

<div class="tr-figures">
<img src="assets/benchmark-shelves-p50.svg" alt="Typical time fell in all four cases, including 65.23 to 34.75 microseconds for four shoppers on one thread.">
<img src="assets/benchmark-shelves-p99.svg" alt="p99 fell in all four cases, including 49.73 to 26.00 microseconds for one shopper.">
</div>

{{#include ../design/shelves-time.md}}

**Which batch for a 100 µs deadline?** Four shoppers on one thread
went from 12.373% late to **0.522%** late. Sixteen on four threads
moved more shoppers per second but **27.486%** of calls still ran
late. These are local searches with prepared histories. Waiting to
fill a batch, network time and neural reranking would add to the wait.

## Throughput and peak RAM

<div class="tr-figures">
<img src="assets/benchmark-shelves-rate.svg" alt="Throughput increased in all four cases. Sixteen shoppers on four threads reached 178,832 shoppers per second.">
<img src="assets/benchmark-shelves-ram.svg" alt="Peak RAM stayed near 22 to 23 MiB. Four-shopper batches used more in all six pairs.">
</div>

{{#include ../design/shelves-cost.md}}

**Shoppers/s ↑** uses just the timed calls. **Wall seconds ↓** and
**peak resident memory ↓** include setup, reference products, warm-up,
search, verification and exit. In both four-shopper cases the new
version used more RAM in **all six pairs**.

## Did every round improve?

Subtract before from adaptive **within each round**, then take the
median. Parentheses count strict improvements. The session’s median
paired peak change was **+0.008 MiB**, even though its two separate
medians suggest a small drop. The middle rounds need not be the same.

{{#include ../design/shelves-pairs.md}}

Typical time improved in all 24 pairs, p99 in 23. Each workload had
one excluded warm-up pair, then six pairs with alternating order.
That gives **941,400 measured requests** across 48 timed processes.
The [earlier eight rounds](requests.md) compared different ways to
send requests and are separate from these measurements.

[Protocol, raw durations and reproduction](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#adaptive-hybrid-selection)
· [Selection proof](contributing.md) · Data: D. Chen (2015),
[Online Retail](https://doi.org/10.24432/C5BW33), UCI,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
