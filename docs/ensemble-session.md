# Serve three rankers with one workspace

Your app has three models, a list of restaurants and room for three
suggestions. Can you throw away each model’s less promising venues
before averaging the scores?

<img class="tr-cover" src="assets/ensemble-session.webp" width="1200" height="400" alt="Three birds at a bistro counter share a wooden stand holding three menu cards.">

**Keep every candidate until all models have scored it.** Consider a
smaller example with two models and room for just one result:

| Venue | Model A | Model B | Mean score ↑ |
| --- | ---: | ---: | ---: |
| Soup bar | 4 | 0 | 2 |
| Salad bar | 0 | 4 | 2 |
| Café | 3 | 3 | **3** |

Neither model chose the café first. If we kept only the two individual
winners, we would lose the best combined result. Instead, the session
finishes scoring **one venue at a time**. Once a venue has a mean score,
the session can safely decide whether it belongs in the shortlist.

**Use a session for repeated shortlists.** With three models and ten
places, it met our speed rule on eight of nine inputs. The exception
was raw Microsoft Web rows: the median call took less time, but
the 99th percentile rose. Use batch prediction when you need every score
in input order.

## Try it with three models

Use [the restaurant recipe](ensemble.md#rank-the-mean-score) to fit
three RankNet models on the same 610 training rows. Skip the first
command if you already have the fits.

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml --grid examples/ensemble.yaml --run runs/venues
cargo run --locked --no-default-features --example ensemble_session -- runs/venues/trial-001
```

The [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/ensemble_session.rs)
loads the models once, then treats 28 diners as separate requests.
Find `U1023`. Venue `132733` moves from fourth at seed 42 to first
under the mean. [Switch between the three models](rank-ensemble.md#follow-a-restaurant)
to see why.

```rust
use tabrivet::{Ensemble, Row};

fn serve(models: &Ensemble, queries: &[Vec<Row<'_>>]) -> anyhow::Result<()> {
    let mut session = models.rank_session(3)?;
    for candidates in queries {
        for hit in session.rank(candidates)? {
            println!("Row {} · mean score {:.6}", hit.index, hit.score);
        }
    }
    Ok(())
}
```

Keep one session per caller. `hit.index` is the zero-based position in
the current input. Ties go to the earlier row. The result borrows the
session. Copy a hit to keep it, or use `.to_vec()` to keep a whole list.
[See the input limits and fitted layouts](ensemble.md#serve-one-diner-at-a-time).

## Compare one request

For the benchmark we ask for **ten** results per query. Both APIs
start with the same three models in memory. Both add scores in seed
order **42, 7, 123** and divide by three in `f64`.

| Input ready in memory | Batch, followed by `ranking::top_k` | Session |
| --- | --- | --- |
| Rows: raw numbers or category strings | `predict_mixed_batch` | `rank` |
| Dense: fitted `f32` rows | `predict_transformed` | `rank_transformed` |
| CSR: the same values with zeros omitted | `predict_sparse` | `rank_sparse` |

The **Rows** timer includes preprocessing. Dense and CSR start after it.
Batch produces every score in input order. Session keeps a running
top ten and returns a best-first slice. For shorter lists both return
all candidates.

<div class="tr-response" data-ensemble-session role="group" aria-label="Compare two ways to serve three resident rankers, one round at a time" hidden>
<template><!--
{{#include ../design/ensemble-session.json}}
--></template>
</div>

Start with **Retail · Rows**. Warm time fell from **60.61 to 56.33 µs**
per query. Switch **Measure** to **Peak RAM** to see exact bytes.
Choose a round to see which API ran first. The two bars share a zero
baseline and a scale across rounds for the selected input and measure.

Now choose **Microsoft Web · Rows** and **p99**. The session finished
sooner in round 2 but took **677,291 ns** in round 4, compared with
**191,750 ns** for batch. The paired p99 increase across six rounds
was **47,458 ns (+19.28%)**. Both fitted Web inputs passed the speed
rule. If you start with raw rows, include the cost of preparing them
before deciding which path to use.

## Which inputs did we use?

We used the first complete validation queries in file order from
[the original ranking study](rank-weighting.md). Every candidate
counts, even for the 70 queries with no positive grade.

| Dataset · fitted rule | Queries | Candidates | Per query | Fitted columns | Passes per process |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Retail](retail.md) · Swap | 128 | 16,384 | 128 | 12 | 32 |
| [Microsoft Web](msweb.md) · Uniform | 128 | 37,259 | 273–293 | 16 | 32 |
| [Restaurants](dining.md) · Uniform | 28 | 238 | 3–18 | 38 | 512 |

For 17 diners the entire list fits in ten places. For three others
a tie crosses the cutoff. For example, `U1027` has two venues scoring
**0.5754708647727966**. `135052` at input index 7 takes tenth place.
`135066` at index 9 comes eleventh. [Try this diner](rank-ensemble.md#follow-a-restaurant)
with **Mean score** and **Top 10**.

## When is a session faster?

The session took less warm time in **52 of 54** pairs. For Restaurants
with sparse inputs, the paired reduction was **18.51%**, the largest
of the nine. The primary comparison, Retail with raw rows, improved
**6.19%** and won five of six rounds.

**Batch → Session** throughout. Time and RAM: **↓ lower is better**.
Queries per second: **↑ higher is better**. The first two numbers are
medians of six processes per API. To get **paired Δ**, subtract batch
from session within each round, then take the median. The percentage
divides that change by the batch median.

<div class="tr-figures">
<img src="assets/benchmark-ensemble-session-rows.svg" loading="lazy" alt="Warm microseconds per query ↓ including preprocessing, batch and session. Exact times in nanoseconds below.">
<img src="assets/benchmark-ensemble-session-csr.svg" loading="lazy" alt="Warm microseconds per query ↓ for fitted sparse rows, batch and session. Exact times below.">
</div>

{{#include ../design/ensemble-session-time.md}}

Our [speed rule](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/1608408/benchmarks/ensemble-session-protocol.md)
requires at least five faster rounds and a paired drop of at least
2% of the batch median. The paired p99 increase must stay within 5%
of the batch p99 median, and the paired peak RAM increase within 1 MiB.
Every measured pair needs both memory readings.

<details>
<summary>Queries per second and the range of paired changes</summary>

{{#include ../design/ensemble-session-rates.md}}

Each rate counts complete queries regardless of their length.
We calculate the rate in each process before taking the median.

</details>

## Slow calls and peak memory

<div class="tr-figures">
<img src="assets/benchmark-ensemble-session-tail.svg" loading="lazy" alt="Raw rows, p99 query time in microseconds ↓. The latency table includes p50, p95 and p99 for each input.">
<img src="assets/benchmark-ensemble-session-ram.svg" loading="lazy" alt="Raw rows, median process peak RAM in MiB ↓ through exit. Exact byte counts are available in the round selector.">
</div>

**p99** is the time by which at least 99% of calls finished in one
process. We timed individual queries in separate processes and took
the median of each percentile. For **Retail · CSR**, the session’s
median p99 is higher even though its paired change is negative.
Subtracting two medians can give a different answer from taking
the median of six differences.

{{#include ../design/ensemble-session-latency.md}}

**Wall time** includes startup, model loading, input preparation,
answer checks, all passes and shutdown. **Peak RAM** measures the
whole process through exit. We use the warm-loop processes so the
latency recorder does not affect these peaks. One MiB is 1,048,576 bytes.
The session used less peak RAM in all 54 pairs. The savings ranged
from **32 to 592 KiB** across individual pairs.

{{#include ../design/ensemble-session-process.md}}

<details>
<summary>Loading all three models, session setup and the first call</summary>

{{#include ../design/ensemble-session-startup.md}}

The first query starts after input preparation and setup. Only the
session has a separate setup step.

</details>

## How much memory stays in the session?

**512 bytes** for Retail and **528 bytes** for Web and Restaurants
at `k=10` on this 64-bit machine. None of the nine warmed session
passes allocated, resized or freed a heap buffer. For comparison,
batch allocated **2,637,824 bytes** over 128 raw Retail requests.
That is **20,608 bytes per query** on average.

{{#include ../design/ensemble-session-allocations.md}}

Each allocator probe counts one warmed pass over the indicated number
of queries. **Bytes allocated** adds up traffic over the pass, including
space that the program freed and reused. **Session buffers** counts
capacity kept for the next query: the numeric channels, active category
indices, two hidden vectors, two extra model references, the selection
heap and the returned rows. It excludes the models, caller inputs, stack
and allocator overhead.

## Replay the comparison

We used one CPU caller on an Apple M5 Pro with macOS 26.4.1 and
Rust 1.100.1. The first complete run included 252 timing processes,
of which 36 were warm-ups, plus nine separate allocator probes.
The two clocks together measured **1,622,016** calls.

```sh
cargo xtask ensemble-session --archive
cargo xtask ensemble-session --archive --json
```

Replay reconstructs the means from the original three prediction
columns, sorts every list and checks the top ten and the full order.
It needs neither a model download nor a new fit.

The [benchmark notes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#ranking-ensemble-sessions)
explain how to collect a fresh run. For a different question, see
[whether three models improved test rankings](rank-ensemble.md).

**Sources:** D. Chen, [Online Retail](https://doi.org/10.24432/C5BW33);
J. Breese, D. Heckerman and C. Kadie, [Anonymous Microsoft Web Data](https://doi.org/10.24432/C5VS3Q);
R. Medelln and J. Serna, [Restaurant & consumer data](https://doi.org/10.24432/C5DP41).
UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We grouped validation candidates, transformed their features and scored them.
