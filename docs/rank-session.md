# Serve a shortlist in Rust

Eight restaurants, three places on screen. A ranking session can
score every venue, return the best three and reuse the same memory
for the next diner. Does that make the app faster?

<img class="tr-cover" src="assets/rank-session.webp" width="1200" height="400" alt="Three restaurant cards stand in a reusable wooden holder beside a pile of other choices.">

**It depends on the input.** The warmed session made no heap allocations
in any of our 12 comparisons. It met our speed criteria in **8 of 12**.
On the main test, dense Retail inputs, batch scoring was faster in
five of six rounds. With the same shoppers’ hidden vectors already in
memory, the session was faster in all six.

This comparison used the original CPU loop. In a follow-up we
[sped up both APIs](rank-projection.md#compare-the-same-call) on
the same queries, keeping the model and scores fixed.
For a mean of several models, [share a workspace across three rankers](ensemble-session.md).

## Break a tie for third place

Run these commands from the checkout. Skip training if you already
have the [restaurant model](ranking.md#rank-restaurants-for-new-diners).

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

Look at the first diner, **U1004**. The model sees eight attributes
per candidate. The venue ID stays beside the input so the app can
find it again.

| Place | Input index | Venue | Score ↑ |
| ---: | ---: | ---: | ---: |
| 1 | 7 | 135106 | 0.178037 |
| 2 | 0 | 132954 | 0.120093 |
| 3 | 3 | 135028 | 0.033489 |

Why **135028**? Four venues have identical features and exactly the same
score for the last place. The earlier input wins. Change `rank_session(3)`
to `rank_session(4)` in the [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/rank_session.rs)
and **135032** joins the list. The first three stay in order.

```rust
use tabrivet::{Predictor, Row};

fn serve(model: &Predictor, diners: &[(Vec<String>, Vec<Row<'_>>)]) -> anyhow::Result<()> {
    let mut session = model.rank_session(3)?;
    for (ids, rows) in diners {
        anyhow::ensure!(ids.len() == rows.len());
        for hit in session.rank(rows)? {
            println!("{}: {:.6}", ids[hit.index], hit.score);
        }
    }
    Ok(())
}
```

Give each CPU caller one session. Filter unavailable venues **before**
scoring. The returned slice borrows the session. Copy one `RankedRow`
to keep a result, or call `.to_vec()` to keep the list. The latter
allocates. Use [batch prediction](predict.md#use-the-rust-api) when
you need all scores in input order or parallel scoring.

## Compare one round

Start with **Retail · Dense** and **Warm query**. In round 1 the session
took **1,241.4 ns more** per shopper. In round 2 it took **58.3 ns less**.
Now switch to **Retail · Vectors**. Does any round favor Batch?

<div class="tr-response" data-rank-session role="group" aria-label="Compare batch scoring and a ranking session on twelve inputs across six rounds" hidden>
<template><!--
{{#include ../design/rank-session.json}}
--></template>
</div>

The benchmark asks for **ten** results, or the entire list if shorter.
Both paths score every candidate. Batch collects the scores and calls
`ranking::top_k`. Session keeps just the best ten as it goes. The
timers include reading the selected positions and scores.

| Input ready in memory | Session call | Work inside the timer |
| --- | --- | --- |
| Dense | `rank_transformed` | Score fitted float32 rows and select |
| Rows | `rank` | Apply fitted preprocessing, score and select |
| CSR | `rank_sparse` | Score fitted sparse rows directly and select |
| Vectors | `rank_embeddings` | Apply the output layer and select |

**Vectors** are the 16 hidden values per candidate from this exact model.
Keep the model’s `content_sha256` with them. Recompute them when inputs
or model change. Normalizing them for cosine search changes their scores.
The vector timer excludes creating, storing and fetching the cache.
[See the SDK calls and limits](ranking.md#serve-one-list-at-a-time).

## Where did reuse help?

**Batch → Session** in each table. **↓ Lower is better. ↑ Higher is better.**
Warm time divides one loop’s elapsed time by the number of complete
queries. The two numbers are medians of six processes each. For **Δ**,
subtract batch from session within each round, then take the median.
The percentage divides that change by the batch median.

<div class="tr-figures">
<img src="assets/benchmark-rank-session-dense.svg" loading="lazy" alt="Dense inputs, warm ns per query ↓. Retail: 14,211.9 batch and 14,291.3 session. Microsoft Web: 33,830.1 and 32,863.3. Restaurants: 1,233.7 and 1,160.6.">
<img src="assets/benchmark-rank-session-vectors.svg" loading="lazy" alt="Cached vectors, warm ns per query ↓. Retail: 1,179.6 batch and 750.1 session. Microsoft Web: 2,427.0 and 1,076.8. Restaurants: 218.8 and 73.5.">
</div>

Each chart starts at zero. The scales differ. Compare the two bars
**within** a group to isolate the change of API.

{{#include ../design/rank-session-time.md}}

Our [rule for recommending the session for speed](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/rank-session-protocol.md)
requires at least five faster rounds, a paired time reduction of at least
2%, a p99 increase of at most 5% and a peak RAM increase of at most 1 MiB.
Retail CSR improved a little, but only in four rounds. For raw Retail
rows the session was slower in **every** round.

<details>
<summary>Queries per second and the smallest and largest paired changes</summary>

{{#include ../design/rank-session-rates.md}}

Each query counts once, regardless of length. Throughput is the median
of six rates. A higher number means more complete lists per second.

</details>

## Check slow calls and RAM

On Retail dense inputs, the session used **0.086 MiB less** peak RAM
by the paired measure. Its paired p99 rose by **4.521 µs**. Saving
memory did not protect the slowest calls.

<div class="tr-figures">
<img src="assets/benchmark-rank-session-tail.svg" loading="lazy" alt="Dense inputs, p99 ns ↓. Retail rose from 18,145.5 to 22,312.5. Microsoft Web fell from 39,625 to 38,958.5.">
<img src="assets/benchmark-rank-session-ram.svg" loading="lazy" alt="Dense inputs, process peak RAM in MiB ↓. Retail: 3.281 to 3.203. Microsoft Web: 5.219 to 5.117. Restaurants: 2.828 to 2.531.">
</div>

**p99** is the time by which at least 99% of calls finished in one
process. We timed each call in separate processes and took the median
of each percentile. For restaurant vectors, **2,853 of 86,016** session
calls started and finished within one clock tick. We kept those zero
readings. They do not mean the work took no time.

{{#include ../design/rank-session-latency.md}}

**Peak RAM** covers the entire process through exit, including the model,
input preparation and output checks. **Wall time** covers the same span.
We use the warm-loop processes here so recording individual calls
cannot inflate the peak. Select **Peak RAM** above for exact bytes.

{{#include ../design/rank-session-process.md}}

<details>
<summary>Model load, session setup and the first query</summary>

{{#include ../design/rank-session-startup.md}}

Load uses microseconds. Setup and first query use nanoseconds.
Both paths load the same model. Only the session has a setup step.
The first call excludes preparation and setup.

</details>

## What did the session keep?

For **28 diners**, batch scoring from Rows allocated **53,320 bytes**
in total and freed them as it went. The warmed session reused **600
bytes** of buffers. The first number measures traffic through the
allocator. The second measures the space kept for the next call.

{{#include ../design/rank-session-allocations.md}}

We counted one warmed pass in a separate program. `buffer_bytes()` counts
the input, hidden values, selection and result buffers. It excludes
model weights, caller inputs, stack and allocator overhead. The example
above keeps three results. It used **376 bytes** in this study and uses
**224 bytes** after [removing the categorical buffer](rank-inputs.md).

## Replay the measurements

```sh
cargo xtask rank-session --archive
```

We reused [Uniform RankNet, seed 42](rank-weighting.md#what-went-into-each-list),
on the first complete validation queries in file order. Even queries
with no positive grades count here. The scores and selected positions
matched the original validation predictions for all four inputs.

| Dataset | Queries per pass | Candidates | Fitted columns | Passes per process |
| --- | ---: | ---: | ---: | ---: |
| [Online Retail](retail.md) | 128 | 16,384 | 12 | 32 |
| [Microsoft Web](msweb.md) | 128 | 37,259 | 16 | 32 |
| [Restaurants](dining.md) | 28 | 238 | 38 | 512 |

One CPU caller on an Apple M5 Pro, macOS 26.4.1, Rust 1.100.1.
Each timer excluded one warm-up process per side, then alternated
which side ran first. We measured **2,162,688 queries** across both
timers. No network or request queue was involved.
[Reproduce with fresh processes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#cpu-ranking-sessions).
