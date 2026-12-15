# Speed up a ranking query

One shopper, 128 products, ten results. The same Rust call took
**14.08 µs before and 8.00 µs after** a change to the CPU scoring loop.
Every product got the same score. Peak RAM rose by **16 KiB**.

<img class="tr-cover" src="assets/rank-projection.webp" width="1200" height="400" alt="An abacus with separate rows of beads, a shopping bag and a coffee cup.">

The change works automatically for packed CPU layers with **16 outputs**.
If you already use one of these models, rebuild the app and load the
same weights. Choosing a different width changes the model itself.
Use validation scores to make that decision.
For the default width of 32, [see the separate row and batch measurements](row-projection.md).

## Try it on a short list

The restaurant recipe has the same hidden width as the shopping model.
Run this from the checkout, using a fresh training directory:

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --release --no-default-features --example rank_session -- runs/dining/best.safetensors
```

For diner `U1004`, check that venue `135106` still comes first. The
[example](rank-session.md#break-a-tie-for-third-place) asks for three
places. The benchmark asks for ten, or all the candidates if fewer.

**What changed?** For one product the network starts with 16 running
totals, one per hidden unit. Each input adds a different amount to each
total. In Rust, the inner step looks like this:

```rust
fn add_input(sums: &mut [f32; 16], value: f32, weights: &[f32; 16]) {
    for (sum, &weight) in sums.iter_mut().zip(weights) {
        *sum += value * weight;
    }
}
```

The [scoring loop](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/54a432c/src/model/row.rs#L63-L116)
now keeps those 16 totals in a local array. The compiler can update
several totals together. Each one still starts at its own bias and
receives products in input order. That matters because changing the
order of float32 additions can change a close ranking.

## Compare the same call

Pick **Retail · Dense**, then switch between **Session** and **Batch**.
Both got faster. These are two builds of each API. To compare the
APIs directly, see the [earlier session study](rank-session.md#compare-one-round).

<div class="tr-response" data-rank-projection role="group" aria-label="Compare CPU builds for a fixed ranking API, dataset, input and round" hidden>
<template><!--
{{#include ../design/rank-projection.json}}
--></template>
</div>

**Before → Fixed 16** in every table. **↓ Lower is better. ↑ Higher
is better.** We used six pairs of fresh processes, alternating which
build ran first. For **Δ**, subtract Before from Fixed 16 in each
round and take the median. Divide that by the Before median for the
percentage. The two displayed medians can come from different rounds.

| Input | Work inside the warm timer |
| --- | --- |
| Dense | Score the fitted numbers, then select and read the best results |
| Rows | Encode parsed values, then do the same work as Dense |
| CSR | Read just the nonzero fitted values, score and select |
| Vectors | Start **after** the changed layers, then score and select |

### Dense and sparse inputs

<div class="tr-figures">
<img src="assets/benchmark-rank-projection-dense.svg" loading="lazy" alt="Dense session ns per query ↓. Retail 14,080.1 to 7,998.6, Web 32,519.3 to 17,054.1 and Restaurants 1,138.4 to 788.6.">
<img src="assets/benchmark-rank-projection-csr.svg" loading="lazy" alt="Sparse session ns per query ↓. Retail 14,062.5 to 8,031.3, Web 32,625.8 to 17,332.7 and Restaurants 1,099.8 to 659.1.">
</div>

For the restaurant session, time fell **40.32%** with sparse inputs
and **17.69%** with parsed rows. The second call also looks up eight
categorical values per venue. Choose the row that matches what your
application already has in memory.

{{#include ../design/rank-projection-time.md}}

All **108 of 108** warm pairs above improved. The
[rule set before the change](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/rank-projection-protocol.md)
required a drop of at least 5% and five faster rounds in at least
15 of the 18 cases, including Retail · Dense · Session. All 18 passed
and stayed within the 1 MiB peak RAM allowance.

### What if you already cached the vectors?

These six controls skip the changed code during the warm timer. Even
here, times moved: **10.50% less** for Retail sessions and **2.19% more**
for restaurant batches. Differences between builds can include effects
outside the scoring loop. We excluded these controls from the decision.

{{#include ../design/rank-projection-controls.md}}

<details>
<summary>Queries per second and the full range of paired changes</summary>

{{#include ../design/rank-projection-rates.md}}

Each rate is the median of six process rates. A query counts once,
regardless of how many candidates it contains.

</details>

## Look at slow calls and memory

Try **Microsoft Web · Dense → Session → p99 → Round 4**. The new
build took **42,125 ns** at p99, up from **39,542 ns**. It had a lower
p99 in the other five rounds. Across the 18 cases that use the changed
layers, p99 fell in **107 of 108** pairs.

<div class="tr-figures">
<img src="assets/benchmark-rank-projection-tail.svg" loading="lazy" alt="Dense session p99 in ns ↓. Retail 16,687.5 to 9,458, Web 38,291.5 to 19,645.5 and Restaurants 2,375 to 1,625.">
<img src="assets/benchmark-rank-projection-ram.svg" loading="lazy" alt="Dense session peak RAM in MiB ↓. Retail 3.188 to 3.203, Web 5.109 to 5.125 and Restaurants 2.508 in both builds.">
</div>

On the main Retail query, paired p99 fell **6.979 µs**. We timed
individual calls in separate processes. Each percentile is the
median of six process percentiles. For restaurant sessions with cached
vectors, **3,806 → 3,094** of 86,016 measured calls per build finished
within one clock tick. We kept all those zero readings.

<details>
<summary>p50, p95 and p99 for every input and API</summary>

{{#include ../design/rank-projection-latency.md}}

</details>

**Peak RAM** covers the entire process through exit, including model
loading, input preparation and result checks. It can rise even when
heap allocations stay the same. Across the 18 cases the median paired
change ranged from **−90,112 to +16,384 bytes**. Select **Peak RAM**
in the viewer for the exact bytes in each round.

<details>
<summary>Wall time and process peak RAM</summary>

{{#include ../design/rank-projection-process.md}}

</details>

<details>
<summary>Model load, session setup and first call</summary>

{{#include ../design/rank-projection-startup.md}}

Batch has no session setup step. The first call starts after setup
and input preparation. It can behave differently from repeated calls:
for restaurant rows the first batch took longer in the new build.

</details>

Both builds kept [the same allocation counts](rank-session.md#what-did-the-session-keep).
The warmed sessions allocated nothing and retained 496, 512 and 600
bytes of buffers for Retail, Web and Restaurants respectively.
In a [later study with categorical inputs](rank-inputs.md), restaurant
sessions kept 448 bytes for the same ten results.

## Replay the results

```sh
cargo xtask rank-projection --archive
```

We reused the [same 284 validation lists](rank-session.md#replay-the-measurements)
and Uniform RankNet models, seed 42. Both builds agreed bit for bit
on **862,096 hidden values**, **53,881 candidate scores** and **2,773
returned positions**. One CPU caller on an Apple M5 Pro, macOS 26.4.1,
Rust 1.100.1. These measurements cover three width-16 rankers on
that machine. [Run the comparison locally](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#cpu-projection-at-width-16).
