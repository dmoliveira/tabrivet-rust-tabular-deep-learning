# Skip inactive categories

A website has 294 known areas, but each candidate belongs to only one.
Why scan a long string of zeros to find it? On Microsoft Web, going
straight to that area's weights cut warm ranking time from **76.59 to
42.44 µs per list**. Every score and position matched.

<img class="tr-cover" src="assets/rank-inputs.webp" width="1200" height="400" alt="A kestrel picks a red card from one of three open drawers among many empty slots.">

This works automatically in [`RankSession::rank`](ranking.md#serve-one-list-at-a-time).
Rebuild the app and load the same CPU model. The session now holds
**1,184 fewer bytes** for this model. Peak RAM for the whole process
went **up** by a paired **400 KiB**.

## Try two restaurant models

The [first recipe](rank-session.md#break-a-tie-for-third-place) uses
eight attributes of a diner and a restaurant. The second adds the venue
ID. Run both from the checkout in fresh directories:

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo tabrivet train examples/restaurants/venue.yaml --run runs/venues
cargo run --release --no-default-features --example rank_session -- runs/dining/best.safetensors
cargo run --release --no-default-features --example rank_session -- runs/venues/best.safetensors
```

Look at the first and last lines of each [Rust example run](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/rank_session.rs).
On a 64-bit Mac, asking for **three** results gave:

| Recipe | Fitted channels | First venue for `U1004` | Session buffers ↓ |
| --- | ---: | --- | ---: |
| Base · `ranking.yaml` | 38 | `135106` | 224 bytes |
| Key · `venue.yaml` | 169 | `132955` | 224 bytes |

The wider model has more **weights**, but both models have zero numeric
channels. Each session keeps two hidden vectors and space to select and
return three hits. The rankings differ because the models learned from
different features. To measure speed below, we compare **each model
with itself**, using the same candidates in the same order.

### What happens to an unfamiliar venue?

Find `U1066,135011` in the [validation CSV](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/restaurants/validation.csv#L147).
This venue never appears in training. Of the 131 venue channels
(129 known IDs, missing and rare), **none** is active. The other
eight attributes still count. A blank field, by contrast, activates
the missing channel.

For mixed inputs the CPU starts with the bias, adds numeric values and
missing flags, then adds one weight column per active category in schema
order. It applies the activation only after the last addition. Keeping
that order preserves float32 rounding, including near the cutoff.

## Compare the same model

Start with **Microsoft Web · Key → rank**. Switch to **Peak RAM**,
then compare rounds 3 and 6. The new build used **1.125 MiB less** in
one and **1.125 MiB more** in the other. The session buffers saved the
same number of bytes both times.

<div class="tr-response" data-rank-inputs role="group" aria-label="Compare CPU ranking builds for the same model, API and round" hidden>
<template><!--
{{#include ../design/rank-inputs.json}}
--></template>
</div>

**Before → Direct** throughout. **↓ Lower is better. ↑ Higher is better.**
`rank` takes parsed rows and includes fitted preprocessing. `rank_sparse`
starts with a [precomputed sparse matrix](predict.md#score-sparse-inputs-on-cpu).
Both select the best ten, or all candidates on shorter lists, and read
every returned index and score.

**Base** uses the [original inputs](rank-weighting.md#what-went-into-each-list).
**Key** adds the product, website area or venue ID. A query ID is never
a feature. This experiment measures the cost of wider inputs. Use a
separate [quality comparison](dining.md) to choose features.

<div class="tr-figures">
<img src="assets/benchmark-rank-inputs-time.svg" loading="lazy" alt="Key, warm µs per query ↓. Retail 21.41 to 16.38, Microsoft Web 76.59 to 42.44, Restaurants 3.05 to 2.72.">
<img src="assets/benchmark-rank-inputs-tail.svg" loading="lazy" alt="Key, p99 µs ↓. Retail 32.90 to 33.27, Microsoft Web 103.25 to 64.98, Restaurants 13.98 to 9.88.">
</div>

### Where did the change help?

The four calls below look up categories. All four had a lower paired
warm time. **Three** cleared the [speed rule](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/rank-inputs-protocol.md#adoption):
at least 5% faster with wins in at least five of six rounds.
The original restaurant model missed both thresholds.

{{#include ../design/rank-inputs-time.md}}

**How to read Δ.** Subtract Before from Direct in each round, then take
the median of those six changes. Divide by the Before median for the
percentage. The two displayed medians can come from different rounds.
For example, Retail Key p99 went up by 375 ns comparing the two medians,
but it fell in four rounds and the paired change was **−3,708.5 ns**.

### What if the rows are already sparse?

The six `rank_sparse` calls skip category lookup. The other two controls
use only numbers. Their paired warm times moved between **−4.25% and
+0.33%**. If you already have fitted sparse rows for this model, keep
them: the Web Key call took **20.78 µs** with them. Building that matrix
is outside the warm timer.

{{#include ../design/rank-inputs-controls.md}}

<details>
<summary>Queries per second and the range of all six paired changes</summary>

{{#include ../design/rank-inputs-rates.md}}

</details>

**Slow calls.** The p99 is the time by which 99% of queries finished
in one process. Microsoft Web Key `rank` improved in every round.
Four controls had a paired p99 increase over 5%: Retail Base `rank`
(11.53%), Retail Key `rank_sparse` (5.28%), and Restaurants `rank_sparse`
with Base (24.24%) and Key (5.01%).

<details>
<summary>Typical and slow calls: p50, p95 and p99</summary>

{{#include ../design/rank-inputs-latency.md}}

</details>

## Count buffers and peak RAM separately

For Microsoft Web Key, `profile.inputs()` gives 312 channels.
`profile.numeric_width()` gives 16, including missing flags.
The difference is 296 categorical slots. At four bytes per float,
that's **296 × 4 = 1,184 bytes** saved per session. You can check the
actual retained capacity with `session.buffer_bytes()`.

<div class="tr-figures">
<img src="assets/benchmark-rank-inputs-buffers.svg" loading="lazy" alt="Key, retained bytes per session ↓. Retail 1,016 to 496, Microsoft Web 1,696 to 512, Restaurants 1,124 to 448.">
<img src="assets/benchmark-rank-inputs-ram.svg" loading="lazy" alt="Key, process peak RAM in MiB ↓. Retail 5.172 to 5.180, Microsoft Web 10.648 to 11.055, Restaurants 3.070 to 3.133.">
</div>

{{#include ../design/rank-inputs-buffers.md}}

The table uses **ten** results per session. Either API can reuse the
same session. All 24 probes saw zero allocations, resizes or frees
during warmed session calls. The caller still owns the candidate rows.
The [batch size limits](predict.md#use-the-rust-api) still use the full
fitted width for parsed rows.

Process peak RAM includes model loading, input preparation and result
checks through exit. Only **9 of 24** pairs with categorical lookups
used less peak RAM. Process wall time fell in **19 of 24**.

<details>
<summary>Wall time and peak resident memory</summary>

{{#include ../design/rank-inputs-process.md}}

</details>

<details>
<summary>Loading the model, setting up the session and serving the first query</summary>

{{#include ../design/rank-inputs-startup.md}}

</details>

## Replay the measurements

```sh
cargo xtask rank-inputs --archive
cargo xtask rank-inputs --archive --json > ranking.json
```

We used the first 128 complete validation lists from Retail and Web,
plus all 28 restaurant lists. Both builds matched an independent
calculation on **107,762 scores** and **5,546 returned positions** across
six models. The two clocks ran in separate processes, with six alternating
pairs per clock after warm-up. One CPU caller, Apple M5 Pro, macOS 26.4.1,
Rust 1.100.1. [Rebuild the fixtures and time both versions](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#cpu-ranking-with-categorical-inputs).
