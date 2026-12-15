# Score one row or a batch

How many growth rings does a shell have? The first two predictions are
**9.781 and 9.372**. We changed how the CPU does the arithmetic and got
the same answers. On one encoded Abalone row, warm scoring time fell
from **386.5 to 347.6 nanoseconds**.

<img class="tr-cover" src="assets/row-projection.webp" width="1200" height="400" alt="Threads from an abalone shell run side by side through a loom.">

All 24 dense and sparse workloads ran faster on average. **Check the
slow calls too.** Six had a p99 increase above 5%, including the same
Abalone model with up to 64 rows per request.

## Predict two ring counts

Run these commands from the repository using a fresh output directory:

```sh
cargo tabrivet train examples/abalone/regression.yaml --run runs/shells
cargo run --locked --release --no-default-features --example score_rows -- runs/shells/best.safetensors
```

The [Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/score_rows.rs)
reads a trained model and supplies the first two validation rows. Each
row has seven measurements and a category. The observed counts **9**
and **8** are left out. Try changing the last measurement, shell weight,
in the first row and running the second command again.

```rust
let dense = model.transform_batch(&rows)?;
let sparse = model.transform_sparse(&rows, 1024)?; // 1 KiB budget
let vectors = model.embed_transformed(&dense)?;

let scores = model.predict_transformed(&dense)?;
assert_eq!(scores, model.predict_sparse(&sparse)?);
assert_eq!(scores, model.predict_embeddings(&vectors)?);
```

| Already available | What the native CPU call does | Two-row payload |
| --- | --- | ---: |
| Dense | Read all 19 channels per row, skipping zero products | 152 bytes |
| CSR · compressed sparse rows | Read just the nonzero values and their column numbers | 152 bytes |
| Vectors | Read 32 hidden values per row and run the output layer | 256 bytes |

CSR ties dense here: 16 pairs of four-byte indices and four-byte
values, plus three eight-byte row offsets on this machine. These
sizes exclude spare capacity. [Sparse inputs](sparse-inputs.md) can
save space when more cells are zero. Cache [hidden vectors](embedding-reuse.md)
only when you can reuse them with the same model and inputs.

## Compare request and row rates

Start with **Abalone · Scalar → Dense → 1 row**. Switch the measure
to **Row rate**, then change to **Up to 64**. In the new build the rate
rose from **2.88 to 5.21 million rows/s**. A caller waiting for a
single prediction would see a longer call if it submitted a whole batch.

<div class="tr-response" data-row-projection role="group" aria-label="Compare two CPU builds by model, input, batch size, measure and round" hidden>
<template><!--
{{#include ../design/row-projection.json}}
--></template>
</div>

One pass over Abalone takes 453 individual requests or **eight**
batches: seven of 64 rows and a final five. The row rate counts all
453 rows. Multiplying the batch rate by 64 would overstate throughput.

**Before → Fixed 32** compares two builds using the same model, input
and API. **↓ Lower is better. ↑ Higher is better.** Each side shows the
median of six fresh processes. For **Δ**, subtract Before from Fixed 32
in each round, then take the median. Divide by the Before median for
the percentage. The two side medians can come from different rounds.

<div class="tr-figures">
<img src="assets/benchmark-row-projection-dense.svg" loading="lazy" alt="Warm ns per dense row ↓. Abalone Scalar 386.5 to 347.6; Bank Scalar 381.6 to 339.5. All six models improved.">
<img src="assets/benchmark-row-projection-csr.svg" loading="lazy" alt="Warm ns per sparse row ↓. Abalone Scalar 302.6 to 256.2; Bank Scalar 359.0 to 302.3. All six models improved.">
</div>

**Scalar** standardizes each measurement. **Ramp 9** replaces one
measurement with [nine fitted channels](piecewise.md). These are
different trained models. Compare builds within a row. Use the
[held-out scores](piecewise.md#compare-equal-widths) to choose an encoding.
For unencoded rows, [compare three networks sharing the same inputs](ensemble-inputs.md).

<details>
<summary>Warm time per request · all 24 dense and sparse cases</summary>

{{#include ../design/row-projection-time.md}}

</details>

<details>
<summary>Requests and rows per second · range of paired changes</summary>

{{#include ../design/row-projection-rates.md}}

The range shows the smallest and largest of the six paired warm time
changes, in nanoseconds per request.

</details>

## Check the slow calls

**p99** is the time by which 99% of requests finished. Try **Airfoil ·
Ramp 9 → CSR → Up to 64**. Warm time fell **15.01%**, yet paired p99
rose **9.292 µs**. Only one round had a lower p99. A faster average
doesn't guarantee meeting a deadline more often.

<div class="tr-figures">
<img src="assets/benchmark-row-projection-tail.svg" loading="lazy" alt="Single dense row p99 in ns ↓. Abalone Scalar fell from 459 to 417. Airfoil Ramp 9 rose from 500 to 563.">
<img src="assets/benchmark-row-projection-ram.svg" loading="lazy" alt="Single dense row process peak in MiB ↓. Abalone Scalar 2.656 to 2.648; Bank Ramp 9 5.594 to 5.609.">
</div>

Here is every paired p99 increase above 5%: **six** dense or sparse
cases and **one** cached-vector control. The control skips the new
loop. Timing variation can also come from elsewhere in a build or
from the machine.

{{#include ../design/row-projection-flags.md}}

<details>
<summary>p50, p95 and p99 for every workload</summary>

{{#include ../design/row-projection-latency.md}}

We timed individual requests in separate processes. Each percentile
is the median of six nearest-rank percentiles. Some very short calls
finished within one clock tick. We kept these readings as zero.

</details>

**Peak RAM** covers each process through exit. For dense Abalone
Scalar, one row at a time, the paired median change was **zero bytes**.
Across all dense and sparse workloads the paired change ranged from
**−40 to +32 KiB**. Select **Peak RAM** to see the exact bytes by round.

<details>
<summary>Wall time and peak RAM</summary>

{{#include ../design/row-projection-process.md}}

</details>

<details>
<summary>Load time and the first request</summary>

{{#include ../design/row-projection-startup.md}}

The first request starts after preparing the inputs. The wall clock
includes preparation, even when that means computing all the hidden vectors.

</details>

<details>
<summary>Heap allocations and calls below clock resolution</summary>

Both builds allocated and freed the same number of bytes in one
complete warmed pass, with zero resizes. On dense Abalone Scalar,
batching cut allocations from 1,812 to 32 per pass. The last column
counts zero readings across all six measured latency processes per build.

{{#include ../design/row-projection-heap.md}}

</details>

## How the loop works

The default network has **32 hidden units**. Start each running total
at its bias. For each nonzero input, multiply it by its 32 weights and
add the products to their respective totals. The compiler can update
several independent totals together when the array size is known.
Each total still receives the same products in the same order.

This runs automatically in the packed CPU path for layers with 32
outputs. Rebuild the application and reuse your weights. The
[16-output ranking study](rank-projection.md) used the same idea.
Other widths keep the general loop.

**What if you start from hidden vectors?** On Abalone Scalar, one
cached vector took **30.8 → 34.2 ns**, a paired increase of **8.84%**.
We excluded these controls from the decision because they skip both
the input and residual projections.

<details>
<summary>Warm time for all twelve cached-vector controls</summary>

{{#include ../design/row-projection-controls.md}}

</details>

## Replay the comparison

```sh
cargo xtask row-projection --archive
```

We reused the six seed-42 models from the [numeric comparison](piecewise.md)
and every validation row: 307 Airfoil readings, 453 shells and 8,238
bank contacts per encoding. The two builds matched on **17,996 predictions**
and **575,872 hidden values**. All 144 paired warm times improved.
The [advance criteria](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/row-projection-protocol.md)
required a p99 check on the primary one-row Abalone request. It fell
**42 ns**. All 24 cases passed the speed and memory checks.

One caller, Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, native release
build without training. The warm loop includes scoring and dropping
the results. It excludes loading, feature extraction and CSV parsing.
[Reproduce both builds and clocks](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#cpu-projection-at-width-32).
