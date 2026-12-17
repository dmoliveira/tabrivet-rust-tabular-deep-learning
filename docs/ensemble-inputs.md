# Share one input across three models

Three networks need the same facts about a bank contact. They can look
up the job, encode age and check for missing values **once**. On Bank
Marketing, a request with up to 64 contacts took **66.30 → 52.24 µs**.
All three networks still ran. Their mean probabilities matched exactly.

<img class="tr-cover" src="assets/ensemble-inputs.webp" width="1200" height="400" alt="An egret stands where one stream branches to power three waterwheels.">

This happens automatically when you pass raw rows to a Rust
[`Ensemble`](ensemble.md#use-your-own-models). If you're deciding
whether to train several models, start with [what averaging does to
prediction errors](ensemble.md#did-the-mean-pass).

## Score two bank contacts

Run these commands in the repository. Pick a fresh directory for training.

```sh
cargo tabrivet tune examples/bank/ramp9.yaml --grid examples/ensemble.yaml --run runs/bank-mean
cargo run --locked --release --no-default-features --example bank_mean -- runs/bank-mean
```

The [Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/bank_mean.rs)
loads seeds **42, 7 and 123** and supplies the first two validation
contacts. For the first, the three estimates are **3.06%, 4.37% and
5.12%**. The program prints their mean probability of class 1, a
recorded subscription.

```text
3 fits · 68 channels
Row 1: P(subscribed) = 0.041809
Row 2: P(subscribed) = 0.051507
```

**Keep the two column orders separate.** In this [YAML recipe](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/bank/ramp9.yaml),
the numbers are calls already made in this campaign, earlier contacts
and age. The strings follow `schema.categorical`. `"unknown"` is a
value in this dataset. Pass `None` for a missing field.

```rust
use tabrivet::{Ensemble, Prediction, Row};

fn first_contact(models: &Ensemble) -> anyhow::Result<Vec<Prediction>> {
    let numbers = [3., 1., 42.].map(Some);
    let categories = [
        "self-employed", "married", "university.degree", "unknown",
        "no", "no", "cellular", "failure",
    ].map(Some);
    models.predict_mixed_batch(&[Row::new(&numbers, &categories)])
}
```

The fitted profile converts these 11 fields into 68 numbers, including
[nine channels for age](piecewise.md). The experiment measures the
cost of serving this recipe. See [later calls](bank.md) to understand
why its probabilities may need checking over time.

## Compare the same request

Start with **Bank · Ramp 9 → Raw → Up to 64**. Select **Row rate**:
the new build processed **1,222,543 rows/s**, up from **963,176**.
Now switch to **1 row**. You get each answer sooner, but process fewer
rows per second. With **Solo** you run just one network and get a
different prediction.

<div class="tr-response" data-ensemble-inputs role="group" aria-label="Compare two ensemble builds by model, input, rows per request, measure and round" hidden>
<template><!--
{{#include ../design/ensemble-inputs.json}}
--></template>
</div>

| Input | Networks | What the warm clock includes |
| --- | ---: | --- |
| Raw | 3 | Validate and encode numbers or mixed rows, score and average |
| Dense | 3 | Score and average an already encoded matrix |
| Solo | 1 | Validate, encode and score with seed 42 |

**Before** encoded each raw request three times. **Shared** encodes it
once. Compare the two builds within a row. **Scalar** and **Ramp 9**
are separately trained recipes. The dense and single-model controls
had no repeated conversion to remove.

**↓ Lower is better. ↑ Higher is better.** Each bar shows the median of
six processes unless you pick a round. For the paired change, subtract
Before from Shared in each round, then take the median. Divide by the
Before median for the percentage. This gives **−21.59%** on the Bank
batch. The two displayed medians can come from different rounds.

<div class="tr-figures">
<img src="assets/benchmark-ensemble-inputs-one.svg" loading="lazy" alt="Warm time for one raw row in ns ↓. Bank Ramp 9 fell from 1,127.6 to 903.5. Airfoil Scalar fell from 960.3 to 948.2.">
<img src="assets/benchmark-ensemble-inputs-batch.svg" loading="lazy" alt="Warm time for up to 64 raw rows in µs ↓. Bank Ramp 9 fell from 66.30 to 52.24. Abalone Ramp 9 fell from 40.80 to 36.38.">
</div>

<details>
<summary>Warm time for all twelve raw workloads</summary>

{{#include ../design/ensemble-inputs-time.md}}

</details>

<details>
<summary>Requests and rows per second, including short batches</summary>

One pass over Bank takes 128 requests of 64 rows and one of 46. The
rate counts **8,238** actual rows. The range shows the smallest and
largest paired change in warm nanoseconds per request.

{{#include ../design/ensemble-inputs-rates.md}}

</details>

## Check the slow calls

**p99** is the time by which 99% of requests finished. On the Bank
batch it fell from **114.60 to 79.46 µs**. Try **Abalone · Scalar →
Raw → Up to 64**. Average time improved in every round, yet p99 got
worse in five of six. If you have a deadline, check both.

<div class="tr-figures">
<img src="assets/benchmark-ensemble-inputs-tail.svg" loading="lazy" alt="Batch p99 in µs ↓. Abalone Scalar rose from 82.75 to 89.77. Bank Ramp 9 fell from 114.60 to 79.46.">
<img src="assets/benchmark-ensemble-inputs-ram.svg" loading="lazy" alt="Batch process peak in MiB ↓. Bank Ramp 9 fell from 7.508 to 7.430. Airfoil Scalar rose from 2.641 to 2.648.">
</div>

Here is every paired p99 increase above 5%. Two occurred with just
one model. Timing also varies on code paths that skip sharing.

{{#include ../design/ensemble-inputs-flags.md}}

<details>
<summary>p50, p95 and p99 for every workload</summary>

We timed individual requests separately from throughput. Each entry
is the median of six nearest-rank percentiles.

{{#include ../design/ensemble-inputs-latency.md}}

</details>

## Follow the memory

One Bank Ramp 9 pass allocated **8,106,408 → 3,624,936 bytes** in
total. Where did the difference go? Each of the 8,238 rows used to
fill two extra copies of 68 four-byte numbers. That accounts for
**4,481,472 bytes** across the pass.

The copies were short-lived. **Peak RAM** measures how much memory the
process held at once. It moved much less: **7.508 → 7.430 MiB**, a
paired drop of **88 KiB**. Select **Peak RAM** to see bytes per round.

<details>
<summary>Wall time and peak RAM through process exit</summary>

{{#include ../design/ensemble-inputs-process.md}}

</details>

<details>
<summary>Load time and first request</summary>

The first request starts after preparing the input slices. Wall time
includes loading, preparation, verification and the warm loop.

{{#include ../design/ensemble-inputs-startup.md}}

</details>

<details>
<summary>Allocations and bytes per pass, plus zero clock readings</summary>

We measured one warmed pass in a separate process. A single number
means both builds allocated the same amount. Every allocation was
freed and there were no resizes. The last column counts calls shorter
than one clock tick across the six measured latency processes per build.

{{#include ../design/ensemble-inputs-heap.md}}

</details>

## When does sharing help?

Use `predict_batch` for numeric rows and `predict_mixed_batch` for
numbers and categories. Both reuse the encoded inputs **within one
request**. Each network computes its own hidden values. The single-row
path still uses a small stack buffer when the input fits.

`Ensemble::stream` also shares the inputs, but reopens and checks each
model on every batch. We timed resident models here. For file-based
prediction, CSV batches already shared their encoding. [Compare file
reloads and resident memory](ensemble.md#keep-the-models-or-reload-them).
For classifier CSVs, [reuse the probability buffers](ensemble-review.md#did-fewer-allocations-make-scoring-faster)
and see why fewer heap requests did little for scoring time.

<details>
<summary>Warm time for all 24 Dense and Solo controls</summary>

Median paired changes across the twelve workloads per control were
**+0.46%** for Dense and **−0.36%** for Solo.

{{#include ../design/ensemble-inputs-controls.md}}

</details>

## Replay the comparison

```sh
cargo xtask ensemble-inputs --archive
```

We reused the [numeric study](piecewise.md) validation rows: **307**
Airfoil readings, **453** shells and **8,238** bank contacts per
encoding. An independent calculation matched **53,988** predictions
from 18 saved models and **17,996** means, byte for byte.

Warm time fell in **70 of 72** raw pairs. **Nine of twelve** workloads
met both speed targets: at least 5% faster and wins in at least five
rounds. The [rule set in advance](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/1b6dab9/benchmarks/ensemble-inputs-protocol.md)
required six such workloads and limited the p99 increase on the primary
Bank request to 5%. Its paired p99 fell **21.38%**.

One CPU caller, Apple M5 Pro, macOS 26.4.1, Rust 1.100.1. The two
clocks covered **36,295,776 requests** after warm-ups. [Reproduce both
builds and inspect the measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#shared-ensemble-inputs).
