# What does one prediction allocate?

One email, two probabilities, **48 bytes**. That’s the heap space the
Rust batch API keeps for the answer. The previous build asked the heap
for **1,244 bytes** to produce it. Now it asks for **48**.

<img class="tr-cover" src="assets/slate.webp" width="1200" height="400" alt="A nuthatch stands on the eraser of a slate between a stack of letters and one gold envelope in the outbox.">

The classifier averages [three members in one file](ensemble.md#train-three-members-together).
**Before**, each member had its own temporary buffers. **Reuse** works
like a slate: read one member’s scores, add them to the running total
and use the same space for the next member. Each call has its own slate.

## Try two batch sizes

Start with **Spambase → Scaled · full → Dense · 1**. These are **425**
messages, already encoded, with [calibrated probabilities](shared-temperature.md).
Choose **Heap requests** and switch to **Dense · 32**. Which part of
the answer can a batch share?

<div class="tr-response" data-shared-scratch role="group" aria-label="Compare heap allocations for two builds by dataset, prediction, input and batch size" hidden>
<template><!--
{{#include ../design/shared-scratch.json}}
--></template>
</div>

| Reuse · Spambase | Calls | Heap requests ↓ | Allocated bytes ↓ | Largest answer ↓ |
| --- | ---: | ---: | ---: | ---: |
| Dense · 1 | 425 | 850 | 20,400 | 48 B |
| Dense · 32 | 14 | 439 | 20,400 | 1,536 B |

Each message owns two 8-byte probabilities. A batch stores all its
32-byte prediction records in **one** allocation. In the second row,
13 full batches and a final batch of nine need **14** such allocations,
plus **425** for the probabilities. That’s **439 requests**.

The same 425 records and 850 probabilities still take **20,400 bytes**
over the pass. You hold more of them at once: a full batch keeps
**32 × 48 = 1,536 bytes** until you drop it.

<div class="tr-figures">
<img src="assets/benchmark-shared-scratch-requests.svg" alt="Heap requests for 425 messages, lower is better. Dense 1 fell from 5,100 to 850. Dense 32 fell from 579 to 439.">
<img src="assets/benchmark-shared-scratch-bytes.svg" alt="Cumulative bytes, lower is better. Dense 1 fell from 528,700 to 20,400. Direct fell from 722,500 to 6,800.">
</div>

## Choose what to return

- **One new row?** Choose **Direct · 1**. You get a prediction by value.
  The two Spambase probabilities use **16 heap bytes**, and an
  [Airfoil sound level](airfoil.md) uses **zero**. The model and your
  input still occupy memory.
- **Several raw rows?** Choose **Rows**. This includes converting numbers
  and categories into model inputs. **Dense** and [**CSR**](sparse-inputs.md)
  start from an existing matrix. The cost to build it is outside the counts.
- **Only need the leading guesses?** Try **Digits → CSR · 32**. With
  **Scaled · full**, the largest Reuse answer holds **3,584 bytes**.
  Switch to **Scaled · top 3** for **2,304 bytes**. Each entry includes
  a class ID and its original share of the full probability distribution.
  The three probabilities can sum to less than one.

For the same input, **Raw** and **Scaled** have identical allocation
counts. Scaling changes the probabilities. The shortlist still uses
the unadjusted order, with smaller class IDs first on ties.
If you can consume each list immediately, [compare an owned list with a borrowed one](class-session.md#count-heap-requests).

<details>
<summary>All 55 comparisons · Before → Reuse</summary>

Each classifier line covers two passes, Raw and Scaled. Airfoil returns
one number. **Bytes** and **requests** add up a whole pass, including
resizes. **Largest answer** counts only the heap bytes released when
one returned answer is dropped. Lower is better for all three.

{{#include ../design/shared-scratch.md}}

</details>

## Check the answers in Rust

Use a fresh run folder for this [Banknote example](classification.md#adjust-a-shared-classifier).
The first command trains three members together. The second fits a
temperature on separate notes, saves it and checks all four input routes.

```sh
cargo tabrivet train examples/banknote/shared.yaml --run runs/notes
cargo run --locked --no-default-features --example shared_temperature -- runs/notes
```

The [example source](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/shared_temperature.rs)
loads a CPU `Predictor` called `model`. Here `path` points to
`temperature.json` and `rows` borrows the first four test notes.

```rust,ignore
{{#include ../examples/shared_temperature.rs:serve}}
{{#include ../examples/shared_temperature.rs:inputs}}
```

The `1024` is a byte limit for the [encoded CSR matrix](predict.md#score-sparse-inputs-on-cpu).
For just the winning label and its probability, use one of these calls:

```rust,ignore
{{#include ../examples/shared_temperature.rs:shortlist}}
```

The example checks each winning probability against the full answer,
bit for bit. In an application, pick one route. Keep the model and
temperature loaded between calls. Scratch reuse is automatic. The
[dense shortlist method](classification.md#choose-a-shortlist-by-input)
arrived after the two measured builds, so the 55 comparisons above
include dense inputs only for full predictions.

## What did the process use?

**All 55 passes** used fewer heap requests and allocated fewer bytes.
The largest answer shrank in **eight** comparisons and stayed the same
in **47**. The class IDs and scores matched in every comparison.

<div class="tr-figures">
<img src="assets/benchmark-shared-scratch-output.svg" alt="Largest CSR shortlist answer in bytes, lower is better. Spambase top one fell from 1,520 to 1,280. Digits top three fell from 2,544 to 2,304.">
<img src="assets/benchmark-shared-scratch-peak.svg" alt="Process peak RAM in MiB, lower is better. Airfoil 3.109 to 3.031, Spambase 5.141 to 4.688, Digits 5.297 to 4.859.">
</div>

We measured **one process per dataset and build** on an Apple M5 Pro.
Peak RAM covers loading, setup, all passes and verification. It includes
the model, even for a call that allocates zero bytes. The allocation
counters cover only scoring and dropping answers. They tell us neither
stack size nor how long a call takes. [Compare the same 55 requests
on two clocks](shared-speed.md) to check latency and throughput.

These three models fit the serial CPU path’s inline buffers: up to
**256 encoded inputs** and **128 hidden units**. Wider layers can need
heap space for the call. A configured thread pool can use separate
buffers for batches of 64 rows or more. The measured batches use one
thread and at most 32 rows.

Replay all comparisons from the [checkout](install.md):

```sh
cargo xtask shared-scratch --archive
cargo xtask shared-scratch --archive --json > heap.json
```

[Data, versions and reproduction](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#shared-prediction-scratch-space)
· [How to measure one network](row-projection.md)
· [Three separate models](ensemble-inputs.md)
