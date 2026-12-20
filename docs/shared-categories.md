# Follow one shopper key

Shopper `0` bought product `0` on two different days, most recently
13 days ago. Will they buy it again in the next 61 days? Our
[three-member classifier](ensemble.md#train-three-members-together)
estimates a **25.67%** chance. A single column represents the pair’s
hash. Other pairs can share that column.

<img class="tr-cover" src="assets/key-column.svg" width="1200" height="400" alt="Key 0:0 points to bucket 32 in a cabinet of 256 drawers. Two reserved slots and four numeric columns put it at column 38.">

The old CPU code prepared **262 numbers** for this prediction.
The new code keeps **four numbers and one column ID**. The answer
still owns 16 heap bytes for two probabilities. It takes **one**
heap request to produce it instead of two.

## Compare the input buffers

Keep **Mean** and **Direct · 1**. Switch **Hash buckets** from **256**
to **128**. Why do both builds now allocate the same number of bytes?

<div class="tr-response" data-shared-scratch data-shared-categories role="group" aria-label="Compare heap use by hash buckets, prediction, input and batch size" hidden>
<template><!--
{{#include ../design/shared-categories.json}}
--></template>
</div>

The scorer has room for **256 fitted columns** in its inline buffer.
**Dense scratch** requests a temporary float32 array on the
heap when the row is wider. **Active IDs** skips that array when it
can keep the numeric part and the active category IDs inline.

| Hash buckets | Fitted columns | Direct mean · allocated bytes per call ↓ | Heap requests per call ↓ |
| ---: | ---: | ---: | ---: |
| 128 | 134 | 16 → 16 | 1 → 1 |
| 256 | 262 | 1,064 → 16 | 2 → 1 |
| 4,096 | 4,096 | 16,400 → 16 | 2 → 1 |

At 256 buckets the temporary array cost **262 × 4 = 1,048 bytes**.
Over 30,946 validation pairs, removing it cut cumulative allocation
from **32,926,544 to 495,136 bytes** (98.50%). Both builds returned
exactly the same probabilities for every pair.

<div class="tr-figures">
<img src="assets/benchmark-shared-categories-direct.svg" alt="Cumulative allocation for 30,946 Direct calls, lower is better. At 4,096 buckets it fell from 484.003 to 0.472 MiB.">
<img src="assets/benchmark-shared-categories-peak.svg" alt="Peak process RAM in MiB, lower is better. At 128 buckets the peak rose from 9.812 to 11.219. At 256 and 4,096 it fell.">
</div>

**Why did peak RAM move so little?** Each call released its temporary
array before the next call. The left chart adds up requests over the
whole file. The right chart shows the most memory a process held at
once, including the model, inputs, reference answers and warm-up.
We measured one process per build and bucket count. The peaks moved
in both directions. We didn’t time these calls.

## Find column 38 in Rust

Use a fresh folder in a [checkout](install.md). The first command
builds two CSVs and three shared recipes from the bundled purchase log.
Train just the 256-bucket model:

```sh
cargo run --locked --no-default-features --example repurchases -- runs/keys --shared
cargo tabrivet train runs/keys/256.yaml --run runs/keys/256 --quiet
cargo run --locked --no-default-features --example shared_key -- runs/keys/256/best.safetensors
```

The [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/shared_key.rs)
loads the model on CPU. Pass the original key as text, just as it
appears in `validation.csv`.

```rust,ignore
{{#include ../examples/shared_key.rs:predict}}
```

`answer` contains both probabilities. `top` keeps only the winning
class, **0**, and its probability, **74.33%**. It still takes 16 bytes
on this machine: eight for the class ID and eight for its probability.

To see where the key goes, set `let profile = model.profile();` and
inspect the first categorical field:

```rust,ignore
{{#include ../examples/shared_key.rs:column}}
```

1. `0:0` [hashes to bucket 32](hash-buckets.md#follow-two-products).
   All 256 buckets occurred in training.
2. The field reserves slots 0 and 1 for missing and rare keys. That
   puts this bucket in **slot 34**.
3. Frequency, recency and their two missing flags come first.
   The active column is **4 + 34 = 38**, counting from zero.

The example checks that column against a [sparse row](sparse-inputs.md).
Use the fitted `id` for your own data. With 4,096 buckets, only 4,090
occurred in training. Ten validation rows landed in five unseen buckets.
Those rows still get predictions from their numbers, with no active key.

## When does a batch help?

Choose **256 → Mean → Rows · 32**. Switch between **Heap requests**
and **Largest answer**. The old code shared one temporary array across
all rows in a call. With 967 full batches and one last pair of rows,
Active IDs saves **968** arrays, rather than 30,946.

| Active IDs | Calls | Heap requests ↓ | Allocated bytes ↓ | Largest answer ↓ |
| --- | ---: | ---: | ---: | ---: |
| Direct · 1 | 30,946 | 30,946 | 495,136 | 16 B |
| Rows · 1 | 30,946 | 61,892 | 1,485,408 | 48 B |
| Rows · 32 | 968 | 31,914 | 1,485,408 | 1,536 B |
| Rows · 512 | 61 | 31,007 | 1,485,408 | 24,576 B |

**Direct** returns a prediction by value. **Rows** also allocates one
vector per batch for the 32-byte prediction records. Larger batches
need fewer vectors but keep more answers alive together. For one new
pair, call `predict_mixed` directly.

<div class="tr-figures">
<img src="assets/benchmark-shared-categories-requests.svg" alt="Fewer requests are better. Rows 32 dropped from 32,882 to 31,914 requests, saving one per batch.">
<img src="assets/benchmark-shared-categories-answer.svg" alt="Largest answer in bytes, lower is better. Both builds held 48, 1,536 and 24,576 bytes for batches of 1, 32 and 512.">
</div>

**Dense** and **CSR** start with fitted matrices. Building them is
outside these counters. Both builds allocate the same amount for
those requests. **Member 1** returns the second member’s probabilities
instead of averaging all three.

<details>
<summary>All 39 comparisons · Dense scratch → Active IDs</summary>

Bytes and requests cover a full pass through validation. No vector
resized. The largest answer is the heap space freed when the caller
drops one result. It was identical on both builds.

{{#include ../design/shared-categories.md}}

</details>

## Check the decision

Active IDs is automatic for serial native shared models with more
than 256 fitted columns, at most 256 numeric channels including flags
and ramps, and 1–32 categorical fields. A configured worker pool uses
the parallel route for batches of 64 or more. The model file and the
batch-size limits stay the same.

The comparison uses D. Chen’s [Online Retail](https://doi.org/10.24432/C5BW33)
data (UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)):
44,884 training rows and 30,946 later validation rows. The same pair
can appear at different dates. These are checks on three fixed seed-42
fits. We used validation to stop training and kept the test window out
of the study.

<div class="tr-figures">
<img src="assets/benchmark-shared-categories-bytes.svg" alt="Allocated MiB, lower is better. At 256 buckets the total with Active IDs was 1.417 MiB at all three raw batch sizes.">
<img src="assets/benchmark-shared-categories-loss.svg" alt="Validation log loss, lower is better. Both builds gave the same mean log losses: 0.4232, 0.4248 and 0.4249.">
</div>

```sh
cargo xtask shared-categories --archive
cargo xtask shared-categories --archive --json > keys.json
```

The replay checks the six saved reports and their build record. All
**22** wide raw-input comparisons removed one array per call. All
**17** controls matched. See the [decision rules](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/shared-categories-protocol.md)
and [commands for a fresh comparison](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#shared-categorical-inputs).
