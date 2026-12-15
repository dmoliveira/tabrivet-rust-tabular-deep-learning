# How does an E become an S?

Can **12,136 training letters** fit in a 2 MiB search index? Yes.
Storing one byte per coordinate took the labeled index from **4.55 to
1.22 MiB**. One close call shows what you can lose.

<img class="tr-cover" src="assets/compact-index.webp" width="1200" height="400" alt="A letterpress E feeds rows of squares through copper rollers. One row emerges next to an S.">

```sh
cargo xtask compact-index --archive
```

This replays the measured results offline. Look for **changed answers**
on the first line for seed 42. To try four votes instead of three, open
[lesson 19, step 8](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/similar.ipynb).

## When two letters swap

Validation row **1169** is an E. The network gives E **72.81%** and S
**2.42%**. Now give the network half the weight and divide the other
half equally among the three closest training rows.

Switch from **Float32** to **Int8**. Watch the third place. The fourth
match is close, but gets no vote.

<div class="tr-response" data-compact-index hidden>
<template><!--
{{#include ../design/compact-index.json}}
--></template>
</div>

| Index | First three labels | E after voting | S after voting | Answer |
| --- | --- | ---: | ---: | --- |
| Float32 | S, S, E | 53.07% | 34.55% | E · correct |
| Int8 | S, S, S | 36.40% | 51.21% | S · wrong |

The network still sees the original vector. Only the search uses
[rounded coordinates](embeddings.md#pack-a-smaller-index). That moves
training row 6286 just ahead of 6703: their new cosines are **0.921969**
and **0.921950**. Higher is closer. Moving one vote shifts **16.67
percentage points** from E to S.

## How often does this happen?

Across three seeds, **98.85%** of the exact top-ten matches for Letters
also appeared in the compact lists. For Digits the share was **98.65%**.
Count a training ID once per query, even when its rank changes.

<div class="tr-figures">
<img src="assets/benchmark-compact-missing.svg" alt="Percentage of exact IDs missing at 1, 3 and 10, lower is better. Letters: 2.01, 1.56, 1.15. Digits: 1.86, 1.52, 1.35.">
<img src="assets/benchmark-compact-precision.svg" alt="Percentage of Int8 matches with the true label at 1, 3 and 10, higher is better. Letters: 96.93, 95.79, 92.97. Digits: 98.83, 98.48, 98.02.">
</div>

Two different training rows can have the same label. Out of **7,980**
comparisons, only **10** changed the counts of the three voting labels.
Only **one** changed the winning class: the E above.

{{#include ../design/compact-quality.md}}

- **Precision@10 ↑**: how many of ten matches carry the true label, as
  a percentage. **Accuracy ↑**: how often the final class is right.
- **Brier ↓** and **log loss ↓** check probabilities. Lower is better.
  On Digits, accuracy stayed flat but log loss got worse for seed 42.

These are **validation** results. The same 1,891 letters and 769 digits
appear once per seed. They also guided early stopping. For a separate
test on new writers, see [full-precision voting](digit-votes.md#does-it-work-on-new-writers).

<details>
<summary>Check each seed, including the time and peak RAM to train it</summary>

{{#include ../design/compact-changes.md}}

**Same first ID** checks the nearest training row. **Shared top 10**
counts matching IDs across both lists. **Votes changed** counts queries
where a class gained or lost a vote. F32 means Float32.

{{#include ../design/compact-details.md}}

Each fit used two CPU threads. The two indexes share that fit.

</details>

## Index size and peak RAM

At width 96, each training row needs **393 bytes** in float32 or **105
bytes** in int8. Both include an eight-byte length and a one-byte class
label. The **73% storage saving** applies to the index alone.

<div class="tr-figures">
<img src="assets/benchmark-compact-size.svg" alt="Labeled index MiB, smaller is better. Float32 to Int8: Letters 4.55 to 1.22, Digits 1.14 to 0.31.">
<img src="assets/benchmark-compact-ram.svg" alt="Whole voting process peak MiB, smaller is better. Letters 9.71 to 5.16, Digits 5.12 to 4.09.">
</div>

**Peak RAM ↓** includes the model, workers, allocated buffers and CSV
processing. For Letters the median peak fell by **47%**. For Digits,
where the index was already small, it fell by **20%**.

## Is a smaller index faster?

Here, **building it took longer**. Searching it took less time in every
paired run. Both formats still scan the whole training set.

<div class="tr-figures">
<img src="assets/benchmark-compact-search.svg" alt="Top-ten search time in milliseconds, lower is better. Letters 57.14 to 21.38, Digits 6.19 to 2.62.">
<img src="assets/benchmark-compact-predict.svg" alt="CSV prediction with three votes in milliseconds, lower is better. Letters 72.02 to 33.82, Digits 16.67 to 12.95.">
</div>

{{#include ../design/compact-time.md}}

**Search@10** is a separate experiment with query vectors ready. The
remaining columns measure the **three-vote** job. Build includes encoding
the training CSV. Predict includes reading queries, embedding them,
finding neighbors and writing probabilities. Wall covers the entire
process, including startup. Each time is for the full validation file.

Each column reports its own median over six fresh processes. Seed 42,
four CPU threads, batches of 512, Apple M5 Pro. The benchmark runs an
inference-only executable. The full CLI below may use more memory.

## Try the 2 MiB budget

```sh
cargo notebooks similar --output runs/small-letters
cargo tabrivet classify-neighbors runs/small-letters/letters/best.safetensors examples/letters/validation.csv \
  --reference examples/letters/train.csv --neighbors 3 --weight 0.5 \
  --index-precision int8 --max-index-mib 2 --threads 4 --compare
```

Look for `index_bytes: 1274280` and **1,841 correct**. Rerun with
`--index-precision f32 --max-index-mib 5`. Expect **1,842**. The same
precision flag works for [finding similar products](embeddings.md#search-a-csv-of-queries).

## Inspect the votes in Rust

Borrow the classifier’s existing index. Ask for **four** matches so
you can inspect the first label that missed the vote. Display rows
start at 1; the Rust and CSV indices start at 0.

```rust,ignore
use tabrivet::{Backend, IndexPrecision, Predictor};

let model = Predictor::load(
    "runs/small-letters/letters/best.safetensors".as_ref(), Backend::Cpu,
)?.with_threads(4)?;
let votes = model.neighbor_classifier_with_precision(
    "examples/letters/train.csv".as_ref(), Default::default(), IndexPrecision::Int8,
)?;
model.embed_csv_each("examples/letters/validation.csv".as_ref(), 512, |base, rows| {
    let target = 1168_u64;
    if (base..base + rows.shape().0 as u64).contains(&target) {
        let query = rows.row((target - base) as usize)?;
        for (id, cosine) in votes.index().search(query, 4)? {
            let letter = char::from(b'A' + votes.reference_labels()[id]);
            println!("Row {} · {letter} · {cosine:.6}", id + 1);
        }
    }
    Ok(())
})?;
```

Try `IndexPrecision::F32`. Keep the model fixed. Which two training
rows keep their places even though their scores change?

[Reproduce the study and inspect the evidence](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#compact-index).
Data: D. Slate, [Letter Recognition](https://doi.org/10.24432/C5ZP40)
and E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten
Digits](https://doi.org/10.24432/C50P49), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
