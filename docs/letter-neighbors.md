# Why is a D next to an H?

A printed **D** has a height, a width and a pattern of dark pixels.
Its closest match by those measurements is an **H**. Give the same
measurements to a network trained to recognize letters. Now the five
closest examples are **all D’s**.

<img class="tr-cover" src="assets/letter-neighbors.webp" width="1200" height="400" alt="A type tray with a printed D beside an orange H. A magnifying glass picks out a matching D.">

```sh
cargo notebooks similar
```

[Lesson 19](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/similar.ipynb)
trains a classifier, runs two searches and draws three charts. In
[one CPU run](notebooks.md#time-and-memory) that took **1.98 s**
and **20.08 MiB** peak RAM, excluding compilation.

## Follow a letter

Start at **validation row 9**. Each tray shows the ten closest training
rows, best match first. **✓** means the letter matches. Select a block
or use **←** and **→** to inspect the same rank in both trays.

<div class="tr-response" data-type-tray hidden>
<template><!--
{{#include ../design/letter-neighbors.json}}
--></template>
</div>

| Query | First by standardized inputs | First by learned vectors | Network |
| --- | --- | --- | --- |
| 9 · D | H · row 602 · 0.934643 | D · row 2,418 · 0.943325 | D |
| 12 · Y | Y · row 2,100 · 0.972514 | V · row 10,443 · 0.990404 | Y |

**Cosine similarity ↑** measures how closely two vectors point in the
same direction. Higher means closer *within a tray*. Try row 12.
The V scores **0.990404** but it’s still the wrong letter. Cosine
isn’t a probability.

- **Inputs:** standardize 16 shape measurements using training data.
  Add 16 flags for missing values. All the flags happen to be zero here.
- **Learned vectors:** feed the same inputs through the classifier.
  Keep the 96 numbers from its last hidden layer, the **embedding**.
  Training rewards the network for telling letters apart. It can give
  different importance to shapes that looked equally close on input.

Both searches compare each query with **all 12,136 training rows**.
The search only sees vectors. We look up labels afterward. The
[UCI data](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#recognize-a-letter)
provides measurements, so the printed letters above are illustrations.
Row numbers start at 1 after the CSV header.

<details>
<summary>How did we pick these twelve examples?</summary>

With seed 42, take the first three validation rows in each group:
both searches found the right letter first, only the learned vectors
did, only the inputs did, or both missed. This gives mistakes more
space. Use all 1,891 queries to measure how often a method works.
Try any row in step 6 of the notebook.

</details>

## How many matches are right?

**Precision@k ↑** is the fraction of the first *k* slots with the same
letter as the query. Higher is better. For row 9, the first five input
matches are **H D D D H**: 3 out of 5, or **60%**. The learned vectors
give **100%**. What happens over all 9,455 slots?

<div class="tr-response" data-letter-precision hidden>
<template><!--
{{#include ../design/letter-precision.json}}
--></template>
</div>

With seed 42, the learned vectors found **9,001** matches in those
slots, up from **8,428**. Try *k* = 10 and change the seed. All three
fits beat the inputs at every depth from 1 to 10.

<div class="tr-figures">
<img src="assets/benchmark-letter-precision.svg" alt="Precision ↑ for inputs vs learned vectors at seed 42: 94.87 vs 97.20% at one, 89.14 vs 95.20% at five and 84.25 vs 93.27% at ten.">
<img src="assets/benchmark-letter-accuracy.svg" alt="Accuracy ↑ for one answer per letter. The closest learned vector beat the network’s own output and the closest input in all three fits. Counts follow.">
</div>

<details>
<summary>Precision at every depth · three seeds</summary>

{{#include ../design/letter-precision.md}}

</details>

### What if I only need one answer?

Copy the first neighbor’s label. Its **accuracy ↑** equals precision@1.
Or take the network’s most likely class, which needs no catalog.
Here are correct answers out of 1,891. The last column counts queries
where both the nearest learned vector and the network got it right.

{{#include ../design/letter-correct.md}}

With seed 42 the neighbor gained **42** correct answers but lost **27**
that the network got right. That leaves **15 extra correct letters**.
The network also used validation to choose the training epoch. These
are validation results; the study left calibration and test rows aside.

For a third option, [blend the network’s probabilities with three votes](classification.md#ask-three-neighbors-for-a-second-opinion).
Compare the mistakes fixed with the correct answers lost.

## Search in Rust

Start in step 3 of the notebook. `train_z` and `query_z` are the
training and validation embeddings from the same model. The index
takes ownership of the training matrix. It keeps row order, breaking
ties in favor of the earlier row.

```rust,ignore
use tabrivet::ranking::CosineIndex;

let index = CosineIndex::from_embeddings(train_z)?.with_threads(4)?;
let lists = index.search_batch(&query_z, 10, 512 * 1024)?;
let (id, cosine) = lists[8][0]; // row 9, first match
println!("Training row {} · cosine {cosine:.6}", id + 1);
```

On a 64-bit machine those lists require **347,944 logical bytes**:
1,891 × (24 bytes per list + 10 × 16 bytes per pair). The 512 KiB
budget covers the lists. The index and working memory are separate.
To count matches without keeping the lists, use a callback:

```rust,ignore
let mut correct = 0;
index.search_each(&query_z, 10, |i, hits| {
    correct += usize::from(labels[hits[0].0] == actual[i]);
    Ok(())
})?;
println!("{correct} right at rank 1");
```

For [item-to-item recommendations](embeddings.md#find-neighbors-for-many-rows),
use `related_each` to exclude each catalog row from its own results.

### Save every match from the command line

```sh
cargo notebooks similar --output runs/letter-lab
cargo tabrivet neighbors-batch runs/letter-lab/letters/best.safetensors examples/letters/train.csv \
  --query examples/letters/validation.csv --top-k 10 --threads 4 \
  --max-index-mib 5 -o runs/letter-lab/matches.csv
```

The [CSV search](embeddings.md#search-a-csv-of-queries) indexes the
12,136 training rows once and reads one query batch at a time. The
index takes **4,757,312 bytes**: 12,136 × (96 × 4 + 8). It fits in
5 MiB but not 4 MiB. The CLI reports whole-process peak RAM separately.
Its **18,910 matches** use zero-based indices. Find `query_index = 8`
at rank 1: `index = 2417`
is the D in training row 2,418. The notebook’s smaller `examples.csv`
counts rows from one for display.

Now change the budget to `--max-index-mib 2`, add
[`--index-precision int8`](embeddings.md#pack-a-smaller-index) and write
to `runs/letter-lab/packed.csv`. This stores **1,262,144 bytes**. Compare
the first ten indices for each query. [What happened on row 1169?](compact-index.md#when-two-letters-swap)

## Time and peak RAM

**↓ Lower is better** for time and memory with identical results.
On the learned vectors, searching one query at a time took **613.46 ms**
for the full validation set. Comparing up to eight queries together
took **212.48 ms** on one thread and **63.31 ms** on four. All 18,910
training IDs and cosine scores matched exactly.

<div class="tr-figures">
<img src="assets/benchmark-letter-search.svg" alt="Search time ↓ from individual queries to four-thread batches: 155.92 to 28.98 ms for inputs, 613.46 to 63.31 ms for learned vectors.">
<img src="assets/benchmark-letter-ram.svg" alt="Peak RAM ↓ when encoding 512 rows at a time instead of a full split: 6.78 to 5.37 MiB for inputs, 11.70 to 9.38 MiB for learned vectors.">
</div>

### Change the search

Encode 512 rows at a time on one thread. Search each query separately
or batch the queries on one or four threads. Batching was faster in
all six rounds for each comparison. The learned vectors took longer
to search than the inputs: each comparison uses 96 values instead of 32.

{{#include ../design/letter-search.md}}

### Change the encoding batch

In a separate series, keep four search threads. Encode a whole split
at once or work in batches of 512. Both keep the final matrices.
Smaller batches reduced peak RAM in **all 12 pairs**. Wall time rose
in **10 of 12**, including five of six for the learned vectors.

{{#include ../design/letter-preparation.md}}

Each column shows a median over six fresh processes on an Apple M5 Pro,
seed 42. **Prepare** includes loading, parsing, encoding and hashing.
**Check** verifies matches and, for learned vectors, runs the output
layer. **Wall** includes process startup and exit. **Peak** is the
whole process’s peak resident memory. The notebook keeps both spaces
and trains a model, so its peak covers more work.

## Reproduce the study

```sh
cargo xtask letter-neighbors --archive
cargo xtask letter-neighbors
```

The first command checks the [saved measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#letter-neighbors).
The second trains three fresh models from the [YAML recipe](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/letters/classifier.yaml)
and runs both comparisons on your CPU.
