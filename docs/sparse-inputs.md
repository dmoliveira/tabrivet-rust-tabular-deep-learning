# Why store 94 zeros?

Five news requests turn into **103 inputs** for the [MSNBC classifier](clicks.md).
Only **nine** are nonzero. On one CPU thread, keeping just those values
and their positions cut peak RAM from **10.33 to 7.24 MiB** at 8,192
rows per batch. Every probability and embedding matched.

<img class="tr-cover" src="assets/sparse-inputs.webp" width="1200" height="400" alt="A desktop computer sends the highlighted cells of a large grid into a small box.">

```sh
cargo notebooks clicks
```

Open `inputs.svg` for a size comparison and `channels.csv` for one row.
To skip training and inspect the measured runs, use
`cargo xtask sparse-inputs --archive`.

## Follow one visitor

Visitor 8 saw **frontpage → frontpage → sports → frontpage → sports**.
Choose **Pack nine pairs**. The same section appears three times, but
each request has its own set of columns. Now try visitor 2, who stayed
in one section for all five requests.

<div class="tr-response" data-sparse-row hidden>
<template><!--
{{#include ../design/sparse-visitors.json}}
--></template>
</div>

Read each pair as **column : value**, counting columns from zero.
For visitor 8:

| Columns | Meaning | What survives |
| --- | --- | --- |
| 0–3 | Two sections, three switches, a final streak of one, two sports requests | −0.1354, +1.1020, −1.0788, −0.8180 |
| 4–7 | One missing flag per count | Nothing. All counts are present. |
| 8–102 | Five blocks, oldest request first | A one at 10, 29, 53, 67 and 91 |

Each count is centered on its **training mean** and divided by its
training standard deviation. A negative number means below average.
Each block reserves two slots for missing and rare values, then one
per familiar section. The 17 section IDs are text, so `"10"` precedes
`"2"` in the vocabulary. A new section leaves the entire block empty.

**Why keep the column number?** The first layer uses it to find the
right weights. It starts with the bias, multiplies each stored value by
its column of weights and adds the results in order. A skipped zero
would have added nothing.

## Reuse the encoded rows

With the CPU predictor from [lesson 10](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/clicks.ipynb),
pass counts and sections in their [YAML order](clicks.md#what-did-the-model-learn-from).
Leave out request six: it is the answer.

```rust,ignore
use tabrivet::Row;

let counts = [2., 3., 1., 2.].map(Some);
let path = ["0", "0", "13", "0", "13"].map(Some);
let rows = [Row::new(&counts, &path)];
let x = model.transform_sparse(&rows, 1024)?;

println!("{:?}", x.row(0)?);
let choices = model.top_classes_sparse(&x, 3)?;
let vectors = model.embed_sparse(&x)?;
assert_eq!(vectors.shape(), (1, 32));
```

`choices[0]` ranks frontpage just ahead of sports. Sports came next:
a miss with one slot and a hit with three. Use `predict_sparse` for
all probabilities. The [32 learned features](embeddings.md) are dense.
The two calls reuse the inputs but each runs the network. To get both
outputs faster, [extract the vectors first](embedding-reuse.md) and
call `model.top_classes_embeddings(&vectors, 3)?`.
Already have [dense inputs](predict.md#export-and-reuse-network-inputs)
from `transform_batch`? Call `model.top_classes_transformed(&dense, 3)?`
directly; there is no need to build a CSR copy.

## Score repeated inputs once

<img class="tr-cover" src="assets/press.webp" width="1200" height="400" alt="A printing press makes three matching sailboat cards from one block.">

MSNBC validation has **37,053 readers** but only **8,002 distinct
histories**. Readers 14 and 25 both visited **frontpage** five times.
One went to **opinion** next; the other stayed on **frontpage**.
Reuse the suggestions, then check each reader against their own answer.

For a batch `x` of fitted CSR inputs, use `map_unique_rows` when you
need to keep the lists and the scorer depends only on each input row.

```rust,ignore
let lists = x.map_unique_rows(8 << 20, |batch| model.top_classes_sparse(batch, 3))?;
println!("Stored {} lists for {} readers", lists.unique().len(), lists.iter().len());
for (i, guesses) in lists.iter().enumerate() {
    println!("Reader {}: {guesses:?}", i + 1);
}
```

`get(i)` borrows a result by original row index. `iter()` visits all
rows in order. For Dense, use `model.top_classes_transformed(batch, 3)`
inside the closure. Dense compares exact bits, including the sign of
zero. CSR compares stored column IDs and values.

The 8 MiB limit covers the two index arrays and the selected matrix.
The temporary hash table, original input, model and predictions are
separate. If every row differs, the scorer gets the original matrix
after the grouping check. Grouping still costs work. The [comparison
plan](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/row-groups-protocol.md)
defines how to measure that cost. The timings below score every row.

## Choose a batch

**Challenge:** finish prediction in under **7 ms** with less than
**8 MiB** peak RAM. The times cover all **37,053 validation visitors**,
whether they arrive in 145 batches, five batches or one.

<div class="tr-response" data-sparse-batches hidden>
<template><!--
{{#include ../design/sparse-batches.json}}
--></template>
</div>

**Dense** uses one CPU thread. **CSR · 1** and **CSR · 4** use compressed
sparse rows and one or four scoring threads. Encoding stays serial.
For all four charts **↓ lower is better** at the same prediction quality.

<div class="tr-figures">
<img src="assets/benchmark-sparse-predict.svg" alt="Prediction time ↓ for all visitors at batch 8,192: 15.45 ms dense, 14.08 ms CSR, 6.33 ms CSR with four threads.">
<img src="assets/benchmark-sparse-embed.svg" alt="Embedding time ↓ at batch 8,192: 9.44 ms dense, 8.00 ms CSR, 2.78 ms CSR with four threads.">
</div>

<div class="tr-figures">
<img src="assets/benchmark-sparse-size.svg" alt="Input buffer size ↓ for all rows at once: 14.559 MiB dense and 2.827 MiB sparse.">
<img src="assets/benchmark-sparse-ram.svg" alt="Peak process RAM ↓ at batch 8,192: 10.33 MiB dense, 7.24 MiB CSR, 7.47 MiB CSR with four threads.">
</div>

<details>
<summary>Which setting meets both limits?</summary>

**8,192 rows, CSR, four threads.** Prediction took 6.33 ms and peak RAM
was 7.47 MiB. One large batch also met the time limit but used 26.03 MiB.
At 256 rows, both one-thread runs peaked at 2.91 MiB, even though CSR
used about a fifth of the input storage.

</details>

### Count bytes before allocating

For a batch of `n` visitors on a 64-bit CPU:

- **Dense:** `n × 103 × 4` bytes for float32 values.
- **CSR:** `n × 9 × 8` bytes for column–value pairs, plus `(n + 1) × 8`
  bytes for row offsets. The final offset marks the end of the last row.

At 8,192 visitors that's **3,375,104 vs 655,368 bytes**. These are
logical sizes. Peak RAM includes spare capacity, model weights, parsed
rows, both outputs, checks and the rest of the process. On a nearly full
row, pairs can cost more than plain values. [Check the fitted layout and
byte limits](predict.md#score-sparse-inputs-on-cpu) first.

## Check the evidence

Each setting ran in six fresh release processes on an Apple M5 Pro,
after one excluded warm-up. **Predict** includes decoding all 17
probabilities. **Embed** is a separate pass through the hidden layer.
Peak RAM covers the whole process, including both jobs.

{{#include ../design/sparse-times.md}}

<details>
<summary>Process wall time, verification cost and paired comparisons</summary>

The worker scans nonzeros, hashes the encoded values and both outputs,
and counts hits. Scanning all 103 dense columns makes those checks
more expensive. **Wall − check** subtracts the timed checks in each
process before taking the median. This estimate still includes startup,
model loading, CSV reading and the input file digest.

{{#include ../design/sparse-wall.md}}

At batch 8,192 the median **paired** reduction from dense to CSR on one
thread was **3.84 ms**. Four threads saved a further **12.67 ms** versus
one CSR thread. Each comparison favored the change in all six rounds.
Medians of paired changes can differ from differences between medians.

</details>

The [archived runs and protocol](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#sparse-cpu-inputs)
cover the same trained model and rows. An independent Rust implementation
matched all input pairs, probabilities and embeddings by digest.
**Top-3 accuracy ↑** stayed at **32,333 / 37,053 (87.26%)**.

To time your own machine, run the command printed at the end of lesson 10,
or use a new folder:

```sh
cargo notebooks clicks --output runs/my-clicks
cargo xtask sparse-inputs runs/my-clicks/next/best.safetensors
```
