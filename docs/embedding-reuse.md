# Can one vector do two jobs?

You want to **find a similar reader** and **predict the next news
section**. The network already computes 32 numbers about each reader
on its way to a prediction. Save those numbers once. Use them for both.

<img class="tr-cover" src="assets/embedding-reuse.webp" width="1200" height="400" alt="A card punch produces one pattern of holes. Two arrows lead from the card to a set of matches and a bar chart.">

```sh
cargo notebooks clicks
```

In [lesson 10](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/clicks.ipynb),
step 7 extracts the vectors. Step 8 uses them twice. Open `vectors.csv`
for the first ten visitors and `length.svg` for one example.

## Keep the original vector

The [five requests from visitor 8](sparse-inputs.md#follow-one-visitor)
become nine nonzero inputs. The network mixes those inputs into a dense
**embedding**: the last hidden layer, just before the output layer.

**Try this:** choose **Unit-length copy**. Watch the bars shrink.
What happens to the similarity with visitor 3? What happens to the
chance of frontpage?

<div class="tr-response" data-learned-vector hidden>
<template><!--
{{#include ../design/embedding-vectors.json}}
--></template>
</div>

The center line is zero. Positive values rise above it; negative values
fall below it. Use the slider or arrow keys to read a coordinate.
The scale stays fixed for both versions of the same visitor.

| Visitor 8 | Original | Unit-length copy |
| --- | ---: | ---: |
| Cosine with visitor 3 ↑ | 0.53695 | 0.53695 |
| Probability of frontpage | 49.16% | 17.28% |

**Cosine ↑** measures how closely two vectors point in the same
direction. It already divides by both lengths. Scaling each vector to
length one leaves the angle alone, up to rounding.

**Prediction uses length too.** For each section, the output layer
multiplies the 32 coordinates by learned weights, adds them up and
adds a bias. Shortening the vector changes those scores. Softmax then
turns all 17 scores into probabilities. Higher confidence by itself
doesn’t mean a better prediction: visitor 8 actually chose sports.

<details>
<summary>Challenge: whose first choice lost more than 70 percentage points?</summary>

**Visitors 6 and 10.** Weather fell from 93.60% to 21.57% for visitor 6.
Local fell from 92.48% to 20.22% for visitor 10. All ten visitors kept
the same first choice in this small example. That need not hold for
another vector or model.

</details>

## Use both outputs in Rust

Start with the CPU classifier and the [CSR batch](sparse-inputs.md#reuse-the-encoded-rows)
from lesson 10, step 6.
For search, set aside the first vector as a query and look for matches
among the other rows. For suggestions, pass the **original vectors**
straight to the classifier.

```rust,ignore
use tabrivet::ranking::neighbors;

let vectors = model.embed_sparse(&x)?;
let lists = model.top_classes_embeddings(&vectors, 3)?;
let query = vectors.row(0)?;
let matches = neighbors(query, vectors.rows().skip(1), 2)?;
for (i, cosine) in matches {
    let row = i as usize + 1; // the search skipped row zero
    println!("row {row}: cosine {cosine:.3}, picks {:?}", lists[row]);
}
```

Use a batch of at least three visitors for the example. `neighbors`
needs nonzero vectors. For repeated searches, [build a cosine index](embeddings.md#reuse-a-catalog-in-rust).
If an external search tool needs unit vectors, normalize a **copy**.

- **All predictions:** `model.predict_embeddings(&vectors)?` also works
  for regression, counts and ranking. For dense rows start with `embed_batch`.
- **Scores only:** use `predict_sparse` or `predict_mixed_batch` directly
  and skip storing the vectors.
- **Saved vectors:** keep the model’s `content_sha256()` and row IDs.
  A different model can also have width 32. See [limits and devices](predict.md#score-learned-vectors).

## Time both outputs

For **37,053 validation visitors**, one CPU thread and compressed sparse
rows (CSR), embedding plus prediction fell from **21.91 to 14.40 ms**.
That’s **34% less time** for the two calls. Peak RAM barely moved:
**8.07 vs 8.03 MiB**. All probabilities and all 32 coordinates per
visitor matched exactly.

<div class="tr-response" data-embedding-times hidden>
<template><!--
{{#include ../design/embedding-times.json}}
--></template>
</div>

Both methods extract the embeddings first. **Separate** runs the
network again from the inputs. **Reuse** runs just the output layer
and decodes the probabilities. Neither method normalizes the vectors.
The search above is a separate example, outside the timings.

<div class="tr-figures">
<img src="assets/benchmark-embedding-time.svg" alt="Combined time ↓ fell from 24.55 to 15.72 ms for dense inputs, 21.91 to 14.40 ms for CSR and 8.59 to 6.46 ms for four-thread CSR.">
<img src="assets/benchmark-embedding-ram.svg" alt="Peak process RAM ↓ changed by less than 0.05 MiB in each comparison. Both methods retain the same vectors and predictions.">
</div>

**↓ Lower is better** for time and RAM at the same quality.
Each method ran six times on an Apple M5 Pro, alternating which ran
first. Reuse was faster in all **18 pairs**.

{{#include ../design/embedding-times.md}}

**Both** adds the two calls within each run before taking the median.
**Wall** also includes startup, loading, parsing, encoding and checks.
**Peak** covers the entire process. The 8,192 × 32 float32 embedding
buffer alone takes **1 MiB**. Compare methods here within the same run
series: the [input storage study](sparse-inputs.md#choose-a-batch)
predicts *before* it extracts embeddings.

## Reproduce the comparison

Inspect the [recorded measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#reuse-the-last-hidden-layer)
with the first command. To time your machine, run the other two with a
new output directory.

```sh
cargo xtask embedding-reuse --archive
cargo notebooks clicks --output runs/my-vectors
cargo xtask embedding-reuse runs/my-vectors/next/best.safetensors
```
