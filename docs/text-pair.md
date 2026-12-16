# Score a review and find a neighbor

Your app receives `Delightful soup`. It needs a sentiment score and
an earlier review to show beside it. A text session can give you
the probabilities and a vector for search in **one pass**.

<img class="tr-cover" src="assets/text-pair.webp" width="1200" height="400" alt="A kingfisher feeds one soup card through two brass rollers. One paper strip shows two dots, the other a row of bars.">

**If you need both, ask for both.** On [67,257 June headlines](#compare-one-message),
one call took **429.7 ns** per message with a 32-unit neural network,
down from **680.3 ns** for two calls. Both gave exactly the same
probabilities and vectors. If you only need a score, use
[`session.predict_one`](messages.md).
If you want to match words without training a classifier, try
[BM25 and TF-IDF](story-search.md).

## Read the two scores

Start with the [quickstart model](quickstart.md#two-reviews-of-the-soup-can-the-model-tell-them-apart).
Skip the training command if you already have `runs/soup.safetensors`.

```sh
cargo tabrivet text train examples/reviews/triples.yaml -o runs/soup.safetensors
{{#include ../design/start.txt:withvector}}
```

Open `runs/soup-vectors.csv`. Each row starts with the ordinary
`text predict` output. The extra columns match `text embed` in the
same row order. Here are the first two rows, rounded:

| Message | Prediction | `p_negative` | `p_positive` | `embedding_0` | `embedding_1` |
| --- | --- | ---: | ---: | ---: | ---: |
| Delightful soup | positive | 0.05995 | 0.94005 | −1.37622 | 1.37622 |
| Disappointing soup | negative | 0.96857 | 0.03143 | 1.71407 | −1.71407 |

This logistic model has two labels: negative first, positive second.
The vector contains their raw scores, called **logits**. The higher
score gets the higher probability. For the first message the second
score leads by about 2.75. Softmax turns that gap into **94.01%**
positive. The model computes probabilities before rounding the vector
for export.

Notice that the two scores in each row have opposite signs and equal
magnitudes. All positive examples in this little file point in the
same direction. Cosine alone cannot tell which of those reviews is
closest. Let's train a model with more coordinates.

## Search past reviews

```sh
cargo tabrivet text train examples/reviews/hidden.yaml -o runs/hidden.safetensors
cargo run --locked --no-default-features --example review_neighbors -- runs/hidden.safetensors
```

The [recipe](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/reviews/hidden.yaml)
uses the same words and character triples with **32 hidden units**.
It fits on 32 invented training reviews. Eight validation reviews
select epoch 4 of 12. Each hidden unit keeps the positive part
of its input. These 32 values form the embedding. The class scores
come from a separate layer that reads them.

The [complete Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/review_neighbors.rs)
uses `session.embed_one` to build a [cosine index](embeddings.md)
from training sentences. It keeps their text in the same order as
their vectors. Six new reviews then arrive one at a time:

```rust
{{#include ../examples/review_neighbors.rs:queries}}
```

| New review | `p_positive` | Closest training sentence | Cosine ↑ |
| --- | ---: | --- | ---: |
| Delightful soup | 96.72% | The space adventure delights again | 0.682 |
| Disappointing soup | 2.77% | The puppet show disappoints again | 0.807 |
| Excellent noodles | 99.87% | Excellent grip on this mug | 0.842 |

**Cosine ↑** compares directions. A value near 1 means the vectors
point in almost the same direction. It is not a probability.
The model learned to predict sentiment. The closest sentence to a
soup review can be about a movie. If your goal is to recommend dishes,
evaluate the matches with diners before using them.

A zero vector has no direction. Skip it
when building the index and leave the match blank if the query is zero.

## Choose the Rust API

| Input | Output needed | Call |
| --- | --- | --- |
| One string | Probabilities | `session.predict_one(text)?` |
| One string | Vector | `session.embed_one(text)?` |
| One string | Both | `session.predict_with_embedding(text)?` |
| CSV | Both | `predictor.export_csv(input, "text", output, 128, text::Export::ProbabilitiesAndEmbeddings)?` |
| Fitted sparse matrix | Both | `classifier.stream_with_embeddings(&x, max_bytes, emit)?` |

Create a [session per caller](messages.md#borrow-or-keep-the-answer)
with `predictor.session()?`. Both slices borrow the session. Use
`.to_vec()` on just the one you need to keep. The vector buffer is
allocated on its first use. Its 32 values cost **128 bytes** for this
ReLU model, compared with **8 bytes** for two logistic scores.
`session.buffer_bytes()` includes this capacity and the other buffers.

The sparse callback receives a zero-based row number and the same
two borrowed slices. For `C` classes and `H` hidden units, allow
`8 × (H + C) + 4 × (C + D)` bytes per stream, where `D` is the
embedding width. For logistic regression, `H = 0` and `D = C`.
Inputs, allocator overhead and anything the callback saves are extra.
The text API allows 8 MiB for the numeric buffers. Both outputs must
fit finite `f32` values. A rejected message leaves the session reusable.

## Compare one message

Take a news headline. The model knows 23,104 words, but an average
June title activates only **nine**. The model finds those words and
adds their weight rows. The two ways to get a prediction
and a vector differ in how often they do that work:

| Step | Separate | Together |
| --- | --- | --- |
| Lowercase, find known terms and remove repeats | Twice | Once |
| Add the selected weight rows to the bias | Twice | Once |
| Compute class probabilities | Once | Once |
| Return the vector | Second call | Same call |

Both start from the same text and use one open model and one session.
**Separate** reads `predict_one` before calling `embed_one`.
**Together** reads both slices from `predict_with_embedding`. One
message counts once either way. The timer stops before any search.

<div class="tr-response" data-text-pair role="group" aria-label="Compare two borrowed calls with one combined call on six text models" hidden>
<template><!--
{{#include ../design/text-pair.json}}
--></template>
</div>

Start with **News · words · ReLU 32**. Choose **Round 1**:
warm time went from **678.8 to 445.8 ns**. Switch to **Peak RAM**
and the same round shows a **49,152-byte increase**. Try round 4.
Which way did the memory change go this time?

## How much time did we save?

We used the original seed-42 [review](sentiment.md) and
[news](news.md) models. The validation documents stayed in file
order, including two headlines with no known words. The model fits and
the vocabulary came from the earlier studies.

| Validation input | Training rows | Validation rows | Binary features | Active entries | Passes per process |
| --- | ---: | ---: | ---: | ---: | ---: |
| Amazon and IMDb · words | 1,227 | 412 | 1,168 | 3,870 | 256 |
| Same reviews · words and triples | 1,227 | 412 | 3,477 | 23,398 | 256 |
| June headlines · words | 253,441 | 67,257 | 23,104 | 605,893 | 2 |

**Separate → Together** in every table. For time and RAM, **↓ lower
is better**. For throughput, **↑ higher is better**. Each side shows
the median of six fresh processes. **Paired Δ** is the median of the
six differences, together minus separate. The percentage divides it
by the separate median.

<div class="tr-figures">
<img src="assets/benchmark-text-pair-time.svg" loading="lazy" alt="Warm time ↓ for six text models. On June headlines, ReLU fell from 680.3 to 429.7 nanoseconds per message.">
<img src="assets/benchmark-text-pair-rate.svg" loading="lazy" alt="Throughput ↑ in millions of messages per second. On June headlines, ReLU rose from 1.47 to 2.33.">
</div>

{{#include ../design/text-pair-time.md}}

Together was faster in **36 of 36 pairs**. The largest paired saving
was **49.25%** for the logistic model using words and character triples.
Each review activates about 57 features on average here, compared with
nine using words alone. The combined call avoids extracting the triples twice.

Our [speed rule](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/fe828f0/benchmarks/text-pair-protocol.md)
requires at least five faster rounds and a paired saving of at least
10%. The paired increase in p99 must stay within 5% of its separate
median, and the paired increase in peak RAM within 1 MiB. All six
pairs need both memory readings. All six models passed.

<details>
<summary>Messages per second and range of paired changes</summary>

{{#include ../design/text-pair-rates.md}}

The warm timer covers a whole loop. Divide by the message count for
time per message. For throughput, divide messages by elapsed seconds
in each process, then take the median.

</details>

## Slow messages and peak RAM

In a second set of processes we timed every message. **p99 ↓** is the
time by which at least 99% of the messages in a process finished. For
news with ReLU, the median p99 fell from **1,166 to 750 ns**. The clocks
include their own overhead. We kept the 54 calls that finished in the
same clock tick, all on the word-only logistic review model.

<div class="tr-figures">
<img src="assets/benchmark-text-pair-tail.svg" loading="lazy" alt="Message p99 in microseconds ↓ was lower with one call for every workload. The table gives nanoseconds.">
<img src="assets/benchmark-text-pair-ram.svg" loading="lazy" alt="Process peak RAM ↓ in MiB. News with ReLU used 13.156 and 13.164 MiB.">
</div>

{{#include ../design/text-pair-latency.md}}

**Peak RAM did not consistently improve.** It fell in nine pairs,
tied in eight and rose in 19. The largest increase was **128 KiB**.
The peak covers the whole process through exit. **Wall time** includes
startup, CSV parsing, loading, setup, the first call, output checks,
all passes and exit. We use the warm-loop processes for both so the
per-message timer's sample array cannot raise the peak.

{{#include ../design/text-pair-process.md}}

<details>
<summary>Model loading, setup and the first message</summary>

{{#include ../design/text-pair-startup.md}}

The first call includes initial buffer growth. Both methods load
the same file and create a session before the first call.

</details>

**Session memory** is much smaller than process memory. On news with
ReLU both sessions retained **704 bytes** of buffers. That is the
[576 bytes for probabilities alone](messages.md#what-stays-in-memory)
plus 128 bytes for the vector. One more pass over each validation
file triggered zero Rust heap events on either path.

{{#include ../design/text-pair-allocations.md}}

Each probe counted a full pass after warm-up. Longer messages and
more matches can grow buffers. Greek capital sigma `Σ` can require a
temporary string for lowercase conversion.

## Replay the comparison

```sh
cargo xtask text-pair --archive
cargo xtask text-pair --archive --json
```

The comparison used one CPU caller on an Apple M5 Pro, macOS 26.4.1,
Rust 1.100.1, release build with `--no-default-features`. We excluded
an earlier run because other builds were detected at exit. Of **168
timing processes** in the first eligible run, 24 were warm-ups. The
remaining 144 measured **16,581,984 messages** across both clocks.

Offline replay checks the frozen inputs, output fingerprints, counters
and clocks. For a fresh run with the original data, see the
[collection steps and both archives](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#probabilities-and-vectors-together).
The speed comparison covers requests for both outputs. It does not
measure CSV writing, search speed or predictive quality.

**Sources:** Dimitrios Kotzias, [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604),
and Fabio Gasparetti, [News Aggregator](https://doi.org/10.24432/C5F61C).
UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We grouped or filtered documents, split them, encoded the text and
scored validation messages.
