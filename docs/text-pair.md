# Score a review and find a neighbor

Your app receives `Delightful soup`. It needs a sentiment score and
an earlier review to show beside it. A text session can give you
the probabilities and a vector for search in **one pass**.

<img class="tr-cover" src="assets/text-pair.webp" width="1200" height="400" alt="A kingfisher feeds one soup card through two brass rollers. One paper strip shows two dots, the other a row of bars.">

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
