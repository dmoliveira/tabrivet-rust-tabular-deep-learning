# Score one message at a time

A review arrives. Your app needs two probabilities. When the next
review arrives, it can use the same memory for the next answer.
On 412 reviews, that change more than doubled throughput for the
words-only logistic model, with the same predictions.

<img class="tr-cover" src="assets/messages.webp" width="1200" height="400" alt="Cards showing a newspaper and a bowl of soup pass through the same brass roller. Each finished card has two colored dots.">

## Try three messages

If you already have `runs/soup.safetensors` from the [quickstart](quickstart.md),
skip the training command. Otherwise, run both from the checkout:

```sh
cargo tabrivet text train examples/reviews/triples.yaml -o runs/soup.safetensors
{{#include ../design/start.txt:messages}}
```

| Message | Negative | Positive |
| --- | ---: | ---: |
| Delightful soup | 5.99% | 94.01% |
| Disappointing soup | 96.86% | 3.14% |
| Delightful soup | 5.99% | 94.01% |

The third result matches the first. The session keeps the **space**
for a prediction and clears the previous review’s features. Try an
empty string `""` next. With no matching features, this model uses
its learned starting values: **48.75% positive**.
[Why do the two adjectives matter?](reviews.md#try-a-review)

## Borrow or keep the answer?

Load one `text::Predictor`. Give each worker its own `text::Session`.
The workers share the model and dictionary. Each session has its own
space for text, matching columns, network calculations and output.

```rust,ignore
use tabrivet::text::Predictor;

fn main() -> anyhow::Result<()> {
    let model = Predictor::load("runs/soup.safetensors".as_ref())?;
    let mut session = model.session()?;

    // Keep the first answer while the session reads the next review.
    let first = session.predict_one("Delightful soup")?.to_vec();
    let next = session.predict_one("Disappointing soup")?;
    for ((label, a), b) in model.labels().iter().zip(&first).zip(next) {
        println!("{label}: {a:.4} → {b:.4}");
    }
    println!("Session buffers: {} bytes", session.buffer_bytes());
    Ok(())
}
```

| When you need… | Use | Result |
| --- | --- | --- |
| One independent answer | `model.predict_one(text)?` | An owned `Vec<f32>` |
| A score you can use immediately | `session.predict_one(text)?` | A borrowed `&[f32]` |
| A vector for a search catalog | `session.embed_one(text)?` | Logits or hidden activations |
| [A score and a search vector](text-pair.md) | `session.predict_with_embedding(text)?` | Two slices from one encoding |
| Just one number to keep | `session.predict_one(text)?[i]` | One copied `f32`; find `i` in `model.labels()` |
| A file of answers | [`text predict`](classification.md#evaluate-labeled-text) | A CSV written in batches |

Finish using a borrowed answer before the next mutable call.
`.to_vec()` copies the whole slice and costs an allocation. The
[runnable example](bundles.md#load-once-in-rust) prints each answer
immediately, so it needs no copy. Run `cargo doc --no-deps --lib --open`
for the SDK reference under **text → Session**.

**Input limits.** A message may contain up to 4,096 UTF-8 bytes before
lowercasing. Each lowercase word may contain up to 256 bytes, even if
it is absent from the dictionary. If a message is too long, the call
returns an error. You can submit the next message to the same session.

## Try a deadline

How many calls finish in **1,000 ns** (one microsecond)? Start with
**News · words**, **ReLU 32**, **pair 1**. Then switch to **pair 5**.
Each pair ran the same messages through both APIs in separate processes.
**Reviews · both** uses words and [three-character matches](reviews.md).

<div class="tr-response" data-message-deadlines role="group" aria-label="Compare the share of calls meeting a deadline for six text models" hidden>
<template><!--
{{#include ../design/message-deadlines.json}}
--></template>
</div>

In pair 1, **3,975** owned calls and **1,595** session calls missed
the deadline out of 134,514 each. In pair 5, the counts fell to
**3,060** and **91**. The predictions stayed the same. Even the
same machine can give very different tail timings.

This view counts individual calls in the measured distributions.
A call exactly on the deadline counts as on time. The clock includes
turning a string into probabilities in Rust. It excludes waiting in
a queue and sending a request over a network.

## Compare the same six models

**Owned → session** throughout these tables. Both APIs use an open
model, one CPU caller and one message per call. We used six pairs of
processes per model and timer, alternating which API went first.
The session had a lower warm time in **36 of 36 pairs**.

These timings cover probabilities alone. If your app also needs a
vector, [compare two borrowed calls with one combined call](text-pair.md#compare-one-message)
on the same six models.

<div class="tr-figures">
<img src="assets/benchmark-message-time.svg" loading="lazy" alt="Warm time ↓. On news with ReLU, owned 679.3 ns per call, session 443.2. On reviews with words and triples, ReLU took 1754.1 and 1251.9 ns.">
<img src="assets/benchmark-message-ram.svg" loading="lazy" alt="Peak process RAM ↓. On news with ReLU, owned 13.35 MiB, session 13.11. On reviews with words and triples, ReLU used 3.77 and 3.41 MiB.">
</div>

**Warm time ↓** divides the time for a whole loop by its number of
calls. **Throughput ↑** counts calls per second. We take the median
of six results for each API. **Δ** is the median of the six changes
within pairs, session minus owned. Negative means less time or RAM.

{{#include ../design/message-time.md}}

**Slow calls.** In separate runs we timed each call. A process’s
p99 is the time by which at least 99% of its calls finished. Below
are medians of those per-process percentiles. For example, news with
ReLU has a session p99 of **854 ns**, even though more than 1% missed
1,000 ns in pair 1. Lower is better.

{{#include ../design/message-latency.md}}

## What stays in memory?

**Peak RAM ↓** is the high-water mark for a whole process, including
all input strings, the model and the verification pass. **Wall time ↓**
also includes startup, CSV parsing, verification and exit. We use the
whole-loop runs here, so storing per-call durations cannot raise the peak.

{{#include ../design/message-process.md}}

**Allocation counts ↓** answer a different question. After warming each
API on the entire input, we counted one more pass in a separate program.
The news ReLU session retained **576 bytes** of private buffers. The
owned calls allocated **37,555,254 bytes** in total, freeing them as
they went. They never needed that whole amount at once.

{{#include ../design/message-allocations.md}}

The warmed sessions made zero Rust allocations, resizes or frees on
these passes, including the 2,141 non-ASCII news titles. A longer
message or more matching terms can grow the buffers. Repeated words
take space before duplicate matches are removed. Greek capital sigma
(`Σ`) takes a temporary lowercase string so that `ΟΣ` ends in `ς`.
Drop a session to release its buffers while keeping the model.

<details>
<summary>Loading the model, creating a session and scoring the first message</summary>

Load time is in **microseconds**. Session setup and the first call
are in **nanoseconds**. The first call has its own clock and excludes
setup. Both modes load the model the same way. Small differences in
load time reflect variation between processes.

{{#include ../design/message-startup.md}}

</details>

## What about a whole file?

The session and the CSV reader share the row encoder. We also compared
**the previous build → the build with the new encoder**, using the same
logistic models. Encoding all six invented reviews took about **one
microsecond longer** in both feature modes. On 67,257 headlines the
complete CSV export got faster in all six pairs. All output files matched.

{{#include ../design/text-batch.md}}

Encoding starts with strings in memory. Export includes loading the
model and writing the file. [See the batch measurement boundaries](latency.md#how-much-does-word-lookup-cost).

## Reproduce the measurements

```sh
cargo xtask text-calls --archive
cargo xtask text-speed --archive
```

Both commands replay saved results offline. We used [412 Amazon and IMDb
reviews](sentiment.md) and [67,257 June news titles](news.md), all
validation rows, with the original seed-42 models. We repeated each
review file 256 times and the news file twice per trial. These are
replays of the same data, not new quality measurements.

Apple M5 Pro, macOS 26.4.1, Rust 1.100.1, inference-only release build.
[Protocol, source, raw measurements and local commands](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#one-message-at-a-time).
