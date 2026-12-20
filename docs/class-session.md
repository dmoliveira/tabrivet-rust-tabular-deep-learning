# Suggest three news sections

All three networks put `news` **fourth** for visitor 27,243. Give the
reader only three links and every network misses. Average the scores
first and `news` takes third place. It was the reader’s next request.

<img class="tr-cover" src="assets/newsstand.webp" width="1200" height="400" alt="A nuthatch looks from a stack of newspapers to three sections marked with a globe, a sailboat and a rocket.">

Here’s how to [make that list in Rust](#reuse-one-list-in-rust) and
[measure what it costs](#count-heap-requests). The model decides which
sections to show. The Rust API lets you keep the list or borrow it until
you score the next reader.

## Follow one reader

Start with **visitor 13**. Compare **Seed 42**, **Seed 7** and
**Seed 123** with **Mean**. Keep three suggestions. Which section takes
the last place? Then show six to see where each network ranked it.

<div class="tr-response" data-section-lists role="group" aria-label="Compare next-section probabilities for five validation visitors" hidden>
<template><!--
{{#include ../design/section-lists.json}}
--></template>
</div>

The first five requests were `business → business → business → sports → sports`.
Every network put `sports` first and `business` second. They disagreed
on the third slot. Here are the contenders, in percent:

| Section | Seed 42 | Seed 7 | Seed 123 | Mean |
| --- | ---: | ---: | ---: | ---: |
| news | **1.337** | 0.316 | 0.919 | 0.857 |
| frontpage | 0.719 | **0.786** | 0.455 | 0.653 |
| local | 1.044 | 0.493 | **0.972** | 0.836 |
| tech | 1.263 | 0.588 | 0.751 | **0.867** |

`tech` ranked **4, 6 and 6**. Its average beat the other three averages.
Combining only the three shortlists would have discarded it. Instead,
average the three probabilities **for each of the 17 sections**, then
rank the results. A partial list keeps its share of the full distribution.
The display rounds after ranking.

Visitor 13 stayed in `sports`. For **173** readers, the mean added a
section missing from all three shortlists. **Five** actually chose that
section, starting with visitor **27,243**. Try that reader with four
suggestions, then switch back to three.

{{#include ../design/section-examples.md}}

Rows are numbered from 1 in the validation CSV. These are the first
examples of each change: a new suggestion, a correct new suggestion,
and the first top-three gain and loss for each comparison. Both methods
first gain a hit at visitor 75.

## Does averaging help?

On the same **37,053 validation visitors**, the mean gained **40** correct
first choices but lost **11** hits at three. A higher top-one score
doesn’t tell you whether three links work better.

- **Solo** is one [MSNBC network](clicks.md), seed 42. **Mean** averages
  three independent fits of that recipe, in seed order 42, 7, 123.
- **XGBoost 3.4.1** is the [tree comparison](suffix.md) on the same
  fitted inputs. All three seeds produced identical scores. We count
  the first one once. It had the most hits at both cutoffs overall.
- **Stay** means requests five and six were for the same section.
  **Switch** means they differed. You learn which group a reader
  belongs to only **after** making the prediction.

{{#include ../design/section-quality.md}}

**Hits ↑** count readers whose next section appears in the list.
**Log loss ↓** penalizes low probability on the actual section.
**Brier ↓** sums squared errors across all 17 probabilities for each
reader, then averages across readers. Lower is better for both errors.

On switches, Mean improved log loss but made Brier worse. It fixed **205**
top-three misses and lost **216** hits. On stays, six fixes and six losses
cancelled out. So the entire net loss at three came from switches.

<div class="tr-figures">
<img src="assets/benchmark-section-fixed.svg" alt="New hits versus Solo, higher is better. At three, Mean added six stays and 205 switches. XGBoost added nine stays and 466 switches.">
<img src="assets/benchmark-section-lost.svg" alt="Lost hits versus Solo, lower is better. At three, Mean lost six stays and 216 switches. XGBoost lost six stays and 417 switches.">
</div>

<details>
<summary>Every gain and loss against Solo</summary>

Each fix counts a reader Solo missed. Each loss counts a reader Solo
got right. Start from Solo’s hits, add fixes and subtract losses.

{{#include ../design/section-pairs.md}}

</details>

These visitors helped select the training epochs. This is a validation
comparison, separate from the [held-out results](clicks.md).
Replay the saved scores and the allocation checks without training:

```sh
cargo xtask class-session --archive
```

## Reuse one list in Rust

From the checkout, fit the three classifiers in a new folder. The
[example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/class_session.rs)
prints the guesses for one visitor and counts hits across validation.
Change `13` to `27243` to see the fourth-place example.

```sh
cargo tabrivet tune examples/msnbc/next.yaml --grid examples/ensemble.yaml --run runs/newsstand
cargo run --locked --release --no-default-features --example class_session -- runs/newsstand/trial-001 13
```

```text
Validation visitor 13 · next: sports
Seed 42: sports 77.076% business 15.625% news 1.337%
Seed 7: sports 83.806% business 10.357% frontpage 0.786%
Seed 123: sports 79.485% business 14.358% local 0.972%
Mean: sports 80.123% business 13.447% tech 0.867%
```

Load the models once with `Ensemble::load`. Create one `ClassSession`
per caller. Here `line` is a reusable CSV record. The first five fields
are category strings, the next four are [counts](clicks.md#what-did-the-model-learn-from).
Field 9 is the answer. Only read it to check the result.

```rust,ignore
fn show_first(models: &tabrivet::Ensemble, mut file: csv::Reader<std::fs::File>)
    -> anyhow::Result<()>
{
    use tabrivet::Row;
    let mut line = csv::StringRecord::new();
    let mut mean = models.class_session(3)?;
    while file.read_record(&mut line)? {
{{#include ../examples/class_session.rs:session}}
        println!("First choice: {}", guesses[0].class);
    }
    Ok(())
}
```

`guesses` borrows the session. Use `guesses.to_vec()` to save one
exceptional list. If you need them all, use
[`top_classes_batch`](classification.md#choose-a-shortlist-by-input)
or [keep one list per distinct input](row-groups.md#try-it-in-rust).
For a file, `top_classes_csv` can write the lists directly.

### Choose a session input

Start with `model.class_session(k)?`, `scaled.class_session(k)?` or
`models.class_session(k)?`. Choose `k` from one through the class count.
A binary model has two classes. The [calibrated view](classification.md#adjust-the-probabilities)
changes the probabilities while preserving the original order.

| Input | Call |
| --- | --- |
| One raw `Row` | `session.top_classes(row)?` |
| A slice of rows | `session.for_each(&rows, visit)?` |
| [Transformed dense matrix](predict.md#export-and-reuse-network-inputs) | `session.for_each_transformed(&dense, visit)?` |
| [CSR matrix](sparse-inputs.md) | `session.for_each_sparse(&csr, visit)?` |
| [Hidden vectors](embedding-reuse.md) from one network | `session.for_each_embedding(&vectors, visit)?` |

For example, count how often a particular section comes first:

```rust,ignore
let mut session = models.class_session(3)?;
let mut news_first = 0usize;
session.for_each_sparse(&csr, |i, guesses| {
    news_first += usize::from(guesses[0].class == 1);
    if i == 0 {
        println!("First reader: {guesses:?}");
    }
    Ok(())
})?;
```

The callback gets a zero-based row number and exactly `k` entries.
Rows arrive in order. An invalid row, model error or callback error
stops that call. Earlier callbacks still count. You can reuse the
session immediately. Observe the same [batch limits](predict.md#use-the-rust-api)
as for owned results. Matrix inputs must use the exact fitted profile.
An all-zero CSR row still gets a prediction.

The session runs serially on the packed CPU kernel, even with a pool.
Use resident models. A [streamed ensemble](ensemble.md) can use the
owned methods instead. A single network ranks original logits, even
when probabilities round to a tie. Multiple members rank unadjusted
mean probabilities. Exact ties in the ranking score favor smaller IDs.

## Count heap requests

Start with **MSNBC · Mean → Direct · 1**. For each reader, **Owned**
returns a new vector. **Session** reuses its list. Both return the
same three IDs and the same `f64` probability bits.

<div class="tr-response" data-class-allocations role="group" aria-label="Compare cumulative heap allocations for owned and borrowed lists" hidden>
<template><!--
{{#include ../design/class-allocations.json}}
--></template>
</div>

| One pass over 37,053 readers | Owned | Session including setup |
| --- | ---: | ---: |
| Allocated bytes ↓ | 40,017,240 | 876 |
| Heap requests ↓ | 407,583 | 9 |

**Owned** requested 1,080 bytes per reader, including temporary storage.
It released each answer before moving on. **Session** requested 876
bytes once, then none while scoring. These are cumulative counts.
The process that ran **both** APIs peaked at **87.52 MiB**, including
models, inputs and reference answers.

Try **Spambase · Scaled**. This [shared classifier](shared-temperature.md)
already uses inline scratch. An owned first choice needs just **16 bytes**
directly, compared with **900** to start a session. For a single message
the owned call asks for fewer bytes. Across 425 messages the session wins.
Switch from **Dense · 32** to **Dense · 512**. The owned batch count
falls from 14 to one. The 425 individual lists still need storage.

<div class="tr-figures">
<img src="assets/benchmark-class-requests.svg" alt="Heap requests for Scaled Spambase, lower is better. Direct, Dense 32 and Dense 512 use 425, 439 and 426 with Owned. Session uses seven each.">
<img src="assets/benchmark-class-bytes.svg" alt="Allocated bytes, lower is better. Owned uses 6,800 directly or 17,000 in dense batches. Session uses 900 including setup.">
</div>

**Rows** and **Direct** include encoding. **Dense** and **CSR** start
after transformation. Scaled uses separate selection files: **425**
messages and **364** digit images. Compare Owned and Session on the
same input. Each of the 80 comparisons used fewer requests and bytes
over a full pass with Session, including its setup.
[Time the same requests](class-speed.md#time-the-same-list) on a
separate host, with each API in its own process.

<details>
<summary>All 80 comparisons · Owned → Session</summary>

Both columns count a complete warmed pass. Requests include allocations
and resizes. The first and warmed session passes both made zero requests
after setup.

{{#include ../design/class-allocations.md}}

</details>

### Size a caller

`session.buffer_bytes()` reports the capacity of its reusable heap
buffers. Add `std::mem::size_of_val(&session)` for the value itself
(280 bytes here). Count the model, your inputs, any saved answers and
allocator overhead separately.

<div class="tr-figures">
<img src="assets/benchmark-class-buffers.svg" alt="Session heap capacity, lower is better. From 724 bytes for Solo MSNBC to 1,632 for Mean Digits.">
<img src="assets/benchmark-class-peak.svg" alt="Whole process peaks, lower is better. Measurements cover both APIs and setup, from 4.80 MiB for Scaled Spambase to 87.52 MiB for Mean MSNBC.">
</div>

`session.packed_weight_bytes()` is zero for native Rust. With `torch`,
load on CPU. Overlapping sessions on the same predictor share any extra
packed weights. Count that payload once. LibTorch batch operations can
round close scores differently.

Run `cargo doc --locked --no-default-features --no-deps --lib` and open
`target/doc/tabrivet/struct.ClassSession.html` for the full SDK reference.
See the [measurement procedure and raw records](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#class-shortlist-sessions)
to check the models or collect a local comparison.
