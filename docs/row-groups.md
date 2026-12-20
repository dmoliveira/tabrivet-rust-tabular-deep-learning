# Can two readers share a list?

Readers 14 and 25 both visited the front page five times. The same
three suggestions make sense for both: **frontpage, news, business**.
Reader 14 went to **opinion**. Reader 25 stayed on **frontpage**.
That’s one list, two readers and **one hit**.

<img class="tr-cover" src="assets/broadsheet.webp" width="1200" height="400" alt="A nuthatch and a goldfinch read a single sheet with a globe, a sailboat and a rocket.">

If you need to look up any reader’s suggestions later, you can keep
one list per distinct history. For all **37,053** MSNBC readers in
one [sparse batch](sparse-inputs.md), we stored **8,002 lists**.
The answers took **64.89% less heap space**, including the two arrays
that tell us which list belongs to whom.

If you use each list immediately, [borrow one at a time](class-session.md#reuse-one-list-in-rust)
instead. If you edit each reader’s list separately, keep independent
[owned lists](classification.md#choose-a-shortlist-by-input).

## Compare the batches

**All rows** scores every row and keeps a list for each. **Grouped**
scores each distinct input once per batch. Both return every list in
file order, with identical class IDs and probabilities.

1. Start with **MSNBC → CSR → Whole file**. Switch from **Retained bytes**
   to **Allocated bytes**. How much memory did Rust request over the pass?
2. Change only the input to **Dense**. The lists still take the same
   space. Which other cost changed?
3. Try **32** rows with **Retained bytes**. Why does Grouped now take
   more space? Try **Digits**, where no two inputs match.

<div class="tr-response" data-row-groups role="group" aria-label="Compare all rows and grouped lists by dataset, input, batch size and measure" hidden>
<template><!--
{{#include ../design/row-groups.json}}
--></template>
</div>

| MSNBC · whole file · CSR | All rows | Grouped | Reduction |
| --- | ---: | ---: | ---: |
| Rows scored ↓ | 37,053 | 8,002 | 78.40% |
| Scorer input bytes ↓ | 2,964,248 | 640,168 | 78.40% |
| Retained answer bytes ↓ | 2,667,816 | 936,584 | 64.89% |
| Allocated bytes ↓ | 15,266,860 | 5,092,096 | 66.65% |
| Heap requests ↓ | 37,068 | 8,026 | 78.35% |
| Top-three hits ↑ | 32,322 | 32,322 | Same |

The [three networks](class-session.md) average their probabilities
before ranking. Count a row once when it enters the ensemble.
At **512**, the same history can appear in several of the 73 batches.
The last call takes 189 readers and scores 141 different histories.

<div class="tr-figures">
<img src="assets/benchmark-groups-rows.svg" alt="Rows scored, lower is better for the same answers. Grouping 37,053 readers scores 32,007 histories at 32, 22,647 at 512 and 8,002 in one batch.">
<img src="assets/benchmark-groups-requests.svg" alt="CSR heap requests, lower is better. At 32, grouping increases requests from 54,423 to 55,129. At 512 they fall from 38,148 to 24,107 and for the whole file from 37,068 to 8,026.">
</div>

## Count what stays in memory

**Retained bytes** measure the largest answer still available for
lookup. On this 64-bit build, each top-three list costs 24 bytes
for a vector header plus 48 for three scores. With repeated inputs
we also keep one 8-byte index per reader and one per distinct history.

| Readers 97–128 | Calculation | Retained bytes ↓ |
| --- | --- | ---: |
| All rows | 32 lists × 72 | 2,304 |
| Grouped | 31 lists × 72 + (32 + 31) indices × 8 | 2,736 |

Saving one list frees 72 bytes. The indices cost 504. For this list
size, **more than one in five rows must be repeats** to save answer
space in a batch that uses indices. That means at least seven repeats
in 32 rows. This threshold says nothing about temporary storage.

With **no repeats**, Rust drops the indices and scores the original
matrix. Both methods retain exactly the same lists. Finding that out
still costs memory: on all 769 Digits rows the attempt added **37,912
allocated bytes** and **three heap requests**.

<div class="tr-figures">
<img src="assets/benchmark-groups-small.svg" alt="Largest retained answer in bytes, lower is better. At 32 rows Spambase rises from 1,280 to 1,744, Digits stays at 2,304 and MSNBC rises from 2,304 to 2,736.">
<img src="assets/benchmark-groups-control.svg" alt="Allocated KiB on Digits, lower is better. Grouping costs more at all three batch sizes, even though it never selects a smaller matrix.">
</div>

## Count the temporary work

**Allocated bytes** add up the bytes requested over a pass, including
temporary storage and growth when a buffer expands. **Heap requests**
count allocations and resizes. **Scorer input bytes** describe the
matrix presented to the networks. The caller also holds the original.

With repeated rows, Grouped builds a smaller matrix. Copying the 8,002
selected histories into **Dense** takes **3,296,824 bytes**. In **CSR**
the copy takes **640,168 bytes**: nine nonzero pairs per row plus one
offset per row and a final offset.

<div class="tr-figures">
<img src="assets/benchmark-groups-dense.svg" alt="Dense allocated MiB, lower is better. Grouped costs more at 32 and 512. In one whole batch the cost falls from 14.56 to 7.39 MiB.">
<img src="assets/benchmark-groups-csr.svg" alt="CSR allocated MiB on the same scale, lower is better. Grouped costs more at 32, less at 512 and drops from 14.56 to 4.86 MiB for the whole file.">
</div>

We asked for **at least 50% less on all three measures**: retained
answer bytes, allocated bytes and heap requests. Only whole-file
MSNBC CSR passed. Dense came close: allocated bytes fell **49.24%**.
The MSNBC process peaked at **93.36 MiB** across setup, verification,
both methods and all batches. That single peak can’t tell us which
method used less RAM. This experiment didn’t measure speed.

## Keep every label

Count a group as mixed if its readers chose different next sections.
Count all readers in it, including the first. Here’s what would go
wrong if you also copied the first reader’s answer:

| MSNBC batch | Mixed groups | Readers in them | Labels changed | False hit count | Actual hits ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 852 | 2,296 | 1,049 | 32,295 | 32,322 |
| 512 | 2,065 | 13,013 | 4,337 | 32,167 | 32,322 |
| Whole file | 1,954 | 29,672 | 12,731 | 30,873 | 32,322 |

The mixed group count can fall as batches grow. Two smaller groups
with the same history become one when both fit in the same batch.
Neither Spambase nor Digits has conflicting labels in these batches.

## Try it in Rust

Fit the [newsstand models](class-session.md#reuse-one-list-in-rust)
once. From the repository root, run the [grouped example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/class_groups.rs):

```sh
cargo run --locked --release --no-default-features --example class_groups -- runs/newsstand/trial-001 csr 37053
cargo run --locked --release --no-default-features --example class_groups -- runs/newsstand/trial-001 dense 32
```

The first run prints:

```text
Readers 14 and 25 share storage: true
Next sections: 4 and 0
37053 readers · calls: 1 · 8002 histories scored
Top 3 ↑ 32322/37053
```

`encoder` is the first network. All three share its fitted features.
Keep the target out of the input. The example reads field 9, the
actual next section, only when checking the suggestions.

```rust,ignore
{{#include ../examples/class_groups.rs:group}}
```

`lists.get(13)` and `lists.get(24)` borrow the same list in the
first batch. `lists.iter()` visits both readers. Use `lists.unique()`
to count stored lists. The [matrix budget](sparse-inputs.md#score-repeated-inputs-once)
covers the two index arrays and the selected matrix. It excludes
the temporary hash table, caller input, scorer and answers.

## Check all 18 comparisons

Each pair below reads **All rows → Grouped**. The first and warmed
passes matched exactly. The decision uses the warmed pass. A fallback
is a call where every input differs and Grouped uses the original
matrix. Each call ends before the next one starts.

<details>
<summary>Show all batch sizes, both formats, costs and process peaks</summary>

{{#include ../design/row-groups.md}}

</details>

Replay without training or downloading models:

```sh
cargo xtask row-groups --archive
cargo xtask row-groups --archive --json > row-groups.json
```

The [protocol](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/row-groups-protocol.md)
fixes the inputs, order and decision rule. The [benchmark record](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#retained-class-lists)
describes the three validation splits, build and checks for every batch.
