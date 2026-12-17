# Evaluate sparse recommendations

A shopper buys a mug, a plate and a tin of tea. Your search scores the
mug and a bowl at **3** each. Tea scores **−1**. The plate gets no score.
If you have three slots, does tea make the list?

<img class="tr-cover" src="assets/sparse-reports.webp" width="1200" height="400" alt="A goldfinch checks a receipt beside a red mug, yellow bowl and green tea tin. A chalk circle marks the missing plate.">

**Yes.** In a compressed sparse row (CSR), every stored score competes,
including a negative one. An absent item cannot win a slot. The plate
still counts as a purchase when you calculate recall.

## Try three shoppers

Run this [Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/sparse_reports.rs)
from the repository root. It needs no model or training data.

```sh
{{#include ../design/start.txt:sparse_reports}}
```

| Row | Suggestions, best first | Later purchases | Recall@3 ↑ |
| ---: | --- | --- | ---: |
| 0 | Mug, bowl, tea | Mug, plate, tea | 2/3 |
| 1 | Jug | None | Skipped |
| 2 | None | Bowl | 0/1 |

The mug wins the tie because its item ID is smaller. It’s a **repeat**:
shopper 0 bought one earlier. The tea is a **first-time hit**. With
two slots, only the mug matches. With three, mean recall doubles from
**16.7% to 33.3%**: `(2/3 + 0/1) ÷ 2`. The fourth slot stays empty.

Why does the example print **4 / 5** products shown at three slots?
The jug counts toward [catalog coverage](ranking.md#how-much-of-the-catalog-appeared)
even though shopper 1 had no later purchase. Shopper 2, who bought
something but got no suggestions, still counts toward recall.

## Choose a Rust report

Build one matrix for the scores and one for all later purchases.
Match both the row order and the product IDs. Add the earlier history
if you want to distinguish repeat purchases from new ones.

```rust,ignore
use tabrivet::matrix::CsrMatrix;

{{#include ../examples/sparse_reports.rs:scores}}
```

Each triplet is `(row, product, value)`. `from_triplets` adds duplicate
coordinates and drops zeros. Store labels as integer grades **1–31**.
You need at least one positive label across the whole matrix. Any stored
entry in `past` marks a product the shopper has seen.

| Question | Call on `scores` | Read |
| --- | --- | --- |
| How good is the ranking? | `report_shortlists(&bought, &cutoffs)` | `at_k` for [six ranking metrics ↑](ranking.md#compare-shortlist-lengths) |
| Which products got shown? | `report_recommendations(&bought, &cutoffs)` | `ranking` and `exposure` for counts and coverage |
| Which hits were new? | `report_discovery(&past, &bought, &cutoffs)` | `recommendations` and `at_k` for [repeat and first-time hits](ranking.md#did-the-list-find-anything-new) |

To inspect individual queries, append `_by_query` to `report_shortlists`
or `report_discovery` and supply a callback. You get each labeled row
in its original position, then each requested cutoff in increasing order.

```rust,ignore
let mut misses = Vec::new();
scores.report_shortlists_by_query(&bought, &[3], |row, s| {
    if s.hits == 0 { misses.push(row); }
})?;
assert_eq!(misses, [2]); // no call for unlabeled row 1
```

### See the suggestions and their scores

Use `rank_each` to read the best three pairs for each shopper. The
callback borrows one row at a time. Return an error to stop early.

```rust,ignore
{{#include ../examples/sparse_reports.rs:stream}}
```

```text
Shopper 0: [(0, 3.0), (2, 3.0), (3, -1.0)]
Shopper 1: [(4, 2.0)]
Shopper 2: []
```

The callback sees **every** shopper, even when the row is empty.
Unlike `top_k`, which builds a new matrix of positive scores,
`rank_each` includes negative scores and returns pairs in display order.
Use `k` from 1 to 65,536. The same buffer holds up to `2 × k` pairs
plus spare capacity, even for a row with millions of scores.

### When the display order is already known

A [reranker](candidates.md#send-only-retrieved-rows-to-ranknet) might
reorder the results, hide items or break ties differently. Pass the
**actual list of IDs** for each shopper, including empty lists.

```rust,ignore
use tabrivet::ranking::report_discovery;

{{#include ../examples/sparse_reports.rs:lists}}
```

This also works when a score of exactly zero must participate. The
list functions check **every** ID for duplicates and bounds, even below
the last requested position. To inspect the original score order yourself,
use `scores.ranked_columns()`. The underlying `scores.row(i)?` is sorted
by column ID instead.

## How much heap does a report use?

We evaluated the same [Online Retail recommendations](buyer-bm25.md)
two ways. **Lists** sorts each row and returns a vector of IDs, one
shopper at a time. **Direct CSR** borrows the scores and reuses its
buffers across shoppers. The CSR format already guarantees unique IDs
within bounds.

Start with **2,877 · October**, **BM25**, **1 to 50**. Switch from
**Allocated bytes** to **Retained bytes**. Where did the saving go?

<div class="tr-response" data-sparse-reports role="group" aria-label="Compare heap use for lists and direct CSR on the same sparse recommendations" hidden>
<template><!--
{{#include ../design/sparse-reports.json}}
--></template>
</div>

| Evaluation cost ↓ | Lists | Direct CSR |
| --- | ---: | ---: |
| Bytes allocated over the whole call | 826,446 | 148,190 |
| Heap requests | 3,624 | 18 |
| Bytes still held by the report | 8,000 | 8,000 |

Most of the saving was temporary work. Both reports keep the same
three arrays for ranking, exposure and discovery. Choose **10 and 50**
instead. With two lengths instead of 50, those arrays hold just
**320 bytes** in total on this machine. Cumulative allocation counts
each request, even if the program frees the bytes before returning.
It does not measure peak RAM or elapsed time.

<div class="tr-figures">
<img src="assets/benchmark-sparse-reports-allocated.svg" alt="Cumulative allocation in KiB, lower is better. Direct CSR used 17.19 KiB on 128 products and 144.72 KiB on 2,877. Lists used 414.58 to 807.08 KiB.">
<img src="assets/benchmark-sparse-reports-requests.svg" alt="Heap requests, lower is better. With BM25 and all 50 lengths, direct CSR made 14 or 18 requests, compared with 2,938 to 3,624 for lists.">
</div>

<details>
<summary>All 16 comparisons · Lists → Direct CSR</summary>

**Study** asks for 10 and 50. **Sweep** asks for every length from
1 through 50 in one call. Each window covers 61 days starting on
1 August (day 243) or 1 October (day 304), 2011.

{{#include ../design/sparse-reports.md}}

</details>

### What changes on longer rows?

Ask for 1–64 distinct cutoffs in 1–65,536. Let `m` be the largest
cutoff or ten, whichever is greater. This keeps the standard NDCG@10
and MRR@10 summaries available even if you only asked for three.

For rows longer than `m`, the direct method keeps up to `2 × m` score
pairs while selecting the winners, then sorts the best `m`. It reuses
up to `m` IDs and grades, plus spare capacity. Exposure also stores
the best rank of each distinct product shown through the largest
requested cutoff. The report counts **every** supplied score, even on
long rows.

For a shopper with no later purchase, `report_shortlists` reads only
the score row’s start and end offsets. The difference tells it how many
scores to count. Reports with exposure still select the suggestions
that shopper would see, through the largest requested cutoff.

Both workloads in the heap study above asked for 50 and had at most
50 scores per row. Both paths sorted each full row. To see what
happens when only the first ten matter, try the next comparison.

[Reproduce the heap study](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/retail-runner.md#measure-sparse-reports)
· [Rust API source](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/src/ranking/shortlists.rs)

## How long does a report take?

For **3,602 shoppers**, a discovery report took **19.686 ms** with
Lists and **4.841 ms** with direct CSR. The same suggestions reached
the same people. One call measured four list lengths: 1, 3, 5 and 10.
These times start with the October [buyer BM25](buyer-bm25.md)
scores in memory.

Keep **2,877** products and **Full** scores. Switch from **Discovery**
to **Ranking**. Both count **778,916** scores. Why can Ranking skip
reading **300,039** of them?

<div class="tr-response" data-prefix-reports role="group" aria-label="Compare full reports from ranked lists and sparse scores by catalog, score depth and round" hidden>
<template><!--
{{#include ../design/prefix-reports.json}}
--></template>
</div>

Of 3,602 shoppers, **1,706** bought something in the next 61 days.
Ranking needs only their **478,877** scores to measure relevance.
For the other 1,896 shoppers, CSR counts scores from row lengths.
Discovery needs to know which products **everyone** saw, just as the
jug counted in the three-shopper example.

Now switch to **Ten**. These rows already contain the ten highest
scores. **Full** keeps up to 2,117 per shopper. At ten slots, both
give the same **3,500 hits** (2,946 repeats and 554 first-time
purchases), **1,431 distinct products** and **0.228353 NDCG ↑**.
The matrix itself takes **316,984 bytes** for Ten versus **6,260,152**
for Full. Keep the longer rows if you plan to change the order or
show more suggestions later.

<div class="tr-figures">
<img src="assets/benchmark-prefix-ten-warm.svg" alt="Warm report time with ten scores per shopper, lower is better. On 2,877 products, Discovery took 1.943 ms with Lists and 1.631 ms with CSR.">
<img src="assets/benchmark-prefix-full-warm.svg" alt="Warm report time with all scores, lower is better. On 2,877 products, Discovery took 19.686 ms with Lists and 4.841 ms with CSR.">
</div>

The scales differ. Compare the printed values. On **Full**, **Discovery**
and **2,877** products, switch to **p99**. Even near the slow end,
the time per report fell from **20.032 to 5.002 ms**. Now select
**Peak RAM**. Both processes used about **17.65 MiB**, including
preparation. The big drop in bytes allocated during a report
(3,244,346 → 70,830) saved temporary work, with a **40 KiB increase**
in the median paired peak.

<details>
<summary>All eight comparisons · time, peak RAM and heap use</summary>

One call evaluates **all shoppers** at 1, 3, 5 and 10. Each process
prepares its own scores and makes a first call before 200 warm calls.
For **p99**, take the 198th fastest of 200 in a separate process.
**Process wall** and **peak RAM** include preparation and checks.
All times and peaks are medians of six processes per method.
**Paired Δ** takes CSR minus Lists in each round, then the median.
It can differ from subtracting the two displayed medians.

<div class="tr-figures">
<img src="assets/benchmark-prefix-ten-p99.svg" alt="Report p99 with ten scores per shopper, lower is better. On 2,877 products, Discovery fell from 2.025 to 1.692 ms.">
<img src="assets/benchmark-prefix-full-p99.svg" alt="Report p99 with all scores, lower is better. On 2,877 products, Discovery fell from 20.032 to 5.002 ms.">
<img src="assets/benchmark-prefix-ten-peak.svg" alt="Peak RAM with ten scores per shopper, lower is better. On 2,877 products, Discovery used 17.666 and 17.635 MiB.">
<img src="assets/benchmark-prefix-full-peak.svg" alt="Peak RAM with all scores, lower is better. On 2,877 products, Discovery used 17.646 and 17.652 MiB.">
</div>

{{#include ../design/prefix-reports-costs.md}}

The following counters come from separate processes. The matrix is
already in memory when counting starts. **Allocated** includes
temporary work. **Retained** counts only the finished report.

{{#include ../design/prefix-reports-heap.md}}

</details>

```sh
cargo xtask prefix-reports --archive
```

[Reproduce the study on Ubuntu 24.04](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/retail-runner.md#check-the-top-ten-on-long-rows)
· [Timing protocol](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/prefix-reports-protocol.md)
· D. Chen (2015), [Online Retail](https://doi.org/10.24432/C5BW33),
UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
