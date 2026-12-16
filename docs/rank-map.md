# Where is the second bookmark?

Two lists each contain five books. Both start with a book the reader
likes. In one list the other book is **fifth**. In the other it is
**second**. Which list would you show?

<img class="tr-cover" src="assets/rank-map.webp" width="1200" height="400" alt="A blue cat reaches for a red bookmark. A second red bookmark marks the last book on the shelf.">

If one good suggestion is enough, the lists tie. **Mean reciprocal rank
(MRR) ↑** only looks at the first match. **Mean average precision (MAP) ↑**
rewards finding *each* match early. If the reader has a clear favorite,
**NDCG ↑** can give that book extra credit.

## Move the second bookmark

The reader gave **The Atom** a grade of 3 and **Canvas** a grade of 1.
Any positive grade counts as a match. Set **Second match** to rank 2.
Then put **Canvas** first. Which score changes when the two books swap?

<div class="tr-response tr-paired" data-bookmarks role="group" aria-label="Move the two marked books and calculate average precision" hidden>
<template><!--
{{#include ../examples/shelf/bookmarks.csv}}
--></template>
</div>

| First five grades | Reciprocal rank ↑ | AP@5 ↑ | NDCG@5 ↑ |
| --- | ---: | ---: | ---: |
| 3, 0, 0, 0, 1 | 1 | 0.70 | 0.9680 |
| 3, 1, 0, 0, 0 | 1 | 1.00 | 1.0000 |
| 1, 3, 0, 0, 0 | 1 | 1.00 | 0.7098 |

**Calculate average precision (AP)** for the first row:

1. At position 1, the first book is a match: precision **1/1**.
2. At position 5, two of the first five are matches: precision **2/5**.
3. Add the two values and divide by two: **(1 + 0.4) / 2 = 0.70**.

For AP@k the divisor is the smaller of **k** and the **total number
of relevant items**. In that first row, AP@1 is 1. AP@3 drops to 0.5:
there is still only one match in view, but now there is room for both.
AP@5 recovers to 0.70. A longer list can score less.

Average AP over queries to get MAP. Every query with a positive grade
counts once. A search that returns nothing for such a query gets zero.
Queries with no positive grade appear in `skipped_zero_gain` and stay
out of all six averages. A report needs at least one eligible query.

## Score a CSV without fitting

Run the first two commands to compare the `score` and `together` columns
of [the same five rows](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/shelf/bookmarks.csv).
Read `at_k` in increasing order of `k`. In the first report `map` is
**1, 0.5, 0.7**. In the second it is **1** at five.

```sh
{{#include ../design/start.txt:bookmarks}}
```

The last command runs [lesson 34](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/bookmarks.ipynb).
Try `second = 3` in step 2. In step 3, remove a book during retrieval:
if the only result is **The Atom**, precision@5 is 1, but recall@5
and AP@5 are both **0.5**. Use the
[full sparse labels and the returned item IDs](ranking.md#count-retrieval-misses)
when search can miss items. Scoring only the surviving rows hides the miss.

### Keep predictions aligned

For a model that exports only scores, keep the labels and scores in
separate files. This example uses 238 restaurant ratings from 28 diners:

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/marked
cargo tabrivet predict runs/marked/best.safetensors examples/restaurants/validation.csv -o runs/marked/scores.csv
cargo tabrivet score-ranking examples/restaurants/validation.csv \
  --group diner --target rating --scores runs/marked/scores.csv
```

`predict` writes one score per candidate in input order. Use the complete
file, including low scores. `recommend` returns a sorted shortlist and
cannot substitute for that file. The notebook checks all six metrics
against direct evaluation. For seed 42, **23** diners contribute:
MAP@10 is **0.89914** and MRR@10 is **0.94565**.

- Keep all rows for each query together, in ascending **text** order of
  the trimmed query ID (`"10"` precedes `"2"`). Use UTF-8 CSV with a
  header. Every row must have every column. Grades are integers from 0
  to 31; larger finite scores come first. Exact ties keep input order.
- By default, two files pair by **row position**. Different lengths fail,
  but equal lengths cannot prove alignment. If both files carry a unique
  candidate key, pass `--row-id key`. It compares nonblank IDs exactly,
  including whitespace. It neither joins nor checks uniqueness.
- `--score name` chooses another score column. `--top-k 1,5,20` sets
  the requested lengths. The default is `1,3,5,10`. Top-level
  `ndcg_at_10` and `mrr_at_10` always refer to ten.
- Keep `input_sha256` and `scores_sha256` with each result to identify
  the files you scored. The second hash is null for a combined CSV.

### Rust SDK

`RankingCsv` also works in an inference-only build. For a combined file,
leave `scores` unset. For two files:

```rust,ignore
use std::path::Path;
use tabrivet::RankingCsv;

let mut csv = RankingCsv::new("diner", "rating");
csv.scores = Some(Path::new("runs/marked/scores.csv"));
let result = csv.report(Path::new("examples/restaurants/validation.csv"), &[3, 10])?;
for s in result.report.at_k {
    println!("MAP@{} ↑ {:.5} · MRR ↑ {:.5}", s.k, s.map, s.mrr);
}
```

If scores arrive from another library or a database, push each row as
it arrives. A query can span batches. Invalid rows leave the accumulator
ready for a corrected row.

```rust,ignore
use tabrivet::RankingScores;

let mut stream = RankingScores::new(&[1, 3, 5])?;
for (grade, score) in [(3, 5.), (0, 4.), (0, 3.), (0, 2.), (1, 1.)] {
    stream.push("16", grade, score)?;
}
let report = stream.finish()?;
assert_eq!(report.at_k[2].map, 0.7);
```

`push` accepts a trimmed query ID of 1–256 UTF-8 bytes without control
characters, a `u8` grade and a finite `f64` score. `-0.0` and `0.0` tie.
Choose 1–64 distinct cutoffs from 1 to 65,536. The scorer retains at most
`max(10, largest cutoff)` ranked entries plus a 32-grade histogram,
even for a query with a million candidates.

## Compare the same predictions

Start with **Restaurants → Test → MAP**. Switch the metric to **MRR**,
then **NDCG**. Now change **Exact ties** to **Later first**. Reversing
a tie includes the whole tied block, even when it extends past the cutoff.

<div class="tr-response tr-paired" data-rank-map role="group" aria-label="Compare six ranking metrics for three models, including exact ties" hidden>
<template><!--
{{#include ../design/rank-map-view.json}}
--></template>
</div>

<div class="tr-figures">
<img src="assets/benchmark-rank-map.svg" alt="Test MAP at ten, higher is better. Uniform leads on Retail and Restaurants, XGBoost on Microsoft Web.">
<img src="assets/benchmark-rank-map-reversed.svg" alt="After reversing ties, the same methods lead. All three restaurant scores drop. Values follow.">
</div>

These are **test means at ten** over seeds 42, 7 and 123. Δ MAP is
later-first minus earlier-first, calculated before rounding.

{{#include ../design/rank-map-quality.md}}

- **Restaurants:** All three found at least one positive for all 26
  eligible diners. XGBoost led on the first match and graded relevance.
  Uniform led on MAP by **0.007529** over XGBoost. Reversing its ties
  moved Uniform’s MAP by **−0.039436**, over five times the original
  gap. [See one diner’s tied venues](rank-weighting.md#follow-a-lunch-bag).
- **Online Retail:** Swap reached more buyers than Uniform (hit rate
  **0.837826 vs 0.833224**), but Uniform found purchases earlier on
  average. At one, MAP is exactly the hit rate.
- **Microsoft Web:** Each visitor has one hidden visit. If it appears at
  rank 3, both AP and reciprocal rank are ⅓. If it never appears in the
  list, both are zero. **MAP equals MRR** at every cutoff here.

<details>
<summary>Validation and test MAP at all four list lengths</summary>

{{#include ../design/rank-map-cutoffs.md}}

</details>

### What was held fixed?

We replayed the original [RankNet and XGBoost comparison](rank-weighting.md#what-went-into-each-list).
All 27 fits used the same training-only transformations within each
dataset. Uniform weights training pairs equally. Swap emphasizes pairs
that affect the top ten. Both used one width-16 residual block.
XGBoost 3.4.1 used `gbtree`, CPU histograms and `rank:ndcg`.

| UCI dataset | Inputs | Validation: eligible / all | Test: eligible / all |
| --- | --- | ---: | ---: |
| [Online Retail](retail.md) | 12 channels from earlier purchases, popularity, text and co-purchases | 1,161 / 2,920 | 1,521 / 3,351 |
| [Microsoft Web](msweb.md) | 16 channels including text and co-visits | 3,398 / 3,398 | 3,453 / 3,453 |
| [Restaurants](ranking.md#rank-restaurants-for-new-diners) | 38 channels from diner preferences and venue attributes | 23 / 28 | 26 / 28 |

Retail uses later purchase windows, Web uses separate visitors and
Restaurants keeps diners together. The original choice by mean
validation NDCG@10 was **Swap on Retail, Uniform on Web and Restaurants**.
No method was selected again. The [original recommendation rule](rank-weighting.md#did-the-improvement-repeat)
kept Uniform on all three.

## Time and memory

The same Rust command read and scored each pair of CSVs. The model name
identifies who produced the scores. For example, checking Uniform’s
**1,004,991** Web test rows took a median **170.523 ms**, or **172.555 ms**
including process startup and exit. Median peak RAM was **3.656 MiB**.

<div class="tr-figures">
<img src="assets/benchmark-rank-map-time.svg" alt="Median scoring milliseconds per test export, lower is better. Web took about 170 ms, Retail 69 ms and Restaurants 0.15 ms.">
<img src="assets/benchmark-rank-map-ram.svg" alt="Median peak RAM per test export, lower is better. All nine medians were between 3.64 and 3.66 MiB. Values follow.">
</div>

{{#include ../design/rank-map-costs.md}}

Scoring includes opening, hashing and parsing the files and calculating
all six metrics. Wall time also includes startup and output. Peak RSS
covers the whole process through exit. Each column reports its own
median over three fresh processes. See [original serving times and peak
RAM](rank-weighting.md#time-one-query) for the cost of making predictions.

### When a query ID repeats

Each Retail list has **128 products**. The first row introduces a
31-byte query ID. The next 127 repeat it exactly. `RankingScores::push`
now recognizes that same ID without trimming it and checking each
character again. It still checks every grade and score. A padded spelling
uses the full checks, so `" a "` and `"a"` still form one query.

**Does this help when you also have to read the files?** We timed
two builds on the *same* Uniform seed 42 test predictions. With the
original two Retail files, wall time fell from **96.605 to 87.199 ms**.
Reuse was faster in all six pairs. On Web, IDs are only six bytes long
and reuse won **three of six**. Compare within this experiment: the
earlier three-seed numbers above used a different run and build.

<div class="tr-figures">
<img src="assets/benchmark-rank-ids-wall.svg" alt="Two-file wall time ↓ in ms. Retail 96.605 to 87.199, Microsoft Web 206.766 to 205.121, Restaurants 3.154 to 3.155.">
<img src="assets/benchmark-rank-ids-ram.svg" alt="Two-file exit peak RAM ↓. Medians were 3.73 to 3.79 MiB. The largest median paired increase was 32,768 bytes.">
</div>

**What if the rows are already in memory?** On Retail the Rust
accumulator went from **36.49 to 119.10 million rows/s**. This measures
scoring, without loading or parsing. A synthetic file with one candidate
per query gives reuse no chance to help: the paired median scoring cost
**rose 4.26%**. All scores and counts matched in every process.

<div class="tr-figures">
<img src="assets/benchmark-rank-ids-rate.svg" alt="SDK throughput ↑ in million rows per second: Retail 36.49 to 119.10, Web 79.38 to 185.19, Restaurants 40.18 to 54.08, singletons 25.82 to 24.49.">
<img src="assets/benchmark-rank-ids-sdk-ram.svg" alt="SDK process peak RAM ↓ includes the preloaded inputs. Web reached 62 MiB in both builds. All median paired changes were within 16,384 bytes.">
</div>

<details>
<summary>All 11 comparisons · time, throughput and RAM</summary>

**Two files** reads the complete labeled CSV and a score export.
**One file** reads just ID, grade and score together. Both stream a
single pass. **SDK** repeats the preloaded rows for the indicated number
of passes. The scoring timer includes a fresh accumulator per pass.
Wall time and peak RAM include loading the file and checking the results.
If you need to score a file once, the streaming modes avoid keeping the
rows in memory.

{{#include ../design/rank-ids-time.md}}

**M rows/s** is the row count across passes divided by median scoring
time in seconds, in millions. Each arrow compares separate medians.
Each Δ is the median of the six **within-pair** changes, followed by the
number of strict wins. For example, the two-file Restaurants scoring
median rose, even though four individual pairs got faster.

{{#include ../design/rank-ids-ram.md}}

</details>

Run `cargo xtask rank-ids --archive` to check the 154 process records,
including the 22 warm-ups excluded from the measurements.
[Protocol, matched builds and original files](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#repeated-ranking-ids).

## Reproduce the numbers

```sh
cargo xtask rank-map --archive
cargo xtask rank-map --archive --json > map.json
```

Replay uses the archived grades and tie blocks, so it needs neither
trained models nor the XGBoost library. Across the **54** original
exports, including repeated labels, we scored **25,176,951 rows** in
**118,602 queries**. Of those queries **86,238** were eligible. A
separate full sort of the original scores matched all counts and scores
for both orders. In **620** lists a tie crossed position ten.

We measured serially on an Apple M5 Pro, macOS 26.4.1, Rust 1.100.1,
release `--no-default-features`. [Protocol and links to Recommenders
and CatBoost](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/rank-map-protocol.md)
· [Measurements and replay checks](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#mean-average-precision-at-four-cutoffs)
· [Data and licenses](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md).

When comparing libraries, align the relevance boundary, candidates,
tie order and eligible queries. Recommenders `map_at_k` and CatBoost AP
use the same divisor for these complete lists. [Binary classifier
average precision](classification.md) groups tied scores and measures
one precision–recall curve across rows.
