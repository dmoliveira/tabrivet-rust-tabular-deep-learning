# Which site area is missing?

A visitor saw **Support Desktop** and **Microsoft.com Search**. Which
other area did they visit that week? Pick from the 292 areas left.
The log records a set, so we can recover a missing visit but cannot
tell which visit came first.

<img class="tr-cover" src="assets/msweb.webp" width="1200" height="400" alt="Support and search cards on a vintage computer point to a hidden book.">

```sh
cargo playbook --only msweb
```

This offline Rust example fits [RankNet](ranking.md) and compares five
rules. Start with `msweb/ranking/ranked.csv` in the printed folder.
Each visitor gets ten suggestions. Look up the `item` IDs in
[areas.csv](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/msweb/areas.csv).
To build the features step by step, run `cargo notebooks msweb` or
[open lesson 13](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/msweb.ipynb).
Step 11 [splits each visitor’s vote](peer-votes.md) and compares two
networks on the same candidates. Change `top` to shorten both lists
without refitting.

To compare with XGBoost on the same eight inputs, [rank a complete
query](rank-weighting.md#time-one-query). On test, XGBoost scored
0.57141 NDCG@10 ↑ versus 0.55690 for Uniform RankNet. Its validation
p95 latency was higher: 322.1 versus 35.6 µs per query.

## Reveal a visit

Try the first 12 **validation** visitors. Change the method or the number
of slots after revealing the answer. Can a simple rule win?

<div class="tr-response" data-visits hidden></div>
<p class="tr-answer">Visitor d10003 also visited <strong>Knowledge Base</strong>.
RankNet and co-visit cosine put it first, confidence second and popularity seventh.</p>

For **d10074**, text found the hidden area at rank four. RankNet missed
it even with ten slots. A better average still leaves individual misses.

## Read a co-visit rule

Use a separate set of **19,522 reference visitors**. Of the 2,652 who
saw Support Desktop, 1,059 also saw Knowledge Base. That’s **39.93%**,
compared with **8.98%** of all visitors. Swap the areas below: which
number changes?

<div class="tr-response" data-web-pairs hidden></div>

| Question | Statistic | Support Desktop → Knowledge Base |
| --- | --- | ---: |
| What fraction of everyone saw both? | Support | 1,059 / 19,522 = 5.42% |
| Among visitors to A, how many saw B? | Confidence | 1,059 / 2,652 = 39.93% |
| How does that compare with B’s usual rate? | Lift | 4.44× |

In reverse, confidence is **60.38%** (1,059 / 1,754). Support and lift
stay the same. Check the counts before trusting a large lift. Try area
**293**, absent from the reference set: lift is undefined. Two observed
areas that never occur together have zero lift.

```rust,ignore
use tabrivet::features::Associations;

let pairs = Associations::fit(&reference, 1 << 20)?;
let rule = pairs.rule(1, 3)?; // Support Desktop → Knowledge Base
assert_eq!(rule.shared, 1059);
println!("Confidence: {:?} · lift: {:?}", rule.confidence, rule.lift);
```

`reference` is a [sparse visitor × area matrix](features.md#read-one-row-at-a-time).
The packed counts use **173,460 bytes** for all 294 areas, including
the diagonal. That’s a buffer size; [peak RAM](#time-and-peak-ram)
includes the rest of the process.

## Build the ranking table

The source has 37,711 visitors across two files. We keep UCI’s test
file separate. The development file supplies reference visitors, training
queries and validation queries. Keep single-area visits for the reference
counts. A query needs at least two areas: one to hide and one to show.

| Split | Visitors | What each visitor contributes |
| --- | ---: | --- |
| Reference | 19,522 | Complete set for counts and similarities |
| Training | 5,779 | One hidden area and 31 sampled alternatives |
| Validation | 3,398 | Every unseen area · 989,271 rows in all |
| Test | 3,453 | Every unseen area · 1,004,991 rows in all |

For each training visitor, sample uniformly **without replacement**.
[Use a stable key](ranking.md#sample-training-alternatives) to draw
the same alternatives for every fit. An unobserved visit is a
comparison item, not an explicit dislike. Validation and test include
even the areas with zero reference visits.

Each candidate row has a visitor ID for grouping, an area ID for export,
eight numeric inputs and a binary label. Only the eight inputs enter
the network:

| Inputs | How to compute them |
| --- | --- |
| `log_visitors`, `seen_count` | `ln(1 + reference visitors to the candidate)` and the size of the visible set |
| `text` | Fit TF-IDF on the 294 titles and paths. Sum the visible vectors, normalize and take the dot product with the candidate. |
| `cosine` | For each visible area, divide shared visitors by the geometric mean of the two visitor counts. Sum these similarities. |
| `mean_confidence`, `max_confidence` | Average and largest conditional rate from a visible area to this candidate |
| `log_lift`, `log_shared` | Take the maximum lift and the largest shared count separately, then apply `ln(1 + x)` to each. |

Missing rule values contribute zero in this recipe. Keep the reference
population separate: including a query’s hidden visit in the counts
would give the ranker a clue it won’t have at prediction time.

<details>
<summary>Rust · combine behavior with text for one unseen area</summary>

```rust,ignore
{{#include ../examples/msweb/mod.rs:features}}
```

`self.pairs` holds the reference counts. The [summary](features.md#turn-a-set-of-visits-into-ranking-inputs)
uses one sparse row. `text` is the similarity between the visitor’s
word profile and the candidate.

</details>

<details>
<summary>Rust · remove visible areas before selecting ten</summary>

```rust,ignore
{{#include ../examples/msweb/mod.rs:discover}}
```

The sparse product searches 502 word columns. The dense product uses
a 294 × 294 cosine table. Both use the same [exclusion mask](features.md#recommend-only-unseen-items).
A visible area helps build the profile but cannot occupy a slot.

</details>

## Which features helped?

Use the **generated** `study.yaml` beside the expanded CSVs. Replace
`RUN` with the printed `runs/playbook.*/` directory.

```sh
cargo tabrivet tune RUN/msweb/study.yaml --grid examples/msweb/ablation.yaml --run runs/web-grid
```

Each fit uses width 16, one residual block, a 32-row query per update
and at most six epochs. Choose by **mean validation NDCG@10 ↑** across
the same three seeds. In `report.json`, subtract `mean_score` from 1.

| Inputs | Seed 42 | Seed 7 | Seed 123 | Mean ↑ |
| --- | ---: | ---: | ---: | ---: |
| Base: popularity, set size, text | 0.43302 | 0.43152 | 0.43141 | 0.43199 |
| Base + co-visit cosine | 0.52687 | 0.52764 | 0.52470 | 0.52640 |
| All except text | 0.55006 | 0.54908 | 0.54996 | 0.54970 |
| All eight | 0.54914 | 0.55149 | 0.55028 | **0.55030** |

Adding cosine to the base helped on every seed. Adding the four rule
features to base plus cosine also helped on every seed. Adding text
back to the seven behavioral inputs gained only **0.00060** on average
and hurt seed 42. We used the first declared seed, **42**, for the
selected eight-input model.

<details>
<summary>YAML · selected training settings</summary>

```yaml
{{#include ../examples/msweb/ranking.yaml}}
```

</details>

## When a shuffle helps

For the **same seed-42 model**, what happens if a visitor’s candidates
trade text scores? Check `msweb/ranking/shuffles.json` from the validation
playbook. The experiment keeps the visitor, label and other inputs fixed.

<div class="tr-figures">
<img src="assets/benchmark-shuffle-msweb.svg" alt="Validation NDCG@10, higher is better. Original 0.54914, text shuffled 0.54959, co-visits shuffled 0.50330, both shuffled 0.50103.">
<img src="assets/benchmark-shuffle-web-rounds.svg" alt="Text shuffles raised NDCG@10 in nine rounds. Round 8 lowered it by 0.00014. Mean change across ten rounds: +0.00045.">
</div>

**Read the sign:** the JSON reports a *drop* in NDCG@10. The second
chart shows the *change in score*, so it reverses that sign. Text alone
gave a small gain in nine rounds. Shuffling co-visit cosine lowered
NDCG@10 in every round, by **0.04584** on average.

The [three-seed comparison](#which-features-helped) above retrained the
network. Other inputs could take over when text was absent. Here we only
know how one trained model responds to mismatched inputs. Keep the test
visitors separate for the final check.

[Compare rounds 7 and 8](embeddings.md#try-a-different-shuffle) or run
`cargo notebooks msweb`. In step 10, switch `signal` from `"text"` to
`"cosine"` or `"text + cosine"` without fitting again.
In the [peer-vote suite](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/notebooks-peer-votes.csv), the
shuffles took **4.74 s** of **15.75 s**. The native CPU ranker
[reuses scores](embeddings.md#reusing-unchanged-scores) for rows whose
inputs did not change. Try shuffling `seen_count` instead: all candidates
for a visitor share it, so the ranker can [reuse the whole query](embeddings.md#when-a-whole-query-can-be-reused).

## Compare six methods

```sh
cargo playbook --only msweb --test
```

With ten slots RankNet recovered **2,665 of 3,453** hidden areas.
Co-visit cosine found **2,614**. Confidence found **2,584**, but
put its hits nearer the top than cosine did.

<div class="tr-figures">
<img src="assets/benchmark-web-ndcg.svg" alt="Test NDCG@10: popularity 0.4066, text 0.0764, co-visits 0.5181, confidence 0.5298, hybrid 0.3970, RankNet 0.5575.">
<img src="assets/benchmark-web-hit.svg" alt="Test hit rate@10: popularity 63.39%, text 14.28%, co-visits 75.70%, confidence 74.83%, hybrid 67.54%, RankNet 77.18%.">
</div>

**Hit rate ↑** counts a match anywhere in the list. **NDCG ↑** gives
more credit for earlier hits. With one hidden area, rank two earns
`1 / log₂(3) ≈ 0.631`. **MRR ↑** gives rank two `1 / 2`. A miss earns
zero on all three. Give each visitor equal weight.

<div class="tr-response" data-web hidden>
<template><!--
{{#include ../design/web-areas.json}}
--></template>
</div>

- **Popularity** ranks areas by reference visitor counts.
- **Text** and **Co-visits** use the two similarity inputs directly.
- **Confidence** sums conditional rates over the visible areas. A sum
  can exceed one; it is a ranking score.
- **Hybrid** gives equal [reciprocal rank votes](features.md#6-combine-two-rankings)
  to the top ten text and co-visit results, with constant 60.
- **RankNet** learns a score from all eight inputs. It compares each
  hidden area with the alternatives for the same visitor during training.

The rules return positive scores only. Text left **854** test visitors
with fewer than ten results, versus one for confidence. RankNet can
return negative scores and filled every list. Ties favor lower area IDs.

### Who gained and who lost?

At ten slots, confidence and RankNet both hit for 2,537 visitors.
RankNet alone got **128** right and confidence alone got **47** right.
Both missed 741. The net gain was **81**.

The [peer-vote study](peer-votes.md#who-gained-a-hit) uses this RankNet
as its baseline. Replacing mean confidence gained another **72 hits**.

| Visible areas | Test visitors | Confidence hits | RankNet hits | Difference |
| --- | ---: | ---: | ---: | ---: |
| One | 1,240 | 963 | 989 | +26 |
| Two or three | 1,238 | 941 | 974 | +33 |
| Four or more | 975 | 680 | 702 | +22 |

The hybrid showed **245** distinct areas, versus RankNet’s **155**,
but recovered **333 fewer** hidden visits. Wider exposure can come at
a cost. Compare both in `msweb/ranking/comparison.json`.

<details>
<summary>Charts · validation inputs and catalog exposure</summary>
<div class="tr-figures">
<img src="assets/benchmark-web-inputs.svg" alt="Mean validation NDCG@10: base 0.43199, plus cosine 0.52640, all except text 0.54970, all eight 0.55030.">
<img src="assets/benchmark-web-areas.svg" alt="Distinct areas in test top tens out of 294: popularity 24, text 188, co-visits 234, confidence 104, hybrid 245, RankNet 155.">
</div>
</details>

## Time and peak RAM

One test playbook run took **4.32 s** and peaked at **13.81 MiB**,
including feature generation, fitting, the five rules and CSV exports.
Training alone from prepared CSVs took **2.72 s** at **9.52 MiB**
(median of three fresh processes). The model file was **3,652 bytes**.

<div class="tr-figures">
<img src="assets/benchmark-web-wall.svg" alt="Wall time in ms, batches of 1, 32 and 256: scoring 366.38, 307.08, 307.03; ranking and writing 397.32, 361.14, 358.88. Lower is better.">
<img src="assets/benchmark-web-ram.svg" alt="Peak process RAM in MiB, batches of 1, 32 and 256: scoring 7.92, 7.90, 7.92; ranking and writing 7.90, 7.88, 7.91. Lower is better.">
</div>

Each batch size scored the **same 1,004,991 test candidates** on one
Apple M5 Pro CPU thread. The figures show process wall time and exit
peak RAM. The table times scoring a **whole encoded batch**. Throughput
includes CSV input. Each value is a median of six fresh processes.

| Rows per call | p50 ↓ | p99 ↓ | Rows/s ↑ |
| ---: | ---: | ---: | ---: |
| 1 | 0.166 µs | 0.209 µs | 2,764,972 |
| 32 | 3.458 µs | 4.083 µs | 3,305,110 |
| 256 | 27.751 µs | 33.125 µs | 3,309,185 |

Going from 32 to 256 hardly changed throughput. All three sizes produced
the same scores and ordered top tens. [Reproduce the measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#recovering-hidden-web-visits).

## What this measures

J. Breese, D. Heckerman and C. Kadie, [Anonymous Microsoft Web Data](https://doi.org/10.24432/C5VS3Q)
(1998), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We recoded the area IDs, separated the two visitor namespaces and
[hid one visit per eligible query](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#recover-a-hidden-site-area).
This measures recovery of recorded visits during one week in February
1998. It cannot establish that showing a recommendation changes behavior.
For a task with ordered clicks, try [MSNBC](clicks.md).
