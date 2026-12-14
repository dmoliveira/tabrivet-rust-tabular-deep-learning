# What if everyone gets one vote?

A shopper bought a mug and tea. Another bought a mug, tea and a pot.
What should we suggest with the mug? Give each shopper **one vote**.
Tea gets one whole vote and half of another. The pot gets half.

<img class="tr-cover" src="assets/peer-votes.webp" width="1200" height="400" alt="A mug leads to a token split between a teapot and a tin of tea.">

The same idea works for web visits. Replacing one input in
[Microsoft Web’s ranker](msweb.md) recovered **72 more hidden visits**
on the 3,453 test visitors. Try the validation split first:

```sh
cargo playbook --peer-votes
```

Open `msweb/votes/comparison.json` in the printed folder. Find
`peer_vote` for the rule alone and `ranknet` for the network that
uses votes alongside text and six other inputs.

## Split a vote

Start from one item. Each person who saw it **and at least one other
item** splits one vote equally among those other items. Divide the
totals by the number of voters. Someone who saw only the starting
item has no suggestion to make.

```rust,ignore
use tabrivet::matrix::CsrMatrix;

// 0 = mug, 1 = tea, 2 = pot
let history = CsrMatrix::from_sorted_rows(3, [
    vec![(0, 1.), (1, 1.)],
    vec![(0, 1.), (1, 1.), (2, 1.)],
    vec![(0, 1.)],
])?;
let graph = history.peer_votes(2, 1024)?;
assert_eq!(graph.row(0)?, [(1, 0.75), (2, 0.25)]);
```

The graph is **directional**. Start from the pot and only the second
shopper votes. Tea and the mug each get 0.50. Try changing `2` to `1`
in `peer_votes`: the mug keeps its link to tea at 0.75. The discarded
quarter stays discarded.

## From a rule to a neural input

For each of 294 site areas, keep up to 293 links. Build the graph from
[reference visitors only](msweb.md#build-the-ranking-table). Of 19,522
visitors, 13,539 saw at least two areas. Their 18,700 directed links
use **151,960 bytes** in [CSR](features.md#split-one-vote-among-other-items)
on a 64-bit machine.

```rust,ignore
let graph = reference.peer_votes(293, 4 << 20)?;
let hits = seen.mul_sparse_top_k_excluding(&graph, &seen, 10, 4 << 20)?;
```

- **Peer rule:** add the vote scores from all visible areas, exclude
  those areas, then keep up to ten positive results.
- **Vote net:** for every unseen candidate, divide the same sum by
  the number of visible areas. Use this `peer_vote` in place of
  `mean_confidence`. Keep the strongest conditional rate as a separate
  input. Fit [RankNet](ranking.md) on the same training alternatives.

For example, **39.93%** of the 2,652 visitors to Support Desktop also
saw Knowledge Base. Only 2,435 of them visited another area and can
vote. After they split their votes, Knowledge Base receives **12.07%**
of the total. A visitor who saw many other areas contributes less to
each individual link.

### Try it in lesson 13

Run `cargo notebooks msweb` or [open the Rust notebook](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/msweb.ipynb).
Steps 5 and 11 fit both recipes on the same training candidates.
Compare them with two rules on **3,398 validation visitors**.
The last column counts distinct areas suggested at least once.

{{#include ../design/peer-lesson.md}}

The peer rule found seven more visits than the base net but put **67
fewer** answers first. That helps explain its lower NDCG. Change `top`
from `10` to `1` and rerun just the chart cell. `peer-votes.csv` saves
all ten cutoffs, including how many visitors gained or lost a hit when
switching networks. [See lesson time and peak RAM](notebooks.md#time-and-memory).

## How many links do you need?

Imagine a **24 KiB graph budget**. Keeping the ten strongest links
per area fits: **22,792 bytes**, or 15% of the full graph. With ten
recommendation slots the smaller graph recovered **2,622 of 3,398**
hidden visits, just three fewer. But **29 visitors gained a hit and
32 lost one**. This exercise uses the peer rule alone, before any
network training.

```sh
cargo xtask peer-links --archive
```

Try **5 links** and **3 slots**, then **10 links**. Each source area
keeps more destinations, but those extra votes can change the order
of the final list. Watch area **3**, Knowledge Base, for a visitor who
saw Support Desktop and Search. The boxes show area IDs in rank order;
a dash means no positive score filled that slot.

<div class="tr-response" data-peer-links hidden>
<template><!--
{{#include ../design/peer-links.json}}
--></template>
</div>

For this visitor, Knowledge Base moves from **third to first**.
Across everyone, hits@3 actually fall from **1,899 to 1,882**.
At ten slots the picture changes: five links leave **3,200 lists
short**, compared with just **four** at ten links. A missing target
always counts as a miss.

<details>
<summary>Validation at ten slots · seven graph sizes, time and peak RAM</summary>

{{#include ../design/peer-link-scores.md}}

Gained and lost compare the same visitors with the full graph. Areas
shown counts distinct destinations. With 100 links the rule found
**one more** hidden visit than with all 293 possible links per area.

<div class="tr-figures">
<img src="assets/benchmark-peer-link-storage.svg" alt="Graph storage ↓ for 1, 5, 10, 20, 50, 100 and all links: 4.39, 12.57, 22.26, 39.65, 80.22, 121.50 and 148.40 KiB.">
<img src="assets/benchmark-peer-link-search.svg" alt="Search time ↓ for 1, 5, 10, 20, 50, 100 and all links: 0.353, 0.773, 1.720, 2.563, 4.331, 7.220 and 12.746 ms.">
</div>

{{#include ../design/peer-link-times.md}}

Each median covers 14 fresh Rust processes. **Search** retrieves up
to ten suggestions per visitor. **Wall** also includes startup, file
loading, graph construction, evaluation and output. The smaller graph
saved storage and search time. **Whole-process peak RAM** stayed near
6.45 MiB because the process also loads the visit tables and uses
temporary buffers.

</details>

Build a new graph with any limit from 1 to 293. Look for `example` in
the JSON and check the rule’s scores. `--ranks` adds the hidden area’s
rank for each validation row, with `0` for a miss.

```sh
cargo run --locked --release --no-default-features --example peer_links -- --neighbors 10
```

[Reproduce the seven measurements and inspect the paired ranks](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#limiting-peer-links).

## Which inputs won?

Replace `RUN` with the folder from the first command. The grid fits
three input sets with the same seeds. Choose by mean **validation
NDCG@10 ↑**. A hit in first place earns 1, a hit in second earns
about 0.631, and a miss earns zero.

```sh
cargo tabrivet tune RUN/msweb/study.yaml --grid examples/msweb/vote-grid.yaml --run runs/vote-grid
```

{{#include ../design/peer-grid.md}}

¹ The separate control moves mean confidence to the same last input
position as `peer_vote`. This changes which initial weights it receives.
Replacing mean confidence beat both eight-input controls on every seed.
Keeping both inputs came close and won on seed 7. We used the
**first declared seed, 42**, for the selected
eight-input recipe.

<details>
<summary>YAML · the selected features and training settings</summary>

```yaml
{{#include ../examples/msweb/votes.yaml}}
```

The CSV also includes the original mean confidence so every trial can
use exactly the same file. The feature list controls what the model sees.

</details>

## Who gained a hit?

```sh
cargo playbook --peer-votes --test
```

At ten slots, the original **base net** found 2,665 hidden visits.
The **vote net** found 2,737. That’s **110 gains and 38 losses**.
Choose **Four or more** visible areas and switch between one and ten
slots. Does the winner change?

<div class="tr-response" data-peer-ranks hidden>
<template><!--
{{#include ../design/peer-ranks.json}}
--></template>
</div>

For those 975 visitors, the vote net had **three fewer** hits at one
slot (278 → 275) but **18 more** at ten (702 → 720). Across all visitors
it showed 183 distinct areas at ten slots, up from 155.

Use the same counts offline, without training. Change `--slots` to
any number from 1 to 10. This changes the scores you read, while the
timings below always cover exporting ten results.

```sh
cargo xtask votes --archive --slots 1
```

<div class="tr-figures">
<img src="assets/benchmark-peer-web-hit.svg" alt="Test hit rate@10 ↑: confidence 74.83%, peer rule 77.01%, base net 77.18%, vote net 79.26%.">
<img src="assets/benchmark-peer-web-ndcg.svg" alt="Test NDCG@10 ↑: confidence 0.5298, peer rule 0.5449, base net 0.5575, vote net 0.5710.">
</div>

**Hit rate ↑** counts a match anywhere in the list. **NDCG ↑** rewards
earlier hits. These are hidden visits from a fixed log. They tell us
how well we recovered past choices, not how people would respond to
new suggestions.

## Does it work for shopping?

```sh
cargo run --locked --release --no-default-features --example related -- --method votes --neighbors 50 --item 82
```

For the green alarm clock, the top two links are the red and pink
clocks. Third place goes to a cake stand. Switch `votes` to `sparse`
to compare [shared-buyer cosine](related.md).

Both graphs keep up to **50 links** per product. Each shopper’s
purchase-day counts weight the links. Repeat purchases are eligible.
Use history through July 2011 to recover purchases in August–September.

<div class="tr-figures">
<img src="assets/benchmark-peer-retail-recall.svg" alt="Validation recall@50 ↑ with cosine versus peer votes: 128 products, 66.93% to 70.84%; 2,877 products, 31.73% to 33.25%.">
<img src="assets/benchmark-peer-retail-ndcg.svg" alt="Validation NDCG@10 ↑ with cosine versus peer votes: 128 products, 0.2626 to 0.2742; 2,877 products, 0.2536 to 0.2342.">
</div>

**Recall@50 ↑** is the share of each buyer’s purchases found in the
pool, averaged across buyers. Votes improved it in both catalogs. On
2,877 products, though, **NDCG@10 fell** and the top tens showed
1,060 distinct products instead of 1,742. For that catalog, try votes
to [build a pool](candidates.md) and compare cosine if the first ten
are the final list.

What if you can change the link limit too? With **five links** on
the larger catalog, votes reached **0.26853 NDCG@10**, ahead of every
cosine limit we tried. [Explore five graph sizes](graph-sweep.md).

## Time and peak RAM

Read each arrow as **baseline → votes**. Lower is better for both
time and RAM. Web times scoring a prepared CSV and writing ten results
per visitor. Retail includes loading, building the graph, retrieving
and evaluating the lists.

{{#include ../design/peer-times.md}}

Values are medians of six fresh processes on one Apple M5 Pro CPU
thread. Paired Δ is the median time difference **within** each round.
The full Web test playbook, including feature generation, fitting and
exports, took **4.58 s** and peaked at **14.08 MiB** in one run.

[Reproduce the study and inspect all trials](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#peer-votes).
Data: [Anonymous Microsoft Web Data](msweb.md#what-this-measures)
and [Online Retail](retail.md), UCI, CC BY 4.0.
