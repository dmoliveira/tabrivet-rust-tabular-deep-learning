# Buy it again or try something new?

Giving past purchases a bonus raised **recall@50 from 34.99% to 44.18%**
on 2,877 products. But of the 828 shoppers who previously got at least
one correct suggestion for a first-time purchase, **432 lost them all**.

<img class="tr-cover" src="assets/repeats.webp" width="1200" height="400" alt="A striped mug circled by repeat arrows, an empty shopping basket and a new teapot.">

```sh
cargo xtask repeats --archive
```

This reads two recorded [Online Retail](retail.md) experiments offline.
**New** means the shopper hadn’t bought that product in the available
history. A **hit** means the shopper bought the suggested product in
August or September 2011. Several purchases of the same product count once.

## Compare the same shoppers

Start with **Bonus 1**. Look at the first ten suggestions. Then select
**Bonus 1 · 1 in 3** to give an unseen product priority in slots 3, 6 and 9.

<div class="tr-response" data-repeats hidden>
<template><!--
{{#include ../design/repeats.json}}
--></template>
</div>

On the large catalog, reserving slots raised first-time hits@10 from
**28 to 297**. It cost **983 repeat hits** in those same positions.
Mean recall@50 fell to **42.39%**, still above the original votes.
Plain votes found the most first-time purchases in the first ten: **487**.

<div class="tr-figures">
<img src="assets/benchmark-repeat-recall.svg" alt="Mean recall@50 ↑. The selected bonus of 1 leads on both catalogs: 79.52% and 44.18%. All values follow.">
<img src="assets/benchmark-repeat-new.svg" alt="First-time hits@10 ↑. On 128 products, votes found 549, the bonus found 196 and reserved slots found 366. On 2,877 products the counts were 487, 28 and 297.">
</div>

**Try History only.** It showed 2,095 distinct products in the first ten
on the large catalog, more than any other rule. It could never suggest
something new to a shopper. Catalog coverage and personal discovery
answer different questions.

<details>
<summary>All seven rules · scores and hit counts</summary>

{{#include ../design/repeat-scores.md}}

- **Recall@50 ↑** averages the fraction of purchases found per buyer.
  **Early** averages two earlier windows used to choose the bonus.
- **NDCG@10 ↑** gives more credit to matches near the top.
  Both metrics include purchases missing from the candidate list.
- **Distinct@10** counts different products shown across all shoppers.
  **Hits ↑** count matching shopper–product pairs, split by purchase history.
  **1 in 3** uses the selected bonus plus reserved slots, on validation only.

</details>

<details>
<summary>Who gained, who lost and who kept a first-time hit?</summary>

{{#include ../design/repeat-buyers.md}}

Higher, lower and same compare each buyer’s recall@50 with plain votes.
**New hit@50** counts buyers with at least one first-time hit under the
current rule. **Lost all new@50 ↓** counts those who had one or more with
votes and none now. Track the same people: with reserved slots on the
large catalog, 95 lost their last first-time hit and two gained their
first. The total fell by 93.

</details>

## How the bonus works

Imagine a shopper bought a mug on two days. Other buyers’ baskets suggest
tea with a score of 0.5. The mug itself has a score of zero. A bonus of
0.1 adds **0.2** to the mug, leaving tea first. A bonus of 1 adds **2**,
so the mug takes the lead.

1. Count purchase days per shopper and product in `history`. Build a
   [peer-vote graph](peer-votes.md) with up to 20 links per product.
2. Compute `history × graph + weight × history`. Add the bonus **before**
   taking the best 50 positive scores. A product can win even with no
   incoming votes. Ties favor smaller product IDs.
3. Try weights **0, 0.1, 0.25, 0.5 and 1**. Pick the highest mean
   recall@50 over April–May and June–July, breaking ties toward the
   smaller weight. Both catalogs chose **1** before scoring August.

Each window sees only earlier purchase history. We fixed 20 links after
the [graph study](graph-sweep.md), which also used August–September.
These are validation comparisons, not a fresh test of the whole recipe.

Should a purchase in April count as much as one in July?
[Give recent purchase days more weight](features.md#give-recent-purchases-more-weight)
and see which products move into the first five positions. Then
[check October–November](decay.md): more buyers got a first-time hit,
but ranking quality fell.

## Reserve every third slot

```sh
cargo run --locked --release --no-default-features --example repeats -- --reserve-every 3
```

This runs on the bundled 128 products. Change `3` to `5` and compare
first-time hits with recall. To try a different grid, add
`--weights 0.02,0.1,0.5`. Plain votes always compete at zero.

Build two lists. The first is the bonus list. The second excludes past
purchases **before** selecting the best 50:

```rust,ignore
let pool = history.mul_sparse_add_top_k(&graph, history, weight, POOL, BUDGET)?;
let every = 3;
{{#include ../examples/repeats.rs:slots}}
let report = report_discovery(history, &labels, lists, &[10, POOL])?;
```

At each reserved slot take the best unused item from `unseen`. Elsewhere
take the best unused item from `pool`. Fall back to the other list if
one runs out. Both can recommend a new item; an ID never appears twice.

**Why search twice?** Filtering the bonus list alone would change the
products shown to **1,241 of 3,138** shoppers on the large catalog.
Some unseen products started below rank 50. Keeping each source’s own
top 50 is enough: before the last slot, at most 49 IDs have been used.
Use [the discovery report](ranking.md#did-the-list-find-anything-new)
to score the final order without moving first-time hits up the list.

## Fill empty slots without dropping recent items

If the shopper wants to return to something they just viewed, keep the
last distinct items first. In the example below the shopper viewed 8,
then 3, then 8 again. Product 8 takes one place, at the front.

```rust
use tabrivet::ranking::RecentItems;

let mut shelf = RecentItems::new(4)?;
assert_eq!(shelf.set_history(&[8, 3, 8]), [8, 3]);
assert_eq!(shelf.fill(&[3, 5, 5, 6]), [8, 3, 5, 6]);
assert_eq!(shelf.fill(&[7]), [8, 3, 7]);
# Ok::<(), anyhow::Error>(())
```

Pass history oldest first. Call `set_history` for each new shopper, even
if their history is empty. Reuse `fill` for separate click, cart and order
lists. Each call starts from the same recent items. Filter unavailable IDs
from both inputs first. Storage scales with the number of places, up to
65,536, rather than the size of the catalog.

On [12,899,779 OTTO sessions](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/atlas_temporal/session.md),
reserving every fifth place for a popular item lowered weighted Recall@20
from 0.86655 to 0.85963. Filling only vacancies kept every recent hit and
added 43,443 hits, for **0.86705**. Just **80** of the extra hits were
orders. Here “new” means *not previously seen in the session*, unlike
the purchase history used in the Online Retail study above.

## Try likely next products

What should come after `[2, 0]`? The shopper has already seen product
2, so offering it again in a third slot would waste space. Learn what
usually follows 0, skip products already on the shelf and use popularity
only for the remaining places.

```rust
use tabrivet::ranking::{NextItems, RecentItems};
// Three independent sessions: 0→2→1, 0→1 and 0→2.
let events = [0, 2, 1, 0, 1, 0, 2];
let budget = NextItems::fit_bytes(5, events.len(), 3)?;
let next = NextItems::fit(5, &[0, 3, 5, 7], &events, 3, budget)?;
assert_eq!(next.after(0), [2, 1]);
assert!(next.after(1).is_empty()); // no edge across sessions
let mut shelf = RecentItems::new(4)?;
shelf.set_history(&[2, 0]);
assert_eq!(shelf.fill_from([next.after(0), &[3, 4]]), [0, 2, 1, 3]);
# Ok::<(), anyhow::Error>(())
```

The offsets `[0, 3, 5, 7]` split the training events into three
histories. Twice a shopper moved from 0 to 2 and once from 0 to 1.
`NextItems` ignores self-transitions and breaks count ties by smaller
product ID. Hold out the targets before fitting. For an unknown last
product, `after` returns an empty slice.

On [OTTO](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/atlas_temporal/successors-scores.md),
trying successors before popularity raised weighted Recall@20 from
**0.867053 to 0.900179**. Both lists kept all **5,145,937** recent-item
hits. Orders for products new to the session rose from 80 hits to
**1,703** out of 15,488. The index kept 98.99 MiB after fitting with a
937.72 MiB buffer budget. Each session held out its last event, so a
training event in one session could come after another session’s test.

For separate click, cart and order lists, call `set_history` once,
then `shelf.extend_prefix(next.after(last))` once. Now call `fill` with
each action’s popularity list. Use each result before the next call.
Sharing the prefix cut list generation time by a median **31.2%** in
[four paired runs](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/atlas_temporal/shared-scores.md).
All 773,986,740 positions matched in each run.

### Does the rule work across visits?

With a common time cutoff on **RetailRocket**, item cosine scored
0.192440 Recall@20, recent items with popularity scored 0.203741,
and adding successors reached **0.247292**. The last change raised hits
on products new to the shopper from 2,122 to 12,870. On **All Beauty**,
the successor list found just one more new product than cosine: six
gains and five losses. [Compare repeat and first-time hits](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/atlas_events/history-scores.md)
before choosing a rule for your store.

## Let RankNet fill the shelf

```sh
cargo notebooks repeats
```

[Lesson 16](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/repeats.ipynb)
uses the **128-product catalog**. Start with up to 50 products per
shopper from each of three searches: votes, bonus and unseen. **Raw**
keeps the retrieval order. **RankNet** uses the same trained network
to reorder each pool. **Mixed** combines the bonus and unseen lists
*after* ordering them.

Try **Mixed · 1 in 3**, then **Votes only**. Does the network always
help first-time purchases? The tiles show which source picks first at
each position. Even a bonus slot can go to an unseen product.

<div class="tr-response" data-shelves hidden>
<template><!--
{{#include ../benchmarks/results/notebook-repeats.csv}}
--></template>
</div>

With three reserved slots, RankNet raised first-time hits from **366 to
463** and NDCG@10 from **0.4600 to 0.4733**. With votes alone, it raised
NDCG@10 but **cut first-time hits from 549 to 252**. A better overall
ordering can hide a loss for shoppers looking for something new.

**Try 1 in 4, then 1 in 5.** Both reserve two places. RankNet found
379 first purchases and 3,146 repeats in both cases, but NDCG@10
rose from 0.49152 to 0.49537. The positions of the hits matter.

<details>
<summary>All ten intervals and three single sources · raw → RankNet</summary>

{{#include ../design/repeat-shelves.md}}

Every column counts only the **first ten** suggestions. **Buyers with
one** means at least one first-time hit. **Distinct** counts products
shown anywhere across 2,920 shoppers. All ten slots filled in this
experiment. With fewer unseen candidates, **1 in 1** can fall back to
the bonus list; **Unseen only** cannot.

</details>

Change `every` in step 6 and rerun steps 6–8 without refitting.
Try to reach **450 first-time hits and NDCG@10 ≥ 0.47**. The epoch
and display rules use the same validation window. See how
[sharing scores](candidates.md#rerank-several-pools-together) avoids
222,357 duplicate network inputs across these three searches.

**What if the ten suggestions all look alike?** Compare
[overlap within a list](diversity.md). That experiment moved similar
items apart but found fewer first-time purchases.

## Speed or peak RAM?

For a single weight, `mul_sparse_add_top_k` keeps a row of scores at a
time. To try many weights, **cache** the full product first:

```rust,ignore
let scores = history.mul_sparse(&graph, BUDGET)?;
for weight in [0., 0.1, 0.25, 0.5, 1.] {
    let pool = scores.add_scaled_top_k(history, weight, POOL, BUDGET)?;
    let report = pool.report_discovery(history, &labels, &[50])?;
    println!("{weight}: {} first-time hits", report.at_k[0].new_hits);
}
```

Both approaches produced identical scores and ordered IDs.
On the large catalog the August cache alone held
**5,826,576 bytes** of entries and row offsets.

<div class="tr-figures">
<img src="assets/benchmark-repeat-wall.svg" alt="Median wall time ↓. Caching reduced the full comparison from 93.12 to 80.58 ms on 128 products and from 303.60 to 260.92 ms on 2,877.">
<img src="assets/benchmark-repeat-peak.svg" alt="Median peak RAM ↓. Caching increased memory from 8.49 to 10.41 MiB on 128 products and from 23.59 to 30.71 MiB on 2,877.">
</div>

**Fused → cached**, all three windows on an Apple M5 Pro:

{{#include ../design/repeat-times.md}}

Each arrow compares medians of six fresh processes. **Retrieval** covers
all five weights, history alone and any cache construction. **Wall** also
includes startup, data loading, graphs, evaluation, checksums and exit.
**Paired Δ** is the median within-round change in wall time. **Peak MiB**
measures the whole process. The reserved-slot experiment ran separately.

**Data:** UCI Online Retail, CC BY 4.0. We scored 1,161 returning buyers
out of 2,920 shoppers on the small catalog and 1,290 out of 3,138 on the
large one. Exposure includes all shoppers with prior history. Compare
methods within a catalog because their buyers and products differ.
[Reproduce the measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#repeat-purchases-and-discovery).
