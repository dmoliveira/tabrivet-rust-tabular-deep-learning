# What will shoppers buy next?

Rank 128 products for each returning shopper. Can a neural model using
past purchases and product descriptions beat simply recommending what
the shopper bought most often?

<img class="tr-cover" src="assets/retail.webp" width="1200" height="400" alt="A basket of purchases becomes a sparse matrix and a ranked shortlist.">

```sh
cargo playbook --only retail
```

This runs offline. It creates the training and validation tables and fits
RankNet. Open `retail/ranking/ranked.csv` in the printed run folder for
each shopper’s top ten. Use `cargo notebooks retail`
for the [guided Rust lesson](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/notebooks/retail.ipynb)
including the final test, charts and unlabeled scoring.

What if you also ask people with similar baskets? [Follow a tea glass
into the top ten](shoppers.md#follow-the-purchase) and compare the two
rankers on the same shoppers across three seeds.

What if the network gives more weight to the first few positions?
[Follow a lunch bag](rank-weighting.md#follow-a-lunch-bag) and compare
Uniform, Swap and XGBoost over all 1,521 eligible test shoppers.

Do you need to score all 128 products? [Try a smaller candidate pool](candidates.md)
with the same model, or compare dense and sparse search on 2,877 products.

To estimate a probability for each product a shopper has already bought,
[predict a repeat purchase](hash-buckets.md). That lesson uses the same
128 products and keeps shoppers who never return.

## Results at a glance

On the last two months, **RankNet scored 0.4558 NDCG@10** versus
**0.4295 for repeats**, the strongest simple rule. Higher is better.
All four methods ranked the same products in the same shopper windows.

<div class="tr-figures">
<img src="assets/benchmark-retail-ndcg.svg" alt="Test NDCG@10: popularity 0.1438, repeats 0.4295, text cosine 0.3961, RankNet 0.4558. Validation: 0.1684, 0.4819, 0.4560, 0.5131.">
<img src="assets/benchmark-retail-mrr.svg" alt="Test MRR@10: popularity 0.2493, repeats 0.5562, text cosine 0.5192, RankNet 0.5708. Validation: 0.2936, 0.6172, 0.5870, 0.6443.">
</div>

- **NDCG@10 ↑** rewards putting purchased items near the top. A perfect
  order scores 1.
- **MRR@10 ↑** rewards the first match. First place scores 1, second
  place ½, and no match in ten scores 0.
- **Who counts?** All 3,351 prior shoppers got a list. Only **1,521**
  bought a catalog product in the test window. Each counts once. The
  other 1,830 appear in `skipped_zero_gain` for every method.

The result measures ordering **among shoppers with a recorded purchase**.
It does not estimate the chance of returning or the effect of showing
these recommendations. Both model and baselines scored lower on test
than on validation.

## Three slots or ten?

With room for **three products**, repeats reached **1,009 shoppers**
and RankNet reached **985** on test. But RankNet found **1,775** purchased
items versus **1,744** for repeats. Some shoppers got several matches.
With **ten slots**, RankNet reached more shoppers too: **1,268 vs 1,234**.

<div class="tr-response" data-shortlists hidden>
<template><!--
{{#include ../benchmarks/results/native-retail-shortlists.json}}
--></template>
</div>

**Hit rate ↑** counts shoppers with at least one match. **Precision ↑**
asks what share of each list the shopper bought. **Recall ↑** asks what
share of their purchased products the list found. Each shopper counts
equally. Here’s the tradeoff for RankNet on the 1,521 eligible test shoppers:

| Slots | Hit rate ↑ | Precision ↑ | Recall ↑ |
| ---: | ---: | ---: | ---: |
| 1 | 44.84% | 44.84% | 10.11% |
| 3 | 64.76% | 38.90% | 22.75% |
| 5 | 73.37% | 35.02% | 31.62% |
| 10 | 83.37% | 28.15% | 45.65% |

Longer lists found more purchases but used more slots per match.
On **validation**, RankNet led repeats even at three slots (73.13% vs
71.15% hit rate). Choose a list size and metric on validation before
looking at the final window. [See a worked example](ranking.md#compare-shortlist-lengths).

To try other sizes, replace `EXAMPLE` with the suffix printed by
`cargo playbook --only retail`:

```sh
cargo tabrivet evaluate runs/playbook.EXAMPLE/retail/ranking/best.safetensors runs/playbook.EXAMPLE/retail/validation.csv --top-k 3,10,20
```

The default `ranking/ranking.json` and `validation-top-k.json` compare
the model and three rules at 1, 3, 5 and 10. With `--test`, compare
`ranking/ranking.json` with `test-top-k.json` instead.

## Move the cutoff

Day zero is 1 December 2010. Freeze the catalog and its descriptions
before 1 April 2011. For each 61-day window, use only earlier events
to choose shoppers and build inputs. Purchases inside the window supply
labels. They can become history for the **next** prediction.

<figure class="tr-window" data-windows>
<figcaption>Which purchases can the model see?</figcaption>
<div class="tr-cutoffs" role="group" aria-label="Prediction date in 2011"></div>
<ol>
<li data-role="History">Dec–Mar<span>History</span></li>
<li data-role="History" data-date="1 Apr" data-day="121" data-stage="Train 1" data-end="March">Apr–May<span>History</span></li>
<li data-role="History" data-date="1 Jun" data-day="182" data-stage="Train 2" data-end="May">Jun–Jul<span>History</span></li>
<li data-role="Labels" data-date="1 Aug" data-day="243" data-stage="Validate" data-end="July">Aug–Sep<span>Labels</span></li>
<li data-role="Future" data-date="1 Oct" data-day="304" data-stage="Test" data-end="September">Oct–Nov<span>Future</span></li>
</ol>
<p aria-live="polite">Validate · Day 243. Use purchases through July to predict August–September.</p>
</figure>

| Stage | Days, end excluded | Queries |
| --- | --- | ---: |
| Train | `121..182`, `182..243` | 1,884 |
| Validate | `243..304` | 2,920 |
| Test | `304..365` | 3,351 |

Fit one model on both training windows. Use validation to select inputs
and the best epoch. Each query is one shopper at one cutoff, with 128
products. A shopper can return in later windows. Previously purchased
items stay eligible. Only training drops
queries with constant labels: [RankNet](ranking.md#prepare-your-own-groups)
needs at least one pair with different outcomes.

### Follow one shopper across windows

```sh
cargo run --locked --release --no-default-features --example history -- --shopper 0
```

On 1 June, shopper 0 had bought **19** different products. Seven had
been in their basket in the previous 30 days. Of those seven, they
bought **four** again in June or July. Run the example with
`--within-days 8`. How many of the 21 products in their 1 August
history still count as recent?

`PurchaseLog::window` returns a snapshot and a sparse label matrix.
Row `i` refers to the same shopper in both.
Look up the shopper **by ID** at each cutoff: row numbers can change as
new shoppers arrive. `item_ages(row)` borrows one age in days per entry
of `history().row(row)`. Keep the future labels separate until you count
which products sold again.

The [input helper](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/retail/counts.rs)
builds the history first. Attaching the product rows turns it into a
full log without sorting the purchases a second time.

```rust,ignore
{{#include ../examples/history.rs:log}}
{{#include ../examples/history.rs:windows}}
```

For prediction without labels, use `log.before(day)?`. The log groups
orders by shopper once. Each cutoff reads earlier purchases and builds
its own snapshot. You can visit dates in any order. A snapshot needs
at least one earlier purchase in the log: `before(0)` and `window(0..61)`
return an error. A [lookup by ID](#look-up-one-shopper) can return
empty rows even on day zero.
[Compare the time and memory for one cutoff or four](#reuse-one-log).

Already have a snapshot and need just the shopper IDs and counts
for serving? Move them out together, without copying them. The two buffers can
outlive the log. This is how [lesson 12](hybrid.md) reuses the same
histories across searches.

```rust,ignore
use anyhow::Context;

let (shoppers, history) = log.before(243)?.into_history();
let row = shoppers.binary_search(&shopper_id).ok().context("no history")?;
let purchased = history.row(row)?;
```

Take any labels or ages you need first. `into_history` consumes the
snapshot and drops its other buffers, including cached neighbor data.
On the bundled August cutoff, this avoids copying **294,296 logical
bytes** on 64-bit hosts: 2,920 shopper IDs, 2,921 row offsets and
30,946 product–count pairs at eight bytes each.

### Work from events alone

If you need purchase counts or a list of products that sold last week,
give `PurchaseHistory` the catalog size and the events. You don’t need
names or a feature matrix. The three fields are **day, shopper ID,
product ID**:

```rust,ignore
use tabrivet::baskets::PurchaseHistory;

let events = [(2, 7, 1), (2, 7, 1), (4, 7, 1), (5, 8, 0)];
let log = PurchaseHistory::new(3, events)?;
let counts = log.history_for(5, &[7, 8], 64)?;
assert_eq!(counts.row(0)?, [(1, 2.)]); // two days, not three orders
assert!(counts.row(1)?.is_empty());    // day 5 is excluded
assert_eq!(log.purchased_items(4..6)?, [0, 1]);
```

Use the full width, including products with no sales. Product IDs
start at zero. The index accepts 2–4,096 products and arbitrary `u64`
shopper IDs. `purchased_items` includes the first day and excludes
the last. It returns sorted, distinct IDs for [candidate search](live-profiles.md#reserve-space-once).

Already built a `PurchaseLog`? Borrow its event index with
`log.purchases()`. When you’re done with product features, use
`log.into_purchases()` to release the vectors and keep the same events.
Both types support `history_for` and `history_session`. Use the full
log for [ages, popularity and reranking](#follow-one-shopper-across-windows).

### Export a purchase window

To train a [buyer graph](buyer-bm25.md) on **everyone** with earlier
purchases, use `counts_before`. For evaluation, `window` adds a second
matrix containing the products those same shoppers bought later.
Both work with just the event file.

```rust,ignore
use std::path::Path;
use tabrivet::baskets::PurchaseHistory;

let path = Path::new("examples/retail/events.csv");
let sales = PurchaseHistory::from_csv(path, 128, 79_150)?;
let (ids, counts) = sales.counts_before(243, 294_296)?;
let w = sales.window(243..304, 391_384)?;
assert_eq!(w.shoppers, ids);
assert_eq!(w.history, counts);
assert_eq!(w.history.shape(), (2_920, 128));
assert_eq!(w.labels.summary().nonzero, 9_215);
```

Choose **one** call for your application. The example runs both to
check alignment. IDs are ascending. Count distinct purchase days
**before 1 August**; each product bought during August–September gets
one label. Keep rows for buyers who bought nothing later. Omit buyers
whose first purchase was on or after 1 August. A cutoff with no earlier
buyers, or an end day at or before the start, returns an error.

The byte limit covers the whole result. On a 64-bit host, the IDs and
counts take **294,296 bytes**. Add 2,921 offsets and 9,215 labels at
eight bytes each: **391,384 bytes** total. Scratch space and the shared
index are separate. [Try the arithmetic on eight receipts](purchase-csv.md#export-every-earlier-buyer).

```sh
cargo run --quiet --locked --release --no-default-features --example graph_sweep -- \
  --products 128 --window-bytes 391384 --method bm25 --links 10
```

This evaluates the graph without opening `catalog.csv`. Look for
**65.28% recall@50 ↑** and **0.31476 NDCG@10 ↑**. Try lowering
`--window-bytes` by one. The limit applies before graph construction.

For a later window, run `cargo notebooks snap`. [Lesson 42](buyer-bm25.md#follow-shopper-2738)
uses 467,536 bytes for 3,351 IDs, earlier counts and October–November
labels. Compare the two lists for shopper 2738, then change the number
of slots for everyone.

### Look up one shopper

If you have a log and just need one profile, call `history_for`.
It looks up the shopper by ID and counts distinct purchase days
**before** the cutoff. You can ask for several shoppers at once:

```sh
{{#include ../design/start.txt:counts}}
```

The CSV starts with `row,shopper,item,days`. Find `1,3976,,`.
Shopper 3976 first appears on day 364. Both copies of shopper 0
have the same 24 products, with row numbers 0 and 2.

Add `--products 128` to read just `events.csv`. For your own folder
use `--data path/to/folder` and supply its actual width. Without
`--products`, the example reads `catalog.csv` to get the width.
The example [streams named columns](purchase-csv.md#read-your-own-file).
`--max-events 79150` fits exactly. A limit of `79149` rejects the last record before
returning any counts.

```rust,ignore
let counts = log.history_for(304, &[0, 3976, 0], 416)?;
assert_eq!(counts.shape(), (3, 128)); // bundled catalog
assert!(counts.row_lengths().eq([24, 0, 24]));
assert_eq!(counts.row(0)?, counts.row(2)?);
```

Each ID gets a row in request order, even if it appears twice.
An unknown shopper or one with only later purchases gets an empty row.
Choose a fallback for that row before running cosine search, which
needs a nonzero query. Supply at least one ID.

On a 64-bit host this result needs **416 logical bytes**: four offsets
and 48 product–count pairs at eight bytes each. Try a budget of `415`
instead of `416`. The call returns an error rather than a partial list.
The log, temporary counters and spare capacity are separate.

Try the same three rows on other dates. The preview uses the bundled
events and 64-bit byte counts. Copy the flags into the command above to export **all three**
rows together.

<div class="tr-response" data-history-rows data-review-view hidden role="group" aria-label="Explore purchase counts, CSV rows and output size at different cutoffs">
<template><!--
{{#include ../design/selected-history-days.json}}
--></template>
</div>

* Select **Day 364** with **Matrix · exact fit**, then **Day 365**. The two
  purchases on day 364 appear in the middle row only on the second
  cutoff. They add 16 bytes, taking the total from 512 to 528.
* Preview **row 0** on **1 October**. Product 20, a doormat, appears
  once with a count of four. It sold to this shopper on days 58, 78,
  162 and 230. A repeat changes the count without adding another cell.
* Choose **Session · exact fit** and move the date. The CSV changes
  but the [reusable buffer](#borrow-one-history-row-at-a-time) stays
  at 1,536 bytes. Try **Session · 1 byte short** even on day zero.

The [active products example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/active_products.rs)
uses one row to build a word profile. Here `text` has one row per product.

```rust,ignore
{{#include ../examples/active_products.rs:history}}
```

Already have the snapshot for that day? Borrow `past.history().row(i)?`
using the row number in `past.shoppers()`. Use the snapshot for item
ages, population counts or [similar shoppers](shoppers.md).
[Compare the cost of the two lookups](#one-request-or-every-shopper).

### Borrow one history row at a time

If you finish using one row before asking for the next, keep a
`HistorySession` per caller. The session shares the log. You can change
both the date and the shopper on every call.

```rust,ignore
let mut reader = log.history_session(log.history_session_bytes())?;
for (day, id) in [(304, 0), (304, 3976), (121, 0)] {
    let row = reader.row(day, id);
    println!("{id}: {} products before day {day}", row.len());
}
```

The bundled log gives **24, 0, 15** products, in that order. The
slice contains `(product ID, purchase days)` pairs in product order.
Use it before the next call. To keep several rows, use `history_for`.

Try the same CSV export with `--session-bytes` in place of `--max-bytes`:

```sh
cargo run --quiet --locked --no-default-features --example history -- \
  --counts-before 304 --shopper 0,3976,0 --session-bytes 1536
```

The CSV stays the same. The budget now covers a reusable workspace:
four bytes for a day counter and eight for a result slot per catalog
product. That’s **1,536 bytes** for 128 products and **34,524 bytes**
for 2,877. This can exceed the size of a small result. It stays fixed
as the number of requests grows. The input log, ID list, CSV writer
and stack are separate.

We made **11,099 single-ID requests**, including repeated IDs.
Both paths returned the same 297,807 product counts.
Creating a matrix for each ID made **58,107 heap requests**. After
setup, the session made **none**. This measures allocation activity
during lookups, separate from the RAM needed to load the log.

<details>
<summary>Heap use for individual requests on both catalogs</summary>

Each lookup asks for **one ID**. The columns show a new one-row
matrix → a borrowed row. Heap requests include reallocations; bytes
include growth. Session bytes are reserved once, before counting.
The [allocation probe](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/history-session-protocol.md)
checks the same IDs and rows before and after measuring.

{{#include ../design/history-session.md}}

</details>

To turn that slice into recommendations, [pass it to a reusable
projection](live-profiles.md#pass-the-slices-along). Move the date
from day 364 to 365 and see what shopper 3976 gets first.

### How much memory does the index keep?

On 2,877 products, the event index kept **125,136 fewer bytes
(8.53%)** than copying the product matrix into a log. That saving
applies once per shared log. The [caller’s buffer](#borrow-one-history-row-at-a-time)
still needs 12 bytes per product.

* **Fit** learns the words in the product names and builds a full log.
* **Clone** copies an existing matrix into a full log. This is the
  comparison to use if another part of your app already has the vectors.
* **Events** uses `PurchaseHistory::new` with the same purchases.

<div class="tr-figures">
<img src="assets/benchmark-event-history-retained.svg" loading="lazy" alt="Retained heap ↓ in KiB on 2,877 products: Fit 1,470.09, Clone 1,432.29, Events 1,310.09.">
<img src="assets/benchmark-event-history-allocated.svg" loading="lazy" alt="Cumulative allocated MiB ↓ during construction on 2,877 products: Fit 9.369, Clone 8.358, Events 8.238.">
</div>

**Logical bytes** count the stored entries, IDs and offsets.
`log.storage_bytes()` reports this for `PurchaseHistory`. **Retained
bytes** include unused capacity. **Allocated bytes** also count
temporary work, including a copy of the input events in each run.
Heap requests include growth. None of these measures is peak process RAM.

{{#include ../design/event-history.md}}

All three builds matched the counts for **11,099 requests** and the
products sold in the seven days before each cutoff.
[Run the allocation probes](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/retail-runner.md#measure-history-index-construction)
on either catalog.

### How much does a window allocate?

For **2,877 products on 1 October**, returning the IDs, counts and
labels directly required **53.58% fewer allocated bytes**. After
the call, the same result occupied **34.93% less heap**. The index
was already in memory for both methods.

<div class="tr-figures">
<img src="assets/benchmark-purchase-window-allocated.svg" loading="lazy" alt="Allocated MiB ↓ for an October window on 2,877 products: Snapshot 3.660, Events 1.699.">
<img src="assets/benchmark-purchase-window-retained.svg" loading="lazy" alt="Retained KiB ↓ for the same outputs: Snapshot 2,656.00, Events 1,728.27.">
</div>

**Snapshot** prepares ages and popularity, then releases them when
you take the counts. **Events** visits the indexed purchases twice:
once to count the cells and check the budget, once to fill the exact
space. It made six heap requests instead of 87, with no resizing.
The extra pass is over memory, not the CSV.

<details>
<summary>All eight comparisons · August (day 243) and October (day 304)</summary>

**Counts** includes the shopper IDs. **Window** also includes 61 days
of labels. All rows and values matched. Allocated bytes include
temporary work and growth. Retained bytes include spare capacity.
These counters measure neither elapsed time nor peak process RAM.

{{#include ../design/purchase-window.md}}

[Reproduce the comparison](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/retail-runner.md#measure-an-owned-purchase-window)
· [Read the Rust implementation](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/src/baskets/window.rs)

</details>

## Build the six inputs

`catalog.csv` holds the 128 products with the most distinct early buyers.
`events.csv` contains **79,150 purchase days** across **3,977 shoppers**,
counting each shopper–product–day once. A label of `1` means the product
was purchased at least once in the next window; `0` means no purchase was
recorded. Shopper and product IDs are keys, never inputs.

| Column | Information available at the cutoff |
| --- | --- |
| `buyers` | Distinct shoppers who bought the product. This is the **popularity** baseline. |
| `recent_buyers` | Distinct buyers in the preceding 30 days. |
| `days` | Days this shopper bought this product. This is the **repeats** baseline. |
| `distinct_items` | Different catalog products in the shopper’s history. |
| `similarity` | **Text cosine** between the description and the shopper’s purchase-day-weighted TF-IDF profile. |
| `co_purchase` | Similarity to other products in the history using shared buyers. Weight by purchase days, exclude the item’s own match, divide by all purchase days. |

See [how the sparse matrix and text vectors work](features.md).
Each baseline sorts by its single column, highest first. Ties keep catalog
order. The neural model learns a score from the six columns:

```yaml
{{#include ../examples/retail/ranking.yaml}}
```

### Check the purchase history

Use the generated `study.yaml` to [compare the inputs](analysis.md).
Replace `EXAMPLE` with the suffix printed by `cargo playbook --only retail`.

```sh
cargo tabrivet describe runs/playbook.EXAMPLE/retail/study.yaml --correlate days,days_since,similarity,co_purchase
```

- **Zero or missing?** In validation, `days` is zero for 342,814 candidates.
  For these same rows `days_since` is missing: there was no earlier purchase
  to measure from. The other **30,946** rows match the nonzero entries in
  the [purchase matrix](features.md).
- **How many products changed?** `buyers` exceeds its training maximum
  of 573 on **5,840 rows**. That is just **two products** (IDs 56 and 125)
  repeated for all 2,920 shoppers.
- **Which rows count?** `days` and text `similarity` have a correlation
  of **+0.56** across 241,152 training candidates. `days` and `days_since`
  have a correlation of **−0.30** on only 26,084 previously purchased
  candidates. Compare model scores on the same rows before dropping an input.

## Which features helped?

The `study.yaml` recipe adds a seventh candidate input: `days_since`
the shopper’s last purchase of this item. Replace `EXAMPLE` with your run suffix.

```sh
cargo tabrivet tune runs/playbook.EXAMPLE/retail/study.yaml --grid examples/retail/ablation.yaml --run runs/retail-inputs
```

```yaml
{{#include ../examples/retail/ablation.yaml}}
```

Each row below uses the same CSV files, network width, epoch budget and
three seeds. Convert the [grid’s loss](tuning.md#compare-feature-sets)
to **validation NDCG@10 ↑** with `1 − score`.

| Inputs | Seed 42 | Seed 7 | Seed 123 | Mean ↑ |
| --- | ---: | ---: | ---: | ---: |
| First five | 0.5146 | 0.5127 | 0.5133 | 0.5135 |
| **Add co-purchases** | **0.5131** | **0.5140** | **0.5162** | **0.5144** |
| Also add days since | 0.5119 | 0.5154 | 0.5134 | 0.5136 |

Co-purchases helped two seeds and hurt one. The mean gain was only
**0.0009** on this window. The selected six-input recipe uses the first
declared seed, 42. Validation chose epoch 5; training stopped at epoch 8.
All charts use that model. No test scores entered selection.

## What does the fitted ranker use?

Open `retail/ranking/shuffles.json` after `cargo playbook --only retail`.
For each shopper, we shuffled the text and co-purchase scores among
their 128 products. The pair always came from one product. Purchases
and the other four inputs stayed in place.

<div class="tr-figures">
<img src="assets/benchmark-shuffle-retail.svg" alt="Validation NDCG@10, higher is better. Original 0.5131, shuffled text 0.5053, shuffled co-purchase 0.4883, both shuffled 0.4493.">
</div>

Across ten shuffles, **NDCG@10 ↑** fell by **0.0077** for text alone,
**0.0248** for co-purchases alone and **0.0638** for both together.
Of 2,920 validation shoppers, 1,161 bought a catalog product and count
in these averages. [Compare individual rounds](embeddings.md#try-a-different-shuffle).

Why is **0.0248** larger than the **0.0009** gain above? Here we
disrupt a signal the fitted ranker learned to use. In the earlier
comparison we trained new models that could adapt to its absence,
then averaged across three seeds.

## Read a shortlist

After choosing the recipe, `cargo playbook --only retail --test` also
creates `test.csv` and `test-baselines.json`. Join the `item` column in
`ranking/ranked.csv` to `examples/retail/catalog.csv`. Here are the first
three rows for shopper 0 on 1 October. Scores order this shopper’s items;
they are not probabilities.

<details class="tr-reveal">
<summary>Rank 1: green alarm clock · Rank 2: red alarm clock · Rank 3: red lunch bag. Which sold?</summary>
<ol>
<li><b>Green alarm clock</b>Score 4.274 <strong>Purchased</strong></li>
<li><b>Red alarm clock</b>Score 4.238 <strong>Purchased</strong></li>
<li><b>Red lunch bag</b>Score 3.786 <span>No purchase</span></li>
</ol>
<p>Both clocks had four previous purchase days. The first match is at rank 1, so this query contributes 1 to MRR@10. Earlier purchases were eligible again.</p>
</details>

For serving, create a snapshot at the prediction date. The same code
computes the features without labels. In the notebook, after training,
pass `None` to rank all products in memory:

```rust,ignore
let december = log.before(365)?;
let lists = december.rerank(&model, None, 128, 10)?;
for (id, items) in december.shoppers().iter().zip(&lists).take(3) {
    println!("{id}: {items:?}");
}
```

The event log ends in November; there are no outcomes here to evaluate
December. New shoppers have no profile. Use a separate fallback such as
recent popularity. For a file, `december.candidates_csv(&path)?` exports
shoppers × products rows. To score a subset or stream scores, see
[the two-stage example](candidates.md#send-only-retrieved-rows-to-ranknet).
`PurchaseLog` accepts 2–4,096 products. To make an old purchase count
less, try a [half-life in days](features.md#give-recent-purchases-more-weight).
[Compare counts and decay](decay.md) on the same later purchases.

## Reuse one log

For a backtest, build one `PurchaseLog` and call `window` for each date.
On **302,614 purchases** across **2,877 products**, preparing four
windows took **24.023 → 5.729 ms**. Peak process RAM fell from
**23.016 to 16.258 MiB**. Every shopper, purchase count and label matched.

```sh
cargo xtask history-speed --archive
```

**Before**, each cutoff copied and sorted earlier purchases. **Packed**
groups purchases by shopper once, in date order. A day and product together
take four bytes for this catalog. If any day exceeds 1,048,575, the log
uses eight bytes per purchase to keep every date exact.

<div class="tr-figures">
<img src="assets/benchmark-history-time.svg" loading="lazy" alt="Median preparation time in ms ↓. Four windows: 24.023 to 5.729. One early window on sorted input: 3.181 to 2.882.">
<img src="assets/benchmark-history-peak.svg" loading="lazy" alt="Median peak RAM in MiB ↓. Four windows: 23.016 to 16.258. One early window on sorted input: 13.445 to 13.258.">
</div>

**Rolling** prepares April, June, August and October in turn. **Early**
prepares only April. **Ordered** repeats Early with the input sorted by
day, shopper and product. **Late** prepares October. **Serving** uses
only purchases before October and needs no labels. Switch from **Count**
to **Decay** to also compute [weights with a 60-day half-life](features.md#give-recent-purchases-more-weight).

<div class="tr-response" data-history-costs hidden role="region" aria-label="Compare purchase history preparation, wall time and peak RAM over six rounds">
<template><!--
{{#include ../design/history-costs.json}}
--></template>
</div>

**Try Ordered · Count on 2,877 products.** Select **Build log**.
With sorted input, the old log took only **0.567 ms** to build. Grouping
by shopper took **2.171 ms**. Switch to **Snapshots** and **Labels**:
the savings there just outweighed the extra setup. The full process
finished sooner in only three of six rounds.

Preparation ↓ includes building the log, snapshots and any labels.
Wall time ↓ and peak RAM ↓ cover the whole process, including CSV input,
text features, any sorting of the input and output checks. These runs
stop before fitting or scoring a model.

<details>
<summary>All 20 jobs, including the time spent in each step</summary>

Each arrow compares medians from six rounds on one Apple M5 Pro CPU
thread. Δ is the median of **Packed minus Before within each round**.
“Lower” counts rounds where Packed used less time or memory.

{{#include ../design/history-costs.md}}

Compute preparation for each process before taking the median. Adding
the three medians below can give a different number. A dash means no
labels were requested.

{{#include ../design/history-stages.md}}

</details>

### Why use four bytes?

The first index used eight bytes per purchase. Even for April, it
held all 302,614 purchases, where the old code copied just the 91,195
earlier ones. Three jobs used over 1 MiB more peak RAM. With smaller
records, all three used less than their controls.

{{#include ../design/history-flags.md}}

Each column compares against its own six fresh control runs.
[Read the method and replay both comparisons](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#preparing-purchase-histories).

## One request or every shopper?

On 1 October, shopper 0 had bought **115 products** from the large
catalog. Their count row takes **936 bytes**. Preparing all 3,602
rows takes **1,332,488 bytes** for the counts and offsets alone.
What does it cost to get just the row we need?

Both methods start with the same purchase log in memory. **Snapshot**
builds a fresh snapshot and selects the requested rows. **Direct**
uses [`history_for`](#look-up-one-shopper). Both return the same count
matrix. If you reuse a snapshot you already have, you can skip the
preparation step we measure here.

Try the three requests. **Single** asks for shopper 0. **Mixed**
asks for eight rows, including shopper 0 twice and three empty rows.
**All** asks for every earlier shopper in ID order. For All, Snapshot
can transfer the matrix directly with `into_history`.

**For one shopper, use Direct.** With 2,877 products, a warm request
took **1,356.43 µs → 0.73 µs**. The returned row was identical.
Direct allocated 12,548 bytes instead of 3,281,248. Peak process RAM
stayed close: **16.68 → 16.88 MiB**. The six pairs ran on a
[single CPU caller on Ubuntu](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/retail-runner.md#check-the-two-hosted-comparisons).

<div class="tr-response" data-selected-history hidden role="group" aria-label="Compare history lookup time and peak RAM by catalog, shopper list and round">
<template><!--
{{#include ../design/selected-history-costs.json}}
--></template>
</div>

**Warm request** is the average time to return and release one list
of rows, repeated 256 times. **p99** is the time by which 99% of calls
finished, measured in separate processes. Compare **Peak RAM** too:
both processes read all events and build the same log before the first
request. **Allocated bytes** include the initial allocations and
positive growth during one lookup in a separate run.

Select **All**. Direct now visits every shopper. On 2,877 products
it saved **18.95%** in paired warm time and **34.84%** in allocated
bytes. On 128 products each method won three warm pairs. If you
also need ages or population counts, a snapshot gives you those
along with the full history.

<div class="tr-figures">
<img src="assets/benchmark-selected-history-warm-2877.svg" loading="lazy" alt="Warm microseconds per request ↓ for one, eight and all 3,602 shoppers on 2,877 products.">
<img src="assets/benchmark-selected-history-ram-2877.svg" loading="lazy" alt="Peak process RAM in MiB ↓ on 2,877 products, including the purchase log.">
<img src="assets/benchmark-selected-history-warm-128.svg" loading="lazy" alt="Warm microseconds per request ↓ for one, eight and all 3,351 shoppers on 128 products.">
<img src="assets/benchmark-selected-history-ram-128.svg" loading="lazy" alt="Peak process RAM in MiB ↓ on the bundled 128 products. Each chart starts at zero.">
</div>

<details>
<summary>Count rows, allocated bytes and heap requests on both dates</summary>

Day 121 is 1 April and day 304 is 1 October. Count distinct purchase
days **before** each date. The last two columns show Snapshot → Direct.
Output bytes count just the resulting matrix on a 64-bit machine.

{{#include ../design/selected-history-heap.md}}

</details>

<details>
<summary>Time and peak RAM for October · all six requests</summary>

Each side shows a median of six processes. Paired Δ is the median of
the differences within rounds, Direct minus Snapshot. ↓ Lower is
better. ↑ Higher is better.

{{#include ../design/selected-history-costs.md}}

</details>

Run `cargo xtask selected-history --archive` to check the
[frozen counts, measurements and recommendation](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#look-up-selected-shoppers).

## Runtime and RAM

Single native Rust CPU runs on an Apple M5 Pro, macOS, Rust 1.100.1, one
thread. Each row below used a **fresh process**. The runs overlap in
scope; do not add their times.

| Work | Time ↓ | Peak RAM ↓ |
| --- | ---: | ---: |
| Full test recipe, including features, fit and ranked files | 3.52 s | 10.42 MiB |
| Selected fit, including validation and checkpoints | 2.05 s | 10.02 MiB |
| Score 428,928 test rows three times | 0.334 s | 7.72 MiB |

```sh
cargo tabrivet train runs/retail-inputs/selected.yaml --run runs/retail-refit --quiet
cargo tabrivet benchmark runs/retail-refit/best.safetensors runs/playbook.EXAMPLE/retail/test.csv --batch-size 128 --passes 3
```

For `test.csv`, use the **test** run’s suffix. The fit timer excludes
input checks; peak RAM includes them. The saved model was **3,244 bytes**.
For 10,053 warm 128-row batches, **p50 / p95 / p99 ↓** were **13.88 /
16.33 / 24.79 µs**. These measure encoded-batch scoring. **Throughput ↑**
of **3.85 million rows/s** includes reading CSV. Neither includes feature
building, sorting the top ten or network traffic.

### Cost of the shortlist report

We ran the same full test recipe three times per build, alternating
which ran first. Medians from `ranking/runtime.json`:

| Report | Recipe time ↓ | Peak RAM ↓ |
| --- | ---: | ---: |
| Original scores at 10 | 2.80 s | 9.64 MiB |
| Five metrics at 1, 3, 5, 10, before [MAP](rank-map.md) | 2.75 s | 9.67 MiB |

The timing ranges overlapped (2.75–2.82 s vs 2.74–2.88 s). These runs
show similar cost. All six produced identical predictions, ranked lists
and original scores. [Inspect all six runs and the per-length scores](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-retail-shortlists.json).

[Measurements, hashes and per-seed scores](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/results/native-retail-604eb12.json)
· [Source and filtering rules](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/README.md#recommend-products-from-earlier-purchases)
· D. Chen (2015), [Online Retail](https://doi.org/10.24432/C5BW33), UCI,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
