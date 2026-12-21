# Rank and recommend

A ranker learns which candidate should come first. It returns a **score**
for each row. Higher is better within a query. A negative score can win;
it is not a probability.

Choose a question: [new diners](#rank-restaurants-for-new-diners),
[star ratings](#predict-a-star-rating),
[hidden site visits](msweb.md),
[repeat purchases from real shopping logs](retail.md),
[retrieval before ranking](#count-retrieval-misses), [car search](#rank-car-options)
or [synthetic book preferences](#recommend-books).

## Rank restaurants for new diners

Each diner in [UCI Restaurant & consumer data](https://doi.org/10.24432/C5DP41)
rated a few venues from 0 to 2. A diner belongs to exactly one split.
The model sees preferences and venue attributes available before a visit.
It cannot see the diner ID, venue ID, food rating or service rating.
Before training, [step through one diner’s 17 comparisons](rank-pairs.md#follow-one-update).
Then [add distance and cuisine](dining.md#try-a-pair) to see which tied scores move.

```yaml
{{#include ../examples/restaurants/ranking.yaml}}
```

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo tabrivet evaluate runs/dining/best.safetensors examples/restaurants/validation.csv
cargo tabrivet rank runs/dining/best.safetensors examples/restaurants/validation.csv --item venue --top-k 3 -o runs/dining/ranked.csv
```

Read `ranked.csv` as a reordering of each diner’s **rated candidates**.
An unrated restaurant is missing evidence, not a negative example. There
are 238 validation ratings from 28 new diners. Venues may repeat across
splits. The exercise measures re-ranking, not discovery across a city.
To make another validation split from the training ratings, [hold out
complete diners](folds.md#check-the-overlap). Shuffling rows alone put
55 to 63 diners on both sides in each of five folds.

To compare a baseline, pass sorted `(group, grade, score)` triples to
`tabrivet::ranking::evaluate_scores`. It applies the same tie rule and
query weights as the model. A simple starting score is a venue’s average
training rating, falling back to the global training average.

### Does re-ranking help?

Run `cargo notebooks ranking` to compare two baselines on the same rows.
For **input order**, give every candidate a score of zero. Stable ties
keep the CSV order, which here is ascending venue ID within each diner.
**NDCG@10 ↑** rewards placing highly rated venues near the top. Higher
is better, with 1 for an ideal order.

| NDCG@10 ↑ | Eligible diners | Input order | Venue mean | RankNet |
| --- | ---: | ---: | ---: | ---: |
| Validation · 238 ratings | 23 / 28 | 0.8106 | 0.8496 | 0.8557 |
| Test · 251 ratings | 26 / 28 | 0.8479 | 0.8107 | 0.8481 |

On test, RankNet beat the venue mean but **barely changed average quality
over input order**. Five validation and two test diners had no positive
ratings, so all methods skipped them. With so few eligible diners, this
example teaches evaluation and offers little evidence for changing a
production ranking.

Have several fits of the same recipe? [Average scores before sorting](ensemble.md#rank-the-mean-score)
to produce one top three per diner. The average of the three NDCGs
answers a different question: how well does a typical single fit rank?

## Serve one list at a time

Use `Predictor::rank_session(k)` when an application needs only the
best candidates. Each call ranks **one complete list**. For example,
load the [restaurant model](#rank-restaurants-for-new-diners) once and
serve two diners:

```sh
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

For diner **U1004**, the first result is venue **135106**, score
**0.178037**. Its `index` is **7**: the eighth venue in this diner’s
input. The next call starts again at zero. Compare both lists with
`ranked.csv` or [read the complete Rust example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/rank_session.rs).

```rust
use tabrivet::{Predictor, Row};

fn show(model: &Predictor, queries: &[Vec<Row<'_>>]) -> anyhow::Result<()> {
    let mut session = model.rank_session(3)?;
    for candidates in queries {
        for hit in session.rank(candidates)? {
            println!("Input row {} · score {:.6}", hit.index, hit.score);
        }
    }
    Ok(())
}
```

Keep candidate IDs beside your rows. An index identifies a **position
in this list**. Filter out unavailable items first. Equal scores keep the
earlier row, including at the cutoff. Short lists return every candidate.
The returned `&[RankedRow]` borrows the session; use `.to_vec()` to keep
it across calls. You can reuse the session after an input error.

| What you have | Call |
| --- | --- |
| Numeric or categorical values in schema order | `session.rank(&rows)?` |
| Dense inputs from `model.transform_batch(&rows)?` | `session.rank_transformed(&dense)?` |
| [Fitted sparse inputs](predict.md#score-sparse-inputs-on-cpu) | `session.rank_sparse(&csr)?` |
| [Original hidden vectors](predict.md#score-learned-vectors) from this exact model | `session.rank_embeddings(&vectors)?` |

Pick `k` from 1 to 65,536. Each query must fit the corresponding
[batch limits](predict.md#use-the-rust-api). For larger lists, `rank`
on the command line can stream a query across several batches.
Cache encoded rows or unmodified vectors with the model’s `content_sha256`;
the width alone cannot identify how they were made.

The CPU session reuses one row’s numeric channels, two hidden vectors
and space to select and return `k` results. It [looks up categorical
weights directly](rank-inputs.md#try-two-restaurant-models). The example
reports **224 bytes** of buffers on a 64-bit Mac, even with the venue ID.
`buffer_bytes()` excludes the model, caller inputs, stack and allocator
overhead. It measures a different quantity from process peak RAM.
Use one session per caller. Each runs on one CPU thread. With `torch`,
load on CPU; an uncached model needs an additional packed copy per
session. Close scores can round differently in LibTorch batch calls.

[Compare the two APIs on 284 lists](rank-session.md#compare-one-round).
The warmed session avoided allocations on all twelve inputs. It was
faster in every round with cached vectors and slower in every round
with raw Retail rows. The [new width-16 scoring loop](rank-projection.md)
reduced warm time for both APIs on dense inputs, parsed rows and CSR.

Have several fits? [Reuse one session across resident rankers](ensemble.md#serve-one-diner-at-a-time).
`Ensemble::rank_session(k)` takes raw, dense or sparse inputs. It
averages all members’ scores **before** deciding which items to keep.

## Predict a star rating

How many stars would a viewer give a movie? Use
`tabrivet::ranking::ratings` when the **value** matters. A ranker could
put five stars ahead of three while predicting both values badly.

Give viewers and movies separate zero-based IDs. Build each mapping
from training rows only. In this example the first viewer gave two
movies five and three stars. The second rated just the second movie.
Keep the fourth rating for validation. Leave unrated pairs out.

```rust
use tabrivet::ranking::ratings::{Config, Rating};
let train = [
    Rating { user: 0, item: 0, value: 5. },
    Rating { user: 0, item: 1, value: 3. },
    Rating { user: 1, item: 1, value: 1. },
];
let valid = [Rating { user: 1, item: 0, value: 3. }];
let config = Config::new(4, 42);
let bytes = config.fit_bytes((2, 2), train.len())?;
let fit = config.fit((2, 2), &train, &valid, bytes)?;
assert_eq!(fit.model.predict(u32::MAX, u32::MAX)?, 3.);
# Ok::<(), anyhow::Error>(())
```

Here `4` is the number of factors and `42` is the seed. Try zero
factors first: the estimate is the training mean plus a viewer bias
and a movie bias. Factors add the dot product of the two learned rows.
Compare validation RMSE on the same pairs. `fit.model` keeps the first
epoch with the lowest validation RMSE. Predictions can fall outside 1–5.

Pass `u32::MAX` for an unknown ID. With one unknown, the model keeps
the other side’s bias and skips the dot product. With two unknowns
you get the training mean: `(5 + 3 + 1) / 3 = 3`.

`fit_bytes` counts two copies of both tables, shuffle indices and the
loss history. It excludes the input ratings and allocator overhead.
For serving, save the two ID maps alongside `fit.model.parameters()`.
[`Model::from_parameters`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/src/ranking/ratings.rs)
and `predict` work without the `train` feature.
[See the MovieLens split and its cold movies](bench-atlas.md#what-the-split-can-hide).

### Rate a movie with no history

If the movie is new but you know its genres, `ColdItems` can adjust
the viewer’s usual rating. Fit it on the same training ratings as the
factor model. Keep using the factor model for movies it knows.

Continue the example above. The first training movie has tags 0 and 1,
the second has only tag 1. The new movie has only tag 0.

```rust,ignore
use tabrivet::ranking::ratings::ColdItems;

let tags: &[&[u32]] = &[&[0, 1], &[1]];
let bytes = ColdItems::fit_bytes(2, 2)?;
let cold = ColdItems::fit(&fit.model, &train, tags, 2, 10., bytes)?;
let prediction = cold.predict(0, &[0])?;
assert_eq!(cold.predict(0, &[])?, fit.model.predict(0, u32::MAX)?);
```

List the training movies in ID order. Within a movie, sort the tag IDs
and remove duplicates. For each genre, measure how far viewers’ ratings
fall above or below their usual scores. The `10.` gives the overall
offset the weight of ten ratings when estimating one viewer’s offset.
A new viewer gets the training mean plus the overall genre offsets,
averaged across the movie’s tags. For serving, keep the user and tag
maps with `cold.parameters()`.

On MovieLens, only 36 of 20,000 official test ratings needed this
fallback. To test it on more ratings, we [held out whole movies](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/bench_atlas/ratings/cold-items-scores.md)
from both training and validation. Using personal genres lowered RMSE
from 1.08158 with the viewer’s usual score alone to 1.04890. Depending
on the seed, 120–124 of 459 viewers had higher mean squared error.

## Rank car options

The car recipe treats each combination of price, door count and boot size
as a query. Within that group, 36 combinations of maintenance, seats and
safety compete. The `option` column names them.

```yaml
{{#include ../examples/cars/ranking.yaml}}
```

```sh
tabrivet check examples/cars/ranking.yaml
tabrivet train examples/cars/ranking.yaml --run runs/search
tabrivet evaluate runs/search/best.safetensors examples/cars/validation.csv
tabrivet rank runs/search/best.safetensors examples/cars/validation.csv \
  --item option --top-k 3 -o runs/search/ranked.csv
```

Expect 24 results: three for each of eight queries. `predict` instead
writes a single `score` column in input order. `rank` and `recommend` are
the same operation. Output is `group,rank,item,score` with ranks starting at 1.

## Prepare your own groups

1. Give every row a nonempty group ID. Sort each CSV in ascending **UTF-8
   text order** after trimming. For numbers, use `01, 02, 10` or sort
   lexically (`1, 10, 2`). IDs can use up to 256 bytes.
2. Use integer relevance labels from 0 to 31. Each training query needs
   at least two different grades. Split by query and check for shared IDs.
3. Set `batch_size` to at least the largest training query. Each update
   uses one whole query. `shuffle_batches` sets the number of queries in
   a shuffle block. Scoring can cross batch boundaries.
4. At prediction time, supply one row per eligible item. Filter unavailable
   products first. Exclude previously seen items only if repeats are
   ineligible for your task. Repeated item IDs count as separate
   candidates. Ties keep input order. Groups shorter than k return all items.

TabRivet uses [RankNet](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/).
It compares unequal grades using logistic loss on the score difference.
Above 4,096 pairs per query, it draws 4,096 distinct pairs without
replacement. The seed and update counter determine the sample, so each
epoch can compare different items and resume reproduces the next sample.
On large queries the Rust trainer runs the network across threads, then
compares scores across the entire query.
Run `cargo tabrivet check examples/cars/ranking.yaml` to see
[the pair count and sampling budget](rank-pairs.md#how-many-pairs-fit).

### Weight the first ten results

Moving a favorite from rank 11 to rank 1 changes the first page.
Moving it from rank 12 to rank 11 leaves that page alone. By default,
RankNet gives both comparisons the same weight. Set
`training.rank_weighting: ndcg_at_10` to give more weight to the swaps
that would change [NDCG@10](#check-the-first-ten-results) the most.

Try both rules on the same diners. The grid runs three seeds per rule:

```yaml
{{#include ../examples/restaurants/weighting.yaml}}
```

```sh
cargo tabrivet tune examples/restaurants/ranking.yaml \
  --grid examples/restaurants/weighting.yaml --run runs/diner-weights
```

Read `leaderboard[].mean_score` in `runs/diner-weights/report.json`.
It is **1 − mean validation NDCG@10 ↓**. Lower is better. `uniform`
is the default and is omitted when saving a recipe. The winner uses
the first listed seed. Keep the test ratings out of this choice.

To train on your own data, put `rank_weighting: ndcg_at_10` inside
`training` in YAML, or `rank_weighting = "ndcg_at_10"` under `[training]`
in TOML. In Rust set `config.training.rank_weighting = RankWeighting::NdcgAt10`.
Use a new run to change the rule. `resume` restores the original one.

**What changes during an update?**

1. Rank the current scores for the entire training query. Earlier rows
   win ties, even if the grades differ. Compute positions before updating
   the model, with dropout active if configured.
2. Keep the [same selection of pairs](rank-pairs.md#how-many-pairs-fit).
   For each pair, ask how far NDCG@10 would move if those two rows
   traded positions. Use the size of that change, regardless of sign.
   Two rows below the first ten get zero weight.
3. Take a weighted mean of the pair losses, holding the weights fixed
   during this update. The query still gets one optimizer step. If every
   sampled pair misses the first ten, give those same pairs equal weight.

A high weight cannot distinguish candidates with identical inputs.
See [the same diner with 17 different weights](rank-pairs.md#inspect-the-weights).
Compare quality on full validation lists: a change to the training
objective does not guarantee a better order.
In the [three-seed comparison](rank-weighting.md#did-the-improvement-repeat),
Swap won validation on Retail, but only one seed improved on test.

### Sample training alternatives

Suppose a visitor saw areas **1** and **4** and you hid area **3**.
Block all three when drawing alternatives. Include the hidden area once
as the positive training row. Do this **before** training so every model
in a comparison sees the same queries.

```rust,ignore
use tabrivet::ranking::sample_unseen;

let blocked = [1, 3, 4]; // sorted, distinct, zero-based
let alternatives = sample_unseen(294, &blocked, 31, "negatives:visitor7")?;
assert_eq!(alternatives.len(), 31);
assert!(alternatives.iter().all(|id| !blocked.contains(id)));
```

The sampler draws uniformly without replacement. It samples **positions**
among eligible items, then walks the sorted exclusions to recover IDs.
Here positions `0, 1, 2` map to `0, 2, 5`. You only supply the catalog
size and blocked IDs, even with millions of items. The output is sorted.
Use a stable key per query and the same Cargo lockfile for exact replay.
Asking for more items than are available returns an error.

In the [Microsoft Web recipe](msweb.md#build-the-ranking-table), this
gives **32 rows per training query**. Each alternative is unobserved,
not a known dislike. For validation, block only the visible visits and
rank **all** remaining areas. Sampling away hard alternatives at evaluation
time can make the same ranker look better.

## Check the first ten results

- **NDCG@10 ↑** rewards high grades near the top. At one-based position `r`,
  add `(2^grade − 1) / log2(r + 1)` for the first ten results. Divide by
  the best possible sum for the query. A perfect order scores 1.
- **MRR@10 ↑** uses `1 / r` for the first positive grade, or zero if none
  appears in the first ten. For example, a first hit at rank 2 scores 0.5.
- Each query has the same weight. Zero-gain queries are counted in
  `skipped_zero_gain` and left out of both averages. Evaluation needs at
  least one positive grade. The highest mean NDCG@10 selects the model.

For Car Evaluation, [shuffle related inputs](embeddings.md#shuffle-related-inputs-together)
within each of the eight validation searches:

```sh
cargo tabrivet importance runs/search/best.safetensors examples/cars/validation.csv --permutations 10 --seed 42 --shuffle-group seats --shuffle-group safety --shuffle-group seats,safety --shuffle-group price,doors,boot
```

<div class="tr-figures">
<img src="assets/benchmark-shuffle-cars.svg" alt="Validation NDCG@10, higher is better. Original 0.9929. Shuffling seats 0.6161, safety 0.5886, both 0.3807 and the three query fields 0.9929.">
</div>

Moving seats and safety together reduced NDCG@10 by **0.6122** on
average. The **query trio** (price, doors and boot size) gave exactly
zero change in all ten rounds. Those three inputs are identical for
all 36 options in a search. This check cannot tell whether the model
uses them to interpret other features.

## Compare shortlist lengths

How many products should you display? For a ranker, `evaluate --detailed`
scores lists of 1, 3, 5 and 10. Use `--top-k` to choose your own lengths.
For example, after [training on diner ratings](#rank-restaurants-for-new-diners):

```sh
cargo tabrivet evaluate runs/dining/best.safetensors examples/restaurants/validation.csv --top-k 1,2,3
```

Suppose the ranked grades for one diner are **0, 2, 0, 1**. Any grade
above zero counts as relevant. The first three positions contain one
match. There are two relevant venues in total.

| At k = 3 | How to read it | Example |
| --- | --- | ---: |
| Hit rate ↑ | Did at least one recommendation match? | Yes (1) |
| Precision ↑ | What fraction of the returned list was relevant? | 1/3 |
| Recall ↑ | What fraction of all relevant items did we find? | 1/2 |
| MRR ↑ | How early was the first match? | 1/2 |
| [MAP ↑](rank-map.md) | How early was each match? | (1/2) ÷ 2 = 1/4 |

Each `at_k` entry averages these values and NDCG **per eligible query**.
NDCG gives higher grades extra credit. All six metrics skip queries
with no positive grade. Precision uses the actual length if a list has
fewer than k items. `hits`, `returned` and `groups_with_hit` are totals
over those same eligible queries. Dividing `hits` by `positive_rows`
weights queries with more positives more heavily than mean recall does.

Read the results in increasing k order. The top-level `ndcg_at_10` and
`mrr_at_10` always refer to ten, even when you request different cutoffs.
Use validation to choose the metric and list length before testing.

```rust,ignore
let report = model.ranking_report(&validation, 256, &[1, 3, 10])?;
for list in report.at_k {
    println!("k={} · recall ↑ {:.1}% · MAP ↑ {:.4}", list.k, list.recall * 100., list.map);
}
```

For a baseline, `tabrivet::ranking::report_scores(rows, &[1, 3, 10])?`
takes sorted `(group, grade, score)` triples. Both APIs accept 1–64
distinct lengths from 1 to 65,536. They share a single top-k buffer sized
for the largest requested length or ten, whichever is greater. A query
can span many scoring batches.
For external `f64` scores, [stream rows or read an exported CSV](rank-map.md#rust-sdk)
with `RankingScores`, `RankingCsv` or `cargo tabrivet score-ranking`.
For repeated IDs, pass the same unpadded spelling on each candidate.
The scorer can [reuse the last checked ID](rank-map.md#when-a-query-id-repeats).

## Count retrieval misses

Suppose a shopper buys a mug and a plate. Search returns the mug and
a bowl. The ranker puts the mug first. If you score only these two
products, recall looks perfect: one match out of one visible purchase.
Against **all purchases**, recall is **½**. The plate never reached the
ranker.

Have sparse scores? Call `scores.report_shortlists(&bought, &[1, 2])?`
to [evaluate them directly](sparse-reports.md). To inspect each pair
of suggestions, [borrow the top two](sparse-reports.md#see-the-suggestions-and-their-scores)
with `scores.rank_each(2, …)`. If you already have the displayed
order, pass best-first IDs:

```rust,ignore
use tabrivet::{matrix::CsrMatrix, ranking::report_shortlists};

// Item IDs: mug 0, plate 1, bowl 2. The second shopper bought a bowl.
let bought = CsrMatrix::from_triplets(2, 3, [(0, 0, 1.), (0, 1, 1.), (1, 2, 1.)])?;
let results = [vec![0, 2], vec![]]; // best first, then a complete miss
let report = report_shortlists(&bought, &results, &[1, 2])?;
assert_eq!(report.at_k[1].recall, 0.25);   // (½ + 0) / 2
assert_eq!(report.at_k[1].map, 0.25);      // first shopper: precision 1 ÷ 2 purchases
assert_eq!(report.at_k[1].hit_rate, 0.5);  // one of two shoppers
```

Use **one list per query**, including empty lists. Item IDs must be
unique within each list. Columns of the sparse label matrix are item IDs;
store grades 1–31 and omit zeros. Only a query with **no positive label**
is skipped. For an eligible query, an empty list scores zero. NDCG uses
the best possible order from the whole label matrix for that query.
`metrics.rows()` counts the supplied IDs, `positive_rows` counts all
positive labels. [Run the two-stage shopping example](candidates.md).

To compare two lists **buyer by buyer**, use the same label rows with
`report_shortlists_by_query`. It returns the same report and calls your
function for each buyer and each requested length, shortest first:

```rust,ignore
use tabrivet::ranking::report_shortlists_by_query;
let mut buyers = Vec::new();
report_shortlists_by_query(&bought, &results, &[2], |row, score| {
    buyers.push((row, score.recall));
})?;
assert_eq!(buyers, [(0, 0.5), (1, 0.)]);
```

Use `row` to look up the original shopper ID. Unlabeled rows produce no
call, so the callback count can differ from the row index.

## How much of the catalog appeared?

**Catalog coverage@k** is the fraction of products appearing at least
once in any top-k list. Count every list, even for people who did not
buy. For relevance scores such as recall, only buyers count.

```rust,ignore
use tabrivet::{matrix::CsrMatrix, ranking::report_recommendations};

// Four products. Only the first shopper bought anything: product 2.
let labels = CsrMatrix::from_triplets(2, 4, [(0, 2, 1.)])?;
let r = report_recommendations(&labels, [vec![2, 0], vec![3]], &[1, 2])?;
assert_eq!(r.ranking.at_k[0].recall, 1.);
assert_eq!(r.exposure[0].catalog_coverage, 0.5);
assert_eq!(r.exposure[1].catalog_coverage, 0.75);
assert_eq!(r.exposure[1].lists_shorter_than_k, 1);
```

The first slot showed products 2 and 3. Adding a second slot brought in
product 0, but one shopper still got just one suggestion. **Coverage
rose from 50% to 75%**. The buyer’s only purchase was already first,
so recall stayed at 100%.

Supply one list per shopper and at least one positive label overall.
The report tracks the best position of each distinct ID up to your
largest cutoff. Use `exposure` on the **final lists** to measure what
people could see. On a [combined pool](features.md#6-combine-two-rankings)
it measures only what could reach the ranker. Wider coverage alone
doesn’t tell you whether the suggestions were relevant. [Compare products
shown with buyers reached](hybrid.md#ten-slots-products-or-people).

## Did the list find anything new?

A shopper bought a mug before the cutoff. Later, they bought another mug,
tea and a strainer. The top two suggestions were the mug and tea.

```rust,ignore
use tabrivet::{matrix::CsrMatrix, ranking::report_discovery};

let past = CsrMatrix::from_triplets(1, 4, [(0, 1, 3.)])?;
let bought = CsrMatrix::from_sorted_rows(4, [[(1, 1.), (2, 1.), (3, 1.)]])?;
let r = report_discovery(&past, &bought, [[1, 2]], &[1, 2])?;
let two = r.at_k[1];
assert_eq!((two.repeat_hits, r.repeat_positives), (1, 1));
assert_eq!((two.new_hits, r.new_positives), (1, 2));
```

That’s **1 of 1 repeats** and **1 of 2 first-time purchases**. Tea counts
at rank 2, not rank 1. “New” means absent from this shopper’s recorded
history. A shopper can contribute to both `groups_with_repeat_hit` and
`groups_with_new_hit`. Read `r.recommendations` for the original ranking
and exposure metrics. Mean recall ↑ gives each labeled shopper the same
weight; dividing total hits by total positives weights purchases equally.

Use `report_discovery_by_query` to compare the same shoppers under two
rules. The callback receives `(row, counts)` once per labeled row and
cutoff, including misses. [See why 432 buyers lost all their first-time
hits](repeats.md) even as mean recall went up.

## Spread similar items apart

Two clocks top the list. The second points in the same direction as
the first in feature space. A cup points in a different direction.
What if a perfect match to an earlier pick costs two rank positions?

```rust,ignore
use tabrivet::{matrix::DenseMatrix, ranking::Diversifier};

let items = DenseMatrix::from_flat(2, vec![1., 0., 2., 0., 0., 1.])?;
let d = Diversifier::dense(&items)?;
let shelf = d.rerank(&[0, 1, 2], 2, 2)?;
assert_eq!(shelf, [0, 2]);
let overlap = d.report_overlap([shelf], 2)?;
assert_eq!(overlap.mean_positive_cosine, Some(0.));
```

The first clock stays first. The second now costs **2 + 2 × 1 = 4**,
so the cup wins with **3 + 2 × 0 = 3**. For each remaining slot,
use the **largest** positive cosine with any previous pick. Ties keep
the original order. An item with no features incurs no penalty. The
overlap report counts pairs involving a zero vector as `missing_pairs`
and leaves them out of the mean.

Give each item its own row, indexed by zero-based ID. Use dense
[embeddings](embeddings.md) or `Diversifier::sparse(&features)` for CSR.
Supply unique IDs in best-first order. For `k` slots, ask the ranker
for `Diversifier::prefix_len(k, penalty)?` IDs. For example, **17 IDs**
suffice for ten slots with penalty 8. Only those IDs are checked and
scored. Run `d.rerank_lists(&lists, k, penalty)?` for several shoppers.
Try [two definitions of similarity](diversity.md#move-the-red-clock)
on the same 2,920 lists, then [time a reusable cache](diversity.md#time-and-peak-ram).

## Recommend books

The synthetic shelf data records reading preferences by visit. A reader
can return in another visit. The model sees the reader, topic and format.
It never sees the title or visit ID as an input.

Try `cargo notebooks retrieval` to [compare formats](analysis.md#what-does-pooling-hide)
before recommending anything. Audio rises from 19 of 40 training rows to
6 of 9 candidates. You can check this change without knowing which books
the readers will choose.

```sh
tabrivet train examples/shelf/recommend.yaml --run runs/books
tabrivet recommend runs/books/best.safetensors examples/shelf/candidates.csv \
  --group reader --item title --top-k 2 -o runs/books/books.csv
```

Nine candidates become six rows. In the bundled example, Ada gets
*Wild Flowers* first and Kai gets *City Sketches*. To serve a different
reader, supply their candidate rows. An unknown reader has no learned
preference yet. Compare with a popularity baseline before deploying.

`--group` defaults to the saved ranking group. Override it to group by
reader instead of visit. You can also recommend with a binary classifier
(class 1 probability), regression or quantile model (larger prediction
wins). Use a task where larger really means better.

Want a **similar title** instead? [Search a catalog](embeddings.md#search-a-csv-of-queries)
with `neighbors-batch`, or use `related` to find alternatives for every book.
