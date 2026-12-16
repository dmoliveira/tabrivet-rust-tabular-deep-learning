# Ranking and recommendations

[Atlas](atlas.md) · [Classification](atlas-classes.md) · [Numeric targets](atlas-numbers.md)

Each **row** is one candidate. A **query** is the whole set being ordered.
**With gain** counts queries containing a positive grade. Only these
queries contribute to **NDCG@10 ↑** and **MRR@10 ↑**, with equal weight
per query. **Positive rows** counts individual positive items anywhere
in a list. Missing counts are raw input cells.

NDCG rewards higher grades near the top relative to the ideal ordering.
MRR only rewards the first positive: 1 for first place, ½ for second,
zero if none appears in the first ten.

The [random-order reference](analysis.md#set-a-baseline-before-fitting)
averages over every possible order within each query. Short lists with
many positives can score well by chance. Compare **within** a dataset.
[Training time and peak RAM](atlas.md#how-long-did-training-take) exclude
construction of the candidate CSVs.

[Compare two RankNet objectives with XGBoost](rank-weighting.md#compare-the-models)
on the same Retail, Microsoft Web and Restaurant inputs over three seeds.
[Compare all six metrics at four list lengths](rank-map.md#compare-the-same-predictions)
on those predictions, or score another ranker’s CSV.
For a separate content retrieval study, [find headlines about the same
story](story-search.md#find-the-same-story) with BM25 and TF-IDF,
then [compare three Rust implementations of BM25](story-engines.md).
For the same catalogs, [see what the index budget covers](story-build.md).

## Car options

One car configuration with a grade from 0 to 3. A search fixes price,
doors and boot size, leaving 36 options. Sort whole search keys by hash
to form 32 / 8 / 8 groups. The classifier sees the same rows individually.

{{#include ../design/atlas-records.md:cars}}

The ranker placed a positive option first in every test query
(MRR = 1). NDCG was slightly below 1 because it also measures the order
of different grades. These are [constructed searches](ranking.md#rank-car-options)
with rule-based grades, not recorded buyer choices.

## Restaurants

One diner–venue pair with a 0–2 rating. Assign diners by ID hash:
82 / 28 / 28. Remove 10 training diners whose ratings never varied,
losing 62 rows. Keep every validation and test diner.
[Step through all 72 training queries](rank-pairs.md#follow-one-update)
to see which venue pairs have different grades.

{{#include ../design/atlas-records.md:restaurants}}

Five validation and two test diners gave no positive ratings. For the
26 included test diners, random order already reached **0.80639**.
The network added **0.04174**. Venues can recur, and the model
[orders only rated venues](ranking.md#rank-restaurants-for-new-diners).
In a [validation-only comparison](dining.md), distance removed all
69 pairs with different ratings but identical inputs. Only one of
three seeds improved on NDCG@10 ↑.
With the original eight inputs, [sampling four of twelve settings](tuning.md#what-did-four-trials-miss)
saved time but missed the best three-seed validation mean in all three draws.
[Resuming after six fits](tuning.md#how-much-work-does-recovery-save)
saved 2.93 seconds compared with restarting that sample, with the same model.

## Books

One fictional reader grades a book on one visit. Three readers return.
Train on visits 01–12, validate on 13–15 and test on 16–18.

{{#include ../design/atlas-records.md:shelf}}

A perfect score here means ordering **three tiny test lists**. This
handmade dataset illustrates [the recommendation API](ranking.md#recommend-books);
it cannot establish performance on unfamiliar readers.

## Online Retail

One shopper, one product, one 61-day purchase window. For shoppers with
prior catalog history, rank **all 128 products**, including repeats.
Freeze the catalog and use only earlier purchases to build features at each
cutoff. Train on April–May and June–July 2011, validate on August–September
and test on October–November. A shopper can appear in multiple windows.
Only training drops constant labels: **1,884 of 4,502** lists remain.

{{#include ../design/atlas-records.md:retail}}

A stronger test reference orders products by the number of days the
shopper bought them before the cutoff: **0.4295**, versus **0.4558**
for the network. Neither score covers the **1,830** shoppers with no
recorded catalog purchase during test. [Change the cutoff](retail.md#move-the-cutoff) or
[measure discovery separately](repeats.md).

In a separate [2,877-product retrieval test](decay.md), 1,706 of
3,602 earlier shoppers bought something. Compare the two catalogs
separately: the products, local IDs and eligible buyers differ.

What if the model also knows which products similar shoppers bought?
In a [separate three-seed comparison](shoppers.md#test-on-later-purchases),
that input raised mean test NDCG@10 ↑ from **0.45724 to 0.46429**.
The [cost of finding neighbors](shoppers.md#same-votes-less-time) depends
on how we search. The faster version returned identical scores.

## Microsoft Web

One visitor–area pair. Hash development visitors into 60 reference,
25 training and 15 validation buckets. Only the **19,522 reference
visitors** supply co-visit counts. Of 5,000 original test visitors,
**3,453** visited at least two distinct areas, enough to hide one
and keep one visible. Each training list contains a hidden visit and 31 distinct
random alternatives. Evaluation ranks every area not already visible.

{{#include ../design/atlas-records.md:msweb}}

Every test list has exactly one hidden positive. The [shared peer vote
recipe](peer-votes.md) scored **0.57104** on test, versus **0.55750**
for the original inputs. These are unordered sets: [recovering a missing area](msweb.md)
is different from predicting a visitor’s next click.
