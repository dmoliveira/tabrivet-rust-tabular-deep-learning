# Can we evaluate a sparse score matrix without allocating each list?

17 December 2026. Plan before implementation, using the ranking and
matrix code at `096a664`. [Snap](../notebooks/snap.ipynb) evaluates
two product graphs at 50 display lengths. Today
[`ranked_columns()`](../src/matrix/sparse_product.rs) sorts every stored
row and returns a new vector of IDs per query. Compare that streaming
baseline with reading the **same CSR scores** directly, reusing bounded
scratch for the required prefix. Measure only evaluation.

## Freeze the comparisons

Use D. Chen’s [UCI Online Retail](https://doi.org/10.24432/C5BW33),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Check both
catalog and event hashes in the [anchors](selected-history-anchors.json).
Use the **All** cohorts from [the buyer study](buyer-bm25-protocol.md),
including every query without a later purchase. Prepare the same
[event-only windows](purchase-window-protocol.md) from 79,150 or
302,614 CSV records, with a 64 MiB budget for IDs, counts and labels.
Day zero is 1 December 2010. Count distinct purchase days strictly before
the first label day. Each distinct purchase in the interval counts once.

| Products | Label days | Queries | With labels | Labels | Cosine scores | BM25 scores |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 243..304 | 2,920 | 1,161 | 9,215 | 103,015 | 101,617 |
| 128 | 304..365 | 3,351 | 1,521 | 11,327 | 118,626 | 116,960 |
| 2,877 | 243..304 | 3,138 | 1,290 | 33,459 | 147,435 | 147,257 |
| 2,877 | 304..365 | 3,602 | 1,706 | 47,453 | 169,696 | 169,449 |

For each window build **Cosine** (binary presence, minimum one shared
buyer), then **BM25** (`k1 = 1.2`, `b = 0.75`, original counts). Keep
ten positive links per product, excluding self-links. Multiply the
earlier counts by the graph, keep up to 50 positive scores per shopper
and allow repeats. Use separate 64 MiB graph and pool limits. Require
the window, graph and candidate hashes to match the August rehearsal or
October archive. Do not repeat their data collection.

```text
e175ab4dea7309ce15d847271b3686a6c2f5ab268b950d240864409002102fca  selected-history-anchors.json
62ebdb175cd7ef4b82192ef357c4af702ff16c6936c68154999a1627ddf572af  results/native-buyer-bm25-lock.json
0dd8322d047e3276bd7c3234ffe69ba73ba4368ee52c88c0793413e8ea7e1ef9  results/native-buyer-bm25.json
```

## Check answers

For each score matrix run two comparisons in this order: **Study**
with cutoffs `[10, 50]`, then **Sweep** with every integer `1..=50`.
For each, compare the complete discovery report: ranking, exposure
and the split of hits into repeat and first-time purchases. Check
the row, cutoff and all four discovery counts from every per-query
visit as well. Require exact equality. Compare Study with the archived
report (allow `1e-12` absolute error for JSON scores). Require Sweep’s
two matching cutoffs to agree with Study. Check the October counts at
all 50 depths against the [independent explorer](../design/buyer-bm25.json).

Outside the probe, compare direct ranking and recommendation reports
and the ranking visitor’s per-query results with the list APIs. Include graded relevance,
empty and short rows, rows longer than every requested cutoff, missing
relevant items, negative scores, ties, extremely wide sparse catalogs,
unsorted cutoffs, invalid labels and shape mismatches. Stored negatives
participate. Missing cells never do. Prefer smaller IDs for equal
scores. Count all supplied scores, all later purchases and exposure on
unlabeled queries, even when only a short prefix is needed. Keep the
standard NDCG and MRR at ten when ten was not requested.

## Measure heap requests and bytes

Use one locked release inference binary, `stats_alloc` 0.1.10, a 64-bit
host and `RAYON_NUM_THREADS=1`. Run 128 then 2,877 products in separate
processes. Run the [quiet and allocating controls](native/allocations.rs)
first. For each of the 16 comparisons in the order above:

1. **Lists**: create `scores.ranked_columns()` inside the allocation
   counter. Feed it to `report_discovery_by_query` without collecting
   the lists in advance.
2. **CSR**: borrow the same score matrix. Include all scratch setup
   and selection in the counter. Do not retain buffers between calls.

For both paths write the same per-query fields to a preallocated
buffer. Exclude input preparation, cutoffs, this output buffer,
verification and serialization. Stop the construction counter with
only the report newly live; measure its drop separately. Check balance
in allocations and frees and in allocated and released bytes. Keep
the first valid collection and report failures.

Primary: **cumulative allocated bytes ↓ for BM25, Sweep, 2,877 products,
day 304**. Recommend direct evaluation for CSR inputs if all answers
agree, primary bytes fall by at least **50%**, primary heap requests
(allocations plus reallocations) fall by at least **95%**, and no
comparison increases allocated bytes, heap requests or retained bytes.
Allocated bytes include positive growth; retained bytes include
spare capacity. These counters measure neither latency nor peak RSS.
