# Which recent products can still reach the shortlist?

17 December 2026 (Sydney). Plan at `78f4eca`, before changing dense
cosine search. Suppose a shop wants to suggest products sold in the
last week that this shopper has never tried. How many later purchases
does it miss by filtering a global top 50? How much work does it save
by searching only eligible products?

## Freeze the inputs

Use D. Chen, [UCI Online Retail](https://doi.org/10.24432/C5BW33),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Run
`cargo xtask retail --all-items`. Verify the [full CSV digests](decay-protocol.md#data-and-clock)
in `data/shopping/retail-full`: 2,877 products and 302,614 distinct
shopper–item–day events. Keep the pre-April 2011 catalog, descriptions
and original row IDs. Day zero is 1 December 2010. Rehearse day 243
(August–September) before day 304 (October–November). Both windows
have appeared in earlier studies. No fitted model or tuning on outcomes.

At cutoff `c`, query **all** earlier shoppers in ascending ID order.
An active item sold to anyone on days `[c−7, c)`. Eligible IDs are
active items minus **all** items this shopper bought before `c`.
Activity is a proxy for a recent assortment, not a stock measurement.
Keep the active list and each shopper's history sorted and unique.

| Day | Queries | Active | Eligible pairs | Fewest per query | Buyers | Distinct future shopper–item pairs | Eligible pairs among these |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 243 | 3,138 | 1,363 | 4,169,644 | 627 | 1,290 | 33,459 | 15,140 |
| 304 | 3,602 | 1,551 | 5,447,715 | 636 | 1,706 | 47,453 | 25,731 |

Check eligibility before using outcomes. SHA-256 over each shopper
`u64`, then count `u32`, then ascending eligible IDs `u32`, all
little-endian, concatenated in query order:

* Day 243: `6678caa204a82c744c0f08062bd965f4525a48c7442e059d7e5a2071d0b235d7`
* Day 304: `7f4de67314a427fe12ca18d38a9a4416c99dd20c2407e880501a7b941d0ea37d`

Use the [candidate example](../examples/candidates.rs) representation.
Fit `Tfidf` to descriptions with a 16,384 term limit. `T` is the
normalized float32 catalog (1,808 columns). `H` counts earlier purchase
days per shopper and product. Compute `H.mul_sparse(T)` in ascending
item order, then `normalize_rows`. Keep all history, even for inactive
products. Densify both matrices, rejecting zero rows. Use a 64 MiB
logical budget per matrix. Do not shrink or renumber the index.

## Two searches per precision

1. **After:** use `CosineIndex::search` for the global top 50. Remove
   inactive or previously purchased products, close gaps and stop.
2. **Within:** use `search_within` to score the eligible IDs only,
   then keep the best 50. Borrow increasing `usize` catalog row IDs,
   matching dense results. Validate them at each call.

Use one full index per precision, Float32 then Int8. Rank by descending
cosine, then ascending original ID. Keep zero scores. Verify against an
untimed independent exhaustive sort of **all** products. For Float32
widen before multiplication and sum in column order in f64. For Int8
round `127 × x / max_abs` in f64 halfway away from zero for each item
and query separately. Use integer dots and norms of the rounded codes.
In both cases divide by the product of the two lengths and clamp to
`[−1, 1]`. Check IDs and f64 bits, including the global top 50 before
filtering. After must be a prefix of Within: extra matches come from
filling vacancies, not reranking. Save active IDs, shopper IDs, history
IDs, labels and both original top 50s with score bits for offline replay.
Check the full history and outcome fingerprints against the earlier
[requests](results/native-requests.json) and [age](results/native-hybrid-age.json) studies.

## Quality

Labels are distinct products bought in `[c, c+61)`. Count **every**
label, even repeats and inactive products, for recall and ideal DCG.
Average over all returning buyers with equal weight; empty results
score zero. Primary: **Within minus After mean recall@50 ↑ for
Float32 on day 304**. Also report NDCG@10 ↑ and the same two deltas
for Int8. Report buyer wins/ties/losses (absolute tolerance `1e-12`)
and paired percentile 95% intervals: 10,000 [shared SplitMix64 draws](../xtask/src/compare/resample.rs)
in ascending buyer order with seed 42 per window. Require a strictly
positive primary lower endpoint for a positive recall claim.

As checks, report recall@50 after dropping zero scores, and recall@50
on eligible labels alone for buyers with at least one (1,168 / 1,587).
Across **all** queries report zero scores, empty and short lists,
total results, distinct products and mean Float32/Int8 Within overlap
(intersection size divided by 50). Keep the two precision results
separate; there is no selection by test score.

## Time and memory

Time day 304 only, on a 64-bit Unix host. Use one locked release
`--no-default-features` worker and one CPU caller. For each precision
run throughput then latency in separate fresh processes. Exclude one
After/Within warm-up pair per clock, then measure six alternating
pairs, After first in round one. Follow the [build guard](story-filter-isolation.md);
retain the first clear pair in each slot and the first valid collection
(8 warm-up and 48 measured processes). Retain the attempt ledgers.
Fail on incorrect answers or changed inputs.

Prepare profiles, history, active IDs and index outside the warm clock.
No outcome scoring or oracle in timing workers. Record setup and first
call separately. Check the digest of a full pass outside the clock.
Then time **one pass** of 3,602 shoppers in order. Include query and
history access, quantization, ranking, consuming and dropping the
returned vector. After tests membership against sorted active IDs and
history. Within merges their difference into one reusable scratch list
and validates the slice. Do not precompute millions of eligible IDs.
This gives 10,362,954 versus 5,447,715 dot products per pass.

Report warm ns/shopper ↓, shoppers/s ↑, nearest-rank p50/p95/p99 ↓,
process wall time ↓ and peak RSS through exit ↓ in bytes and MiB.
Use the [paired clock summaries](../xtask/src/compare/calls.rs):
median differences within rounds, warm percent relative to the
After median. Flag warm time or p99 increases over 5% of the After
median, and paired peak increases over 1 MiB. Missing peaks and their
flags stay null. Separate logical index storage (20,829,480 / 5,224,632
bytes), caller ID buffers and process peaks. Compare costs for these
two policies; the answers differ, so this is not a fixed-quality speedup.
