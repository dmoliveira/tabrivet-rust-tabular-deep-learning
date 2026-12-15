# Do recent purchases deserve a larger bonus?

16 December 2026 (Sydney). Plan at `fc39fe2`, before implementation.
The [earlier study](../design/repeat-scores.md) found that bonuses for
repeat purchases improved retrieval but displaced many first-time hits.
Can the dates of individual purchases improve that trade-off?

## Data and clock

Use [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)
(CC BY 4.0) with the [existing extraction](../examples/README.md#retrieve-candidates-from-a-larger-catalog).
Day 0 is 1 December 2010. Catalogs and descriptions are fixed before
1 April 2011. Use the full catalog for selection and the primary comparison.
Replay the same choices on the overlapping 128 products as a sensitivity
check. IDs are local; never join the extracts.

| Products | Distinct purchase days × shopper × item | CSV | SHA-256 |
| ---: | ---: | --- | --- |
| 2,877 | 302,614 | catalog | `3812cab97d025bea1dbd771266adb215d69fde731142128fbd909a821bbee7c8` |
| 2,877 | 302,614 | events | `3dfbd477f43d5efba1730a7d7919666ee1da7ac261553dc34214c3b054d3649a` |
| 128 | 79,150 | catalog | `e7930b667a46c1edcc6b210a4565f79f9657bd9c1d76c4b6999a9f8f83fe6b40` |
| 128 | 79,150 | events | `7e90e2226f7b5b04cc965e274f1192e047c581d4158f2deedced6542d9655703` |

For each cutoff `c`, include **every** shopper with a purchase on a day
`d < c`. Build all features, memberships and graph links on that prefix.
Labels are distinct products bought in `[c, c + 61)`. No sampling. Earlier
labels become history only once observed. Never filter by future activity.

## Three rules, same search

`H` counts distinct earlier purchase days per shopper and item. Keep it
for the seen mask and all discovery counts. `G` is `H.peer_votes` with
20 links. Use the same graph product `H G` for every rule. Add `w B`
**before** choosing up to 50 positive scores, smaller item IDs first on
ties. Use fused sparse retrieval with a 64 MiB logical budget per output.

| Rule | Bonus matrix B |
| --- | --- |
| Count | `H` |
| Decay | `A`: sum `2^(-(c-d)/60)` over the individual days of this pair |
| Scale | Multiply each count by `sum(A row) / sum(H row)` for this shopper |

Fix the half-life at 60 days, roughly one forecast period. Sum in ascending
day order in `f64`, convert once per pair to `f32`, omit rounded zeros.
Compute the scale control using stored values and `f64` row sums in item
order, rounding each scaled cell to `f32`. This weakens the bonus per
shopper without changing which of their products have larger counts.
Graph products and additions use the existing `f32` order.

1. **Select:** separately for each rule, maximize mean buyer NDCG@10 ↑
   over April–May (`c=121`) and June–July (`182`), giving the two means
   equal weight. Search `w ∈ {0, 0.1, 0.25, 0.5, 1}`. Ties prefer smaller
   weights. No tuning on the smaller catalog.
2. **Rehearse:** in August–September (`243`), check the existing
   [repeat study](results/native-repeats.json) hashes, including history,
   labels, graph and baseline rankings. Include plain votes, count +1,
   history alone and count +1 with every third slot reserved for unseen
   graph results as descriptive references.
3. **Lock:** save the input and plan hashes, settings, selection scores
   and chosen weights before scoring October–November (`304`). Use
   those rules and references once for this contrast. This is a temporal
   holdout for this experiment; earlier work has used the period. Save
   ordered IDs, local shopper keys, per-query scores and digests. Reruns
   for verification must match, without retuning.

## Decision and trade-offs

The **primary contrast** is decay minus tuned count on full-catalog
October–November mean buyer NDCG@10. Recall@50 ↑ and NDCG use all labels
even for missing candidates. Empty lists score zero. Report zero-positive
queries separately and include them in fill and distinct items shown.
Repeat the comparison at the shorter list length for each shopper, keeping
the same label denominators.

For NDCG@10 and recall@50 give wins/ties/losses (ties within `1e-12`),
mean paired differences and 95% paired buyer bootstrap intervals. Draw
10,000 samples of the same size with replacement in ascending buyer order,
using the [shopper study's SplitMix64 and percentile interpolation](../xtask/src/compare/shoppers/stats.rs)
with initial state 42. Both metrics use the same draws. These intervals
condition on the graph and period. Report repeat and new hits, buyers
gaining or losing their last new hit at 10 and 50, and descriptive slices
by days since last purchase (≤30 and >30).

Recommend switching from counts only if all hold on the primary input:
NDCG gain ≥0.003 with lower bound >0; recall lower bound ≥−0.005;
no decrease in buyers with a new hit@10; and positive NDCG difference
against tuned scale. Show discovery losses versus plain votes regardless.
Purchase logs alone cannot establish business impact.

## Cost

Measure tuned count and decay separately on each October prefix. Same
release executable, native CPU, one caller, identical shopper order.
Use one excluded warm-up pair then 12 fresh-process pairs alternating
which method runs first. Measure prefix construction (including affinity
when used), graph construction, batched top-50 retrieval, process wall
time through exit and peak resident bytes at exit. Include input parsing,
frozen text preparation and output checksums in wall time. Exclude label
evaluation. Report logical extra sparse bytes separately.

Use separate processes on the same schedule for warm single-shopper
p50/p95/p99 ↓. Prebuild one-row inputs, warm one full pass, time ten
passes including top-50 output, check results outside the timed calls.
Use nearest ranks per process. Report medians and ranges across pairs.
Compare within a catalog only. Flag a median paired increase over 10%
in total wall or warm p95, or over 3 MiB in peak RAM, as a reason to
keep decay opt-in even if quality passes. Leave missing counters null.
