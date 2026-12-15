# Does distance help rank restaurants?

Distance let RankNet tell apart **all 69** validation pairs that looked
identical despite different ratings. Did it put the better venue first?
Change the training seed below and watch the answer flip.

<img class="tr-cover" src="assets/dining.webp" width="1200" height="400" alt="A neighborhood map with a short dotted path to a pizzeria and a longer path to a noodle shop.">

## Try a pair

**Pair 1.** Diner U1004 gave **135028** a 2 and **135060** a 1.
Choose **Original** to see the tie. Then choose **Distance** and
switch from seed **42** to **7**. Compare the two scores within
each fit. Higher means the model prefers that venue.

<div class="tr-response" data-dining hidden role="region" aria-label="Compare scores for two differently rated venues">
<template><!--
{{#include ../design/dining.json}}
--></template>
</div>

| Inputs · seed | 135028 · grade 2 | 135060 · grade 1 | Result |
| --- | ---: | ---: | --- |
| Original · 42 | 0.033489 | 0.033489 | Tied |
| Distance · 42 | 0.805062 | 0.806092 | Wrong |
| Distance · 7 | −0.817765 | −0.818339 | Right |
| Cuisine · 42 | −0.642317 | −0.644231 | Right |

The preferred venue is about **0.59 km closer**, and only it shares a
cuisine tag with this diner. Both distances exceed **410 km**. The
profiles tell us where two points are, not where the diner started
the trip. Treat long distances with care.

**Try pair 3.** Neither venue matches a stated cuisine. Switch to
**Cuisine**: a new input cannot break a tie if both rows get the same value.

## What counts as a tie?

Take two venues rated differently by the **same diner**. If every input
matches after training-set preprocessing, the model must give them the
same score. That is an **input tie**. Two different inputs can still
produce the same score. When scores tie, ranking keeps the CSV order.

The [first training pair](rank-pairs.md#follow-one-update) shows why
“nearer first” can fail. U1010 preferred venue 135047 at **4.47 km**
over 135064 at **4.03 km**. Both lack cuisine tags.

## The data

[UCI Restaurant & consumer data](https://doi.org/10.24432/C5DP41)
· [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ·
1,161 ratings, 138 diners, 130 venues. One row is one recorded rating
from 0 to 2. We only rank places the diner rated.

{{#include ../design/dining-splits.md}}

Split by diner before fitting. Remove ten training diners with constant
ratings. Venues may recur. Keep every validation row, including missing
venue tags and distances above 100 km. The last four columns count
rows or summarize row distances; median means the lower middle value.
The 251 test ratings stay outside this study.

## Add two clues

Start with three diner preferences and five venue attributes. The IDs
join the tables; the network never sees them. A food or service rating
would give away information collected **after** the visit.

1. **Distance.** Compute great-circle distance in km between the profile
   points using a spherical Earth of radius 6,371 km. Use `ln(1 + km)`
   to compress long distances. Fit the scaler on training rows only.
2. **Cuisine.** Set `match_tag` to 1 if the stated preferences and venue
   tags share an exact label after trimming. Otherwise use 0. This simple
   flag treats missing tags like a known mismatch. The viewer separates
   the two so you can spot the limitation.

**What did we lose by writing zero?** The cuisine flag leaves 53 of
69 validation pairs tied. In **21** of those, one venue has missing
tags while the other has a known mismatch. A separate “tags missing”
flag would leave **32** pairs indistinguishable. That is a count of
input patterns; we did not train a fifth model.

```yaml
# Replace the schema in the ranking recipe when using the augmented CSVs.
schema:
  task: ranking
  group: diner
  target: rating
  features: [log_km, match_tag]
  categorical: [budget, company, preferred_dress, price, ambience, dress_code, franchise, area]
```

## Compare the same diners

**NDCG@10 ↑** gives more credit for higher grades near the top.
**MRR@10 ↑** rewards the first positive rating. Higher is better for
both. Each of the **23** diners with a positive rating counts equally.
The remaining five have no positive item to rank first.

<div class="tr-figures">
<img src="assets/benchmark-dining-ties.svg" alt="Out of 1,261 training and 381 validation preferences, 369 and 69 had identical inputs. Cuisine reduced these to 277 and 53. Distance removed them all.">
<img src="assets/benchmark-dining-changes.svg" alt="Distance changed validation NDCG by +0.0361, −0.0071 and −0.0127 at seeds 42, 7 and 123. Both clues helped two seeds but lost more on the third.">
</div>

{{#include ../design/dining-scores.md}}

Distance had the highest average, but **only seed 42 improved**.
That fit got **41** of the 69 pairs right and **28** wrong. Seed
123 got **43** right yet lost ground on NDCG@10.
The two clues together removed the same ties and finished just below
the original average. Each refit can reorder the whole list, even
venues that were already distinguishable. Validation also chose when
to stop training. These few diners offer weak evidence for changing
the default recipe.

<details>
<summary>All 12 fits · scores, best epoch, runtime and peak RAM</summary>

“Right / tied / wrong” compares the two **scores** on the original
69 validation pairs. NDCG and MRR use **complete lists**, including
other pairs. “Best / ran” gives the selected epoch and the total epochs.

{{#include ../design/dining-seeds.md}}

</details>

## Reproduce it

```sh
cargo xtask dining --archive
cargo xtask dining
```

The first command checks the recorded results offline. The second
fetches the verified UCI ZIP, writes four training and validation
tables and fits the 12 models under `runs/dining.*/`. To use a local
ZIP, set `RESTAURANTS_ARCHIVE`. Each design has an editable `42.yaml`.

One 16-unit block, up to 25 epochs, patience 5, one CPU thread.
Time and peak RSS are means of three training processes, including
startup and model writes. They exclude preparation and later scoring.
Lower is better for both, but early stopping changes the number of
epochs. [Benchmark details and raw evidence](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#restaurant-features).
