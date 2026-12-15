# Should RankNet give the first ten positions more weight?

16 December 2026 (Sydney). Freeze the following comparison before adding
the training option. The goal is better ordering, **not** calibrated
probabilities. Uniform remains the default. The three UCI datasets
are bundled under CC BY 4.0; see [sources and transformations](../examples/README.md).
These are previously studied test sets. Treat this as a paired historical
comparison, not an untouched holdout or evidence of causation.

## Change one training setting

RankNet compares a higher grade `h` with a lower grade `l` in the same
query. Keep training-only preprocessing, the original input order within
each query, initialization, shuffling, and the existing uniform draw of
up to 4,096 distinct unequal-grade pairs per update. Compare two ways to
weight that **same** selection:

* **Uniform**: each selected pair has weight one.
* **Swap** (`training.rank_weighting: ndcg_at_10`): rank **all** the
  pre-update scores descending, keeping earlier rows first on ties.
  Use `G(y) = 2^y − 1`, for integer grades 0–31, and `D(r) = 1/log2(r+1)`
  at one-based ranks 1–10, zero beyond ten. The pair weight is
  `(G(h) − G(l)) × abs(D(rank_h) − D(rank_l))`. This is the absolute
  change in DCG@10 from swapping the two positions. Ideal DCG is positive
  and cancels when normalizing within each training query.

Freeze these weights during differentiation. Minimize the weighted mean
of `softplus(score_l − score_h)`, dividing once by the sum of the selected
weights, even on parallel queries. If the entire sample has zero weight,
use uniform weights on **that sample**. No retries or skipped updates.
This is a normalized sampled surrogate; there is no unbiasedness claim.
Do not add row weights, class weights or an inference setting.

Check against literal exchanges and finite differences with weights held
fixed. Include a tie across 10/11, two tail rows, grade 31, extreme finite
scores, a sample missing the top ten and a query spanning worker shards.
Exercise both trainers and an inference-only reader. Check exact native
pause/resume for Swap and compatibility for Uniform against the release
CLI at `801793f` (local SHA-256
`28e4c13167c3fdec39a36a717d20f6714013de41f8bcb659e617fb01f2339dab`).
The existing `rank-pairs` synthetic 65,536-row lists stress sampling and
recovery only; their features encode the label.

## Same queries, three different questions

Use the base `ranking.yaml` from each directory at `801793f`, changing
only paths, seed and pair weighting. Prepare Retail and Web through the
Rust playbook, without peer votes. Keep every evaluation candidate.

| Dataset | Training | Validation | Test |
| --- | --- | --- | --- |
| [Online Retail](../docs/retail.md) · primary | 1,884 nonconstant shopper windows, 128 products each | 1,161 of 2,920 shoppers contribute | 1,521 of 3,351 |
| [Microsoft Web](../docs/msweb.md) · replication | 5,779 visitors × (one hidden area + 31 fixed alternatives) | 3,398 visitors, 989,271 candidates | 3,453 visitors, 1,004,991 candidates |
| [Restaurants](../docs/ranking.md) · graded check | 610 ratings, 72 diners, grades 0–2 | 238 ratings, 23 of 28 diners contribute | 251 ratings, 26 of 28 |

* Retail: catalog frozen before day 121. Derive popularity, purchase
  history, text similarity and co-purchase inputs strictly before each
  cutoff. Label the following 61 days. Train at days 121 and 182, validate
  at 243, test at 304. A shopper can return. Product order follows the
  catalog. The target is ranking among buyers, not whether they return.
* Web: use 19,522 separate reference visitors for co-visit features.
  Use all eight numeric columns of the base recipe. Hide one visit and
  rank every unseen area at evaluation, ordered by area ID before scoring.
  This is set recovery. The first ten positions of a sampled training
  query may mean something different in the full candidate set.
* Restaurants: eight categorical preferences and venue attributes.
  Split complete diners, keep venue-ID order and rate only visited
  venues. Exclude IDs and post-visit attributes. Identical inputs with
  different grades and few diners make this a diagnostic.

## Fit and select

Pair **42, 7, 123**, one CPU thread per fresh release process. Run Uniform
then Swap at 42 and 123, reverse at 7. Keep native width 16, one residual
block, AdamW, decay 0.01, no dropout. Respect each recipe's batch, shuffle,
rate, epoch cap and patience: Retail 128/64/0.001/10/3, Web
32/64/0.001/6/2, Restaurants 64/16/0.003/25/5. No time-based stopping.

For context, run official **XGBoost 3.4.1** via Rust, `gbtree`,
`rank:ndcg`, CPU histogram, one thread, `eta=0.05`, exponential gain,
otherwise tree defaults, same three seeds. Supply the same training-fitted
float32 matrices, labels and whole query sizes. This is a separate
ranking method with its own pair construction, not an implementation
of either network. Use at most 500 rounds and patience 25.

For every fit retain the earliest minimum of `1 − validation NDCG@10`.
Score tree predictions after each round with the same stable order and
zero-gain rule as the network. Choose the native mode per dataset by
mean validation NDCG@10 across seeds; ties prefer Uniform. Freeze the
choices and all checkpoints before scoring test. Report both modes and
the reference, regardless of selection. No refit, seed shopping, tuning
or averaging predictions. Use seed 42 for request measurements.

## Report the tradeoffs

1. **NDCG@10 ↑** is primary. Also give MRR@10 ↑ and hit rate@10 ↑.
   Average equally over complete queries with positive gain, including
   constant positives, then over seeds. Count zero-gain exclusions.
   Preserve input, model and prediction digests, validation histories,
   and enough ordered positions to recompute the metrics offline.
   As a sensitivity check reverse input priority **only inside exact
   score ties**, without retraining or changing the selection.
2. Give paired native test NDCG changes for every seed, and counts of
   improved, tied and worse queries. For a descriptive 95% percentile
   interval average the paired changes per eligible query across the
   three fixed seeds, then resample queries with replacement 10,000 times
   using `compare::resample::paired`, seed 42 reset per dataset.
   This conditions on fitted models, splits and window. It cannot measure
   uncertainty about new seeds, time periods or reference populations.
3. Recommend trying Swap for a dataset only if validation selected it,
   **all three** test deltas are positive, the mean gain is at least
   **0.005** absolute, the lower interval endpoint is positive, mean
   test MRR does not fall and the mean NDCG gain survives reversed ties.
   Do not pool tasks or promote a graded diagnostic to general evidence.
4. Report median fit and score-export wall times ↓ and process peak RSS ↓
   through exit. Preserve bytes and show MiB, with missing counters absent.
   Native workers read CSV and fit or apply transforms. The tree workers
   start with encoded inputs and construct matrices. Separate preparation,
   compilation and checks from fit measurements. These boundaries differ.
5. Measure the first 128 complete validation queries (all 28 diners) in
   order, including zero-gain cases. Preload identical transformed inputs.
   Time scoring and stable top-ten selection for **one query per call**,
   including result allocation and a fresh tree `DMatrix`. Exclude load,
   first call, 256 warm-ups and verification. Cycle through the queries
   for 4,096 calls in each of three fresh processes per method, rotating
   which method goes first. Report median process p50, p95, p99 ↓,
   requests/s ↑ and peak RSS ↓. Keep raw timings and verify each prefix
   against the selected model's validation export.
