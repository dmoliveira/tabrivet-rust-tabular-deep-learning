# How early did all the matches appear?

16 December 2026 (Sydney), before adding MAP to the SDK at `759cd78`.
Replay existing predictions to compare recommendation metrics, **not**
to pick new hyperparameters or claim a new holdout. Report the original
NDCG selection alongside the new diagnostic. No training or model changes.

## Score definition

Use `k = 1, 3, 5, 10`. A match is any grade above zero. For each
eligible query let `P` be the total number of matches in the ground
truth. In the first `k` positions, add `hits_so_far / position` at
each match (positions start at 1). Divide by **min(k, P)**, even when
fewer than `k` candidates were retrieved. An empty list for a query
with positives gets zero. Skip queries with no positives and report
their count. Average AP equally over eligible queries to obtain MAP@k ↑.
Keep the earlier input first on exact score ties, including signed zeros.
Check a second ordering reversing only ties, including the entire block
across the cutoff.

The denominator follows [Recommenders `map_at_k`](https://github.com/recommenders-team/recommenders/blob/cc47866b0599721f8544d1cc850a5a1db091acb3/recommenders/evaluation/python_evaluation.py#L815-L870)
on complete aligned lists. Compare [CatBoost's AP calculation](https://github.com/catboost/catboost/blob/2bb70a7114cf30908cb3fbb1772ef4bcff73bd27/catboost/libs/metrics/precision_recall_at_k.cpp#L62-L83)
on complete lists with distinct scores and the same relevance boundary.
Tie, empty-list, query inclusion and filtering policies can differ across
libraries. Binary classifier AP (one score per row, ties grouped) is a
separate metric.

## Historical comparison

Freeze the [ranking study](rank-weighting-protocol.md) with these digests:

* `native-rank-weighting.json`: `2e0f48ca0ace0f144a85b728c467a6309437fce4fb66d94b79b58874b38d6d66`
* `rank-weighting.jsonl.gz`: `c68ff03ea97067edaaa30972d40d60302d14e2183732382c6fad2c1765e4c49e`

Use all three UCI datasets, splits, query boundaries, training-only
transformations and seeds (42, 7, 123) unchanged. Compare Uniform RankNet,
NDCG-weighted RankNet (Swap) and XGBoost 3.4.1 `gbtree`. Read validation
then test, in the dataset and fit order recorded in the manifest.

| Dataset | Validation eligible / all | Test eligible / all | Validation / test candidates per fit |
| --- | ---: | ---: | ---: |
| Online Retail | 1,161 / 2,920 | 1,521 / 3,351 | 373,760 / 428,928 |
| Microsoft Web | 3,398 / 3,398 | 3,453 / 3,453 | 989,271 / 1,004,991 |
| Restaurants | 23 / 28 | 26 / 28 | 238 / 251 |

Reconstruct AP from the complete archived grades and the top-ten
tie blocks for both orders. Independently check against a stable full
sort of the original score CSVs. Require identical counts and absolute
error at most `1e-12` on macro metrics. On Web every query has one match,
so MAP must equal MRR at every cutoff. At one, MAP equals hit rate.
Report validation and test means over seeds and the sensitivity to ties.
Show where MRR, graded NDCG and MAP answer different questions.

## Native streaming check

Run `tabrivet score-ranking` from one release `--no-default-features`
binary per study. Use **54 fresh processes** (one per exported file),
25,176,951 candidate rows, 118,602 whole lists, 86,238 eligible. Run
serially without concurrent builds or benchmarks; use the first complete
valid run. Verify the executable, label CSV and score CSV hashes, including
score row alignment with the saved order. Keep the CLI report, operation
time ↓, whole-process wall time ↓ and peak RSS through exit ↓ in bytes
and MiB. Preserve missing readings as null. Summarize the three processes
per method, dataset and split with medians. These clocks cover scoring
**already exported** predictions, not fitting or inference; report the
original serving costs separately. No speed adoption or model selection
based on this diagnostic.

Test raw score precision, stable cutoff ties, a late second match, grades
through 31, empty, short and incomplete lists, missing positives, sorted
IDs, recovery after invalid rows, strict CSV errors and mismatched files.
Verify equivalence of the streaming SDK, combined CSV, separate CSV,
direct model reporting and sparse shortlist metrics where applicable.
Check the existing summary and checkpoint selection remain compatible.
