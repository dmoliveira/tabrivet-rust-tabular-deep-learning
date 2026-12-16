# Does averaging ranking scores help?

16 December 2026 (Sydney). Freeze before adding rankers to `Ensemble`.
The [search extension](README.md#search-extension) picked a better mean
validation NDCG@10 but a weaker seed-42 model. This study compares
serving the first seed with serving the arithmetic mean of candidate
scores. The metric of the combined list need not equal the mean metric.

## Fixed inputs and decision rule

Reuse the [paired ranking study](rank-weighting-protocol.md) and its
[archived manifest](results/native-rank-weighting.json), SHA-256
`2e0f48ca0ace0f144a85b728c467a6309437fce4fb66d94b79b58874b38d6d66`.
Use the native recipe previously chosen on validation, without changing
its inputs, query order, stopping rule, models or seed order. Include
official XGBoost 3.4.1 `gbtree` `rank:ndcg` on the same encoded features,
using its frozen single-seed score exports. No cross-method mixing.

| Dataset | Native rule | Validation rows / eligible queries | Test rows / eligible queries |
| --- | --- | ---: | ---: |
| UCI Online Retail · primary | Swap | 373,760 / 1,161 | 428,928 / 1,521 |
| UCI Microsoft Web · replication | Uniform | 989,271 / 3,398 | 1,004,991 / 3,453 |
| UCI Restaurants · graded check | Uniform | 238 / 23 | 251 / 26 |

Compare seed 42 with the equal mean of raw scores in order 42, 7, 123.
Sum and divide in `f64` before ranking. Higher scores first; input order
breaks ties. No rank normalization, seed selection, refit, calibration or
tuning. These are **previously reported** test splits. Report both choices
on both splits even if the mean loses. Use test NDCG@10 ↑ as the primary
comparison. Show MAP@10 ↑ and hit rate@1 ↑ too. Use complete queries and
the [same cutoff rules](rank-map-protocol.md) at 1, 3, 5, 10. Skip only
zero-gain queries. Separately reverse exact ties to show sensitivity.

## Correctness and timing

Check every source CSV hash, native model content digest and original
score export against the pinned study. Independently average each triple
and stable-sort whole queries, retaining all tie blocks through rank 10.
Verify the native CLI's exported means row by row for both resident and
streamed models. Check shortlist exports at 3 against the same orders
including zero-gain queries. Check counts exactly, metrics within `1e-12`.
Archive enough to replay all quality summaries without model files.

Time **validation** only. Run one native Rust release CLI on CPU, one
thread, batch size 512, fresh processes. Evaluate all four cutoffs in
one pass. A: one resident model, seed 42. B: three resident models.
C: three streamed models, reopened and checked per batch. Use `ensemble`
for all three. The XGBoost scores are a quality reference only.
For each dataset in table order, exclude one ABC warm-up then run
ABC, BAC, CAB, ACB, BCA, CBA, serially without competing builds or
benchmarks. Keep the first valid 63 commands. Perform file comparisons
and audits outside the timers.

Record model load, evaluation and whole-process wall time through exit
in ms ↓, and exit peak RSS in bytes and MiB ↓. Evaluation includes CSV
handling, scoring, ranking and any per-batch reloads. Report medians,
median within-round B − A and C − B, and strict wins. Omit a paired
peak comparison if a required measured exit counter is missing. Bind
timings to CLI, input, protocol, methods, model identities and results.
