# Can three rankers share one query workspace?

16 December 2026 (Sydney). Freeze before changing the SDK. The
[ranking ensemble study](rank-ensemble-protocol.md) measured whole CSV
scans. Here the caller already has one query in memory and needs only
its first ten items. Compare two ways to serve **the same three resident
models**. This is a performance comparison, not a new quality claim.

## Inputs and answers

Reuse the exact validation prefixes from the [single-model session
study](rank-session-protocol.md) and the selected weights from the
[ranking manifest](results/native-rank-weighting.json) (SHA-256
`2e0f48ca0ace0f144a85b728c467a6309437fce4fb66d94b79b58874b38d6d66`).
Use the first 128 complete queries, all 28 on Restaurants. Include every
candidate and queries with no positive grade. No retraining or selection.

| Dataset · rule | Queries | Candidates | Fitted width | Passes | Calls per process |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retail · Swap | 128 | 16,384 | 12 | 32 | 4,096 |
| Microsoft Web · Uniform | 128 | 37,259 | 16 | 32 | 4,096 |
| Restaurants · Uniform | 28 | 238 | 38 | 512 | 14,336 |

For each dataset, in table order, compare **Rows** (borrowed parsed
features, including encoding), **Dense** (training-fitted `f32` inputs)
and **CSR** (the same inputs with zeros omitted), in that order.
Primary: warm time per Retail query with Rows ↓. For each format:

* **Batch:** `Ensemble::predict_mixed_batch`, `predict_transformed` or
  `predict_sparse`, collect the ranking scores and call `ranking::top_k`.
* **Session:** one reusable CPU workspace per caller with a borrowed
  best-first result. Score each candidate with all members before
  selection. No query-sized vector of scores.

Add raw scores in order **42, 7, 123** and divide by three in `f64`.
Rank descending, input order on exact ties. Keep short queries whole.
Independently compute the expected means from the original checked
score columns. Verify both APIs against a stable full sort for `k=10`
and for all candidates. Hash each returned length as `u32`, then each
zero-based index as `u32` and each **unrounded f64** score, all little
endian, in rank order using SHA-256. Bind requests to model content
digests in order, prefix, input format, worker binaries and answers.

## Timing and decision

Use the [same clocks and speed criteria](rank-session-protocol.md#measurements)
for each format. One native release `--no-default-features` worker for
both APIs, one CPU caller, fresh processes, serial execution without
concurrent builds or other benchmarks. Use the first valid run.
Keep input preparation, model load, session creation, first query,
warm-up and hashing outside the warm timer. Consume every selected
index and score through `black_box` on both paths. Include dropping
owned outputs. For each format run:

1. A separate allocator probe with quiet and positive controls. After a
   warm pass require identical results, fixed session capacity and zero
   allocations, resizes and frees for a complete session pass.
2. Outer-clock workers measuring all consecutive passes. Record warm
   ns/query ↓, queries/s ↑, whole-process wall ms ↓, peak RSS through
   exit in bytes and MiB ↓, and retained buffer bytes separately.
3. Separate latency workers. Keep every call in integer-ns frequency
   bins. Use nearest-rank p50, p95 and p99 ↓ per process.

For each clock exclude one warm-up process per API. Then run six pairs,
alternating batch/session order with batch first in round one. Publish
all nine workloads, medians and median within-pair changes (session
minus batch). Recommend the session for speed only with at least five
strict warm wins, paired time reduction at least 2% of the batch median,
paired p99 increase at most 5% of the batch median, and paired RSS
increase at most 1 MiB. Missing peaks stay unavailable and preclude
the speed recommendation.
