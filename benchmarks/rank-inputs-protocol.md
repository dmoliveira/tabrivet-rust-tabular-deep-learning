# Can a ranker skip inactive categories?

16 December 2026 (Sydney), SDK at `9233c06`. A `RankSession` currently
clears a full fitted row, sets at most one flag in each categorical block
and scans the entire row for nonzeros. Keep only the numeric prefix in
scratch. Project it first, then add the weight column of each active
category in schema order, before SiLU. Compare **the same session call
and fitted model** across builds. Primary: **warm ns/query ↓ for Microsoft
Web with area ID, parsed rows**. It has the widest categorical block.

## Freeze six models before changing scoring

Use the [Uniform seed-42 study](rank-weighting-protocol.md) training
and validation CSVs, unchanged candidate order and archived **Base**
checkpoints. For **Key** append just the candidate ID as an exact
categorical column, with the same settings, seed, training-only fitting
and earliest best validation NDCG@10. Never use the query ID as a feature.
The point of these three extra fits is to exercise wider real inputs.
Do not select between Base and Key or infer predictive lift from this
timing experiment. No test data.

| Order | Key | Training levels | Width Base → Key | Queries | Candidates | Passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Online Retail | `item` | 128 | 12 → 142 | 128 | 16,384 | 32 |
| Microsoft Web | `area` | 294 | 16 → 312 | 128 | 37,259 | 32 |
| Restaurants | `venue` | 129 | 38 → 169 | 28 | 238 | 512 |

Use the first complete validation queries, including zero-gain cases.
Freeze hashes of the CSVs, group lengths and fitted f32 prefixes, model
content, top ten and complete responses. Reconstruct the order from the
validation scores, descending with earlier input winning exact ties.
Use the [same list digest](rank-session-protocol.md#fixed-inputs). Check
every score bit and index against the batch API in both builds and an
independent calculation outside the clocks.

## Measurement

Within each dataset take Base then Key. In each, time **Rows** first
(`rank` on borrowed parsed `Row`s, including preprocessing), then **CSR**
(`rank_sparse` on the same precomputed inputs). The four Rows workloads
with categories exercise the change. The two numeric-only Rows workloads
and all six CSR workloads are speed controls. All sessions, including CSR,
reserve the same workspace for a given build and model.

Use identical Rust `rank_calls` and `rank_alloc` sources, release,
`--no-default-features`, one CPU caller, no concurrent build or benchmark.
Use the [two clocks and schedule](rank-projection-protocol.md#fresh-paired-experiment)
with session only, `k = 10`, consuming all returned indices and scores.
Keep all **336** fresh timing processes, including one excluded warm-up
per build and clock per workload, then six alternating pairs per clock,
previous first in round one. Bind the observations to worker, model and
response identities. Report medians and median paired differences;
percentages divide by the previous median. Report warm time ↓, queries/s ↑,
nearest-rank p50/p95/p99 ↓, process wall ↓ and exit peak RSS ↓ in bytes
and MiB (unavailable stays null). Keep integer nanosecond bins and use
signed integer middle sums for inclusive thresholds.

Run **24** separate allocator probes with quiet and allocating controls.
Require zero warmed session allocations, resizes and frees, unchanged
batch heap counts and bytes, and exactly four fewer session buffer bytes
per fitted categorical channel (including reserved slots). Do not equate
retained capacity with process RAM. Test recovery after invalid rows,
missing, rare, unseen, hashed and mixed categories, ramps, overflow,
signed zeros, ties and size limits, including CPU LibTorch.

## Adoption

Require correctness and heap checks, a primary paired warm reduction
of at least 5% with at least five faster pairs and at most a 5% paired
p99 increase. At least **three of four** affected workloads must pass
both warm criteria. None may increase paired warm time by more than 2%
or lack a measured paired peak increase of at most 1 MiB. Report all
controls and p99 increases over 5%. Use the first complete valid run;
explain invalid runs before replacement. Keep the old path if this misses.
