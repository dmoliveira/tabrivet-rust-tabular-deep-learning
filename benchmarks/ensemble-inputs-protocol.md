# Can three networks share one input conversion?

16 December 2026 (Sydney), before changing the SDK at `ca907a0`.
`Ensemble::predict_batch` and `predict_mixed_batch` validate and encode
raw rows separately for every member. Their fitted profiles must agree.
Encode once per call and preserve each member's usual scoring path.
Primary: **warm nanoseconds per raw Bank Ramp 9 request of up to 64
rows ↓** using all three resident models. This recipe combines eight
categorical lookups with a piecewise input.

## Matched inputs

Reuse the [numeric study](results/native-piecewise.json) validation
files and all three selected TabRivet checkpoints, in order **42, 7,
123**. Use Scalar then Ramp 9 for each dataset. No training or test
rows in the measurement. Compare identical calls across two builds.

| Order | Rows | Numeric + categorical | Fitted width: Scalar / Ramp 9 | Passes per process |
| --- | ---: | ---: | ---: | ---: |
| Airfoil | 307 | 5 + 0 | 10 / 18 | 256 |
| Abalone | 453 | 7 + 1 | 19 / 27 | 192 |
| Bank Marketing | 8,238 | 3 + 8 | 60 / 68 | 10 |

First one row at a time, then batches of up to 64. Include the short
last batch in every pass. For each size measure, in order:

1. **Raw** · three resident fits on numeric slices (`predict_batch`
   for Airfoil) or borrowed `Row` slices (`predict_mixed_batch` for
   Abalone and Bank). Include validation, encoding and scoring.
2. **Dense** · three resident fits on the same precomputed float32
   matrix (`predict_transformed`). This control already skips encoding.
3. **Solo** · the same raw API as 1 using `Ensemble::load` with only
   seed 42. This control has no repeated encoding to remove.

Prepare all request slices outside the scoring clock. Include returning,
consuming and dropping every prediction. Keep CSV parsing, model load,
the first request and one full verification pass outside the warm clock.
Check the original CSV, fitted matrix, three model content IDs and
validation exports against the pinned study. Verify every worker's
predictions by SHA-256 of a complete CSV in input order. Independently
reconstruct the mean from the three archived predictions in `f64`,
including both probabilities and the lowest-ID tie rule.

## Resources and adoption

Use the [two-clock schedule](row-projection-protocol.md#candidate-and-comparison)
and its signed integer middle sums. Identical Rust worker sources,
`--release --no-default-features`, one CPU caller, no concurrent build
or benchmark. Keep the binary fingerprints. Per clock, use an excluded
warm-up per build then six pairs of fresh processes, alternating the
first build, previous first in round one. Record **1,008** timing
processes. Report the first complete valid run. Document invalid runs
before replacing them.

Use separate allocation workers (**72** probes) with quiet and allocating
controls. Measure one warmed pass including drop. Require balanced heap
events, no extra allocations, reallocations or bytes in any workload,
and at least two fewer allocations per multi-row raw request. Keep the
compact single-row path and batch-size checks. Check the streamed API
for file changes, failed requests and agreement on mixed, missing and
hashed inputs. Also check CPU LibTorch. Do not time file reloads here.

Report median warm ns/request ↓, requests/s and rows/s ↑, whole-process
wall time ↓, exit peak RSS in bytes and MiB ↓ (missing stays null), and
nearest-rank p50, p95 and p99 ↓ from the separate latency processes.
Compute changes within pairs before the median; divide by the previous
median for percentages. Flag paired p99 increases over 5% and show all
controls. Use the 12 Raw workloads for the speed decision, not controls.

Adopt only if correctness and heap checks pass and:

- Primary warm time drops at least 5% with at least five faster pairs
  and its paired p99 rises at most 5%.
- At least **six of twelve** Raw workloads drop at least 5% with at least
  five faster pairs. No Raw workload has a paired warm increase above 2%.
- Each Raw workload has a measured paired peak increase of at most 1 MiB.

If the rule misses, keep the original scoring path and record the result.
