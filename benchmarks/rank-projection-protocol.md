# Can the CPU keep sixteen output sums together?

16 December 2026 (Sydney), before changing `src/model/row.rs` at
`f08563d`. The [ranking session study](rank-session-protocol.md)
found little difference between the two APIs on dense Retail queries.
They share most of the computation. Compare each API **with itself**
before and after specializing a packed projection with 16 outputs.
The primary endpoint is **warm ns/query ↓ for Retail dense, session**.

## Change and correctness

* Keep the generic kernel for other output sizes. Specialize dense and
  CSR accumulation, including the residual projection. Keep separate
  float32 multiply and add, bias first, inputs in ascending column order,
  skip zero inputs as before. Keep the scalar head and exact SiLU.
  No new heap storage or additional packed weights.
* Test against an independent output-major loop for widths around 16,
  single and multiple outputs, sparse and dense inputs, empty rows,
  cancellation and signed zeros. Check nonfinite output rejection.
  Include a native release check, inference-only, native training and
  CPU LibTorch suites. Compare hidden-vector bits across builds on
  the complete prefixes, outside the timers.
* Use the original Uniform seed-42 models and validation prefixes
  in the [ranking manifest](results/native-rank-weighting.json).
  Verify the fitted matrix, groups and CSV digests, model identity
  and stable top-ten and full response hashes against the same archived
  candidate scores. No training, new selection or test rows.
  Require unchanged buffer capacity, batch allocator counts and bytes,
  and zero warmed session allocations, resizes and frees.

## Fresh paired experiment

Use the two unchanged release workers `rank_calls` and `rank_alloc`
from `f08563d` with `--no-default-features`. Save the original binaries
before rebuilding. Record both executable pairs’ SHA-256 values. Use
one CPU caller. Do not run other benchmark workers at the same time.

Repeat the [input and timing protocol](rank-session-protocol.md) with
**previous code → candidate code**, holding the API fixed. In order:

1. Retail (128 queries, 16,384 candidates, 32 passes), Microsoft Web
   (128, 37,259, 32), Restaurants (28, 238, 512).
2. Dense, parsed rows, CSR, cached hidden vectors. The last is a negative
   control: the timed head and selection bypass the projected layers.
   Preparing those vectors still affects whole-process costs.
3. Batch, session. For each, time the whole loop and then per-call latency
   in **separate** fresh processes. For each timer, one excluded process
   per build, then six alternating pairs, previous first in round one.
   Collect both allocation probes once per dataset and format.

This gives 18 workloads that exercise the changed layers and six controls.
Keep all 672 timing processes and 24 allocator probes. Retain integer
nanosecond bins, including same-tick calls. Use the median of process
statistics, including nearest-rank p50, p95 and p99. Take differences
within rounds first. Divide the median paired time change by the previous
median for percentages. Use the outer-clock processes for wall time ↓
and peak resident bytes through exit ↓, and keep unknown peaks null.

## Adoption rule

Adopt only with all correctness checks and the following results:

* Primary: at least five of six pairs faster, median paired warm time
  down at least 5%, paired p99 increase at most 5% of the previous median.
* Replication: at least 15 of 18 projected workloads have at least five
  faster pairs and a median paired warm time reduction of at least 5%.
  No projected workload has a median paired warm time increase over 2%.
* All 18 projected workloads have a measured paired peak increase of
  at most 1 MiB. Report p99 changes over 5% and all six vector controls
  separately, including any slowdowns. Make no latency claim for
  unmeasured widths, training, other hardware or model families.

Use exact signed integer sums of the two central values for thresholds.
Report the first complete run. An invalid run must be explained before
replacement. If the candidate misses, keep the generic implementation
and the measured tradeoff.
