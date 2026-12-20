# Do fixed 64-wide projections help on Apple silicon?

20 December 2026 · frozen before changing or timing the kernel. On Cancer
and random Concrete, the [in-place XGBoost replay](../direct.md) had lower
64-row p95 than the original TabRivet path. Those measurements used
different host loads. Use them only as motivation: this experiment compares
two Rust builds, not two engines. No training, tuning or test inputs.

## One candidate

Use `5b3449caaf23ebaa325606e1ec9b20d2cccb39e5` for both sides. Generic
uses `src/model/row.rs` as published. Fixed dispatches 64 outputs through
the existing `dense_fixed::<64>` and `sparse_fixed::<64>` on macOS AArch64
only. AArch64 has 32 vector registers; 64 sums take 16 four-float vectors.
Spills or extra code could still make it slower. No change to the order of
products, signed-zero skipping, activations, storage or scalar heads.

Use isolated builds, Rust 1.100.1 `--locked --release --no-default-features`,
Apple M5 Pro, one caller and `RAYON_NUM_THREADS=1`. Reuse the
[existing workers](../../native/row_calls.rs) and separate allocation
probe. In **both** scratch copies adapt only the worker's input guard
from width 32 to 64 and the input cap from 68 to 416. Extend scalar
oracle tests for neighboring widths 63/64/65, cancelling terms, signed
zeros, multiple residual blocks, mixed columns and overflow. Run these
before the clocks. Keep the production source untouched until the decision.

## Saved validation rows

Use seed 42, original scalar, one residual block. Require the validation
matrix SHA-256 and model content SHA-256 in [the main records](../results.json).
Require byte-identical predictions to `7ed8b30` CLI `predict` on the
corresponding `valid.csv` at batch size 512, pinned below. Check exact
hidden bits across both builds, representations and batch sizes. Require
the same balanced heap allocations, resizes and bytes per warmed pass
within each build pair. Do not link the counting allocator into timers.

| Order | Rows | Channels | Passes per worker | Validation prediction CSV SHA-256 |
|---|---:|---:|---:|---|
| Concrete · random | 128 | 16 | 1,024 | `a48ef9980736de988b265c54124436f5c8fd9d50b8387320e484ebf425e57471` |
| Cancer | 69 | 60 | 1,536 | `d4344db7c7144ed275aa518f1e1fd2756a5faf058dac7811ef6768a59bd3c7b6` |
| Bank | 5,426 | 74 | 20 | `c34088f8acb097889f0acf927e29d87180be0490d6149f68e476ec5b235e7ae2` |
| Ames | 176 | 416 | 640 | `b28bdd8e36f4894ceedd9f490d65803bff0c2b924caf9e84a6001b0b7d3cf4a5` |

## Twenty cases

For each file, run Dense then CSR at up to 64 rows, Dense then CSR at
one row, then cached embeddings at up to 64 (control: skips both
projections). Keep final short batches. Include consuming and dropping
owned predictions. Exclude preparation, first request and verification.

Run all 40 allocation probes first. Then, per case, measure elapsed warm
time over the whole loop, then individual calls in separate processes.
For each clock run one excluded pair, then six measured pairs. Generic
first for warm-up and odd rounds; Fixed first for even rounds. Fresh,
sequential processes on the shared host. No other local benchmark jobs.
Preserve failures and the first complete valid collection. Keep per-round
warm ns/request, wall seconds and worker peak RSS from the outer clock,
and nearest-rank p50/p95/p99 including zero ticks from the individual
clock. Report the median of within-pair changes divided by the Generic
median. Do not subtract independently computed medians.

**Primary: Concrete, Dense, 64 rows.** Require a paired reduction of at
least 10% in warm time **and** p95, at least five faster warm pairs and
no more than 5% higher paired p99. Require at least 12 of 16 Dense/CSR
cases to improve warm time by at least 5% with at least five faster
pairs. Reject a paired warm or p95 increase over 5% or a paired peak
increase over 1 MiB on any of those 16. Report every p99 increase over
5% and all controls regardless of the outcome. A miss keeps Generic.
