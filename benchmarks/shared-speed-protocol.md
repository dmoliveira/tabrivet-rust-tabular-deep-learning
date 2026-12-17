# Does reusing one row make a prediction faster?

17 December 2026 UTC. Plan at `92bb0de5d9bbb027e25db3602e44e2d0bd9c4083`,
after the [allocation study](README.md#shared-prediction-scratch-space)
and before writing or running a timing worker for these builds. The heap
result is already known. Time the **same public calls** separately, on
another machine, without a counting allocator. The primary comparison
is **Scaled Spambase, full answer, Dense batch 1**.

## Two fixed libraries

| Order | Git revision | Git tree of `src/` |
| --- | --- | --- |
| Before | `a20a3341b0e980a239a504b56c36796f98f3678e` | `ab9d11c119c451774b5cd2dbd8a6eef5a22fe09c` |
| Reuse | `088d976a45b494c533dbdd736c732c8e27a1a1c6` | `c1ad27f3861da0424b6a7f5cef9ec9a20cd4fb09` |

Use one fresh GitHub-hosted Ubuntu 24.04 x86-64 runner, Rust 1.100.1,
and separate clean target directories. Put the same new worker source
in `examples/shared_calls.rs` in both checkouts so Cargo can discover
it without editing either manifest. Build each with `cargo build
--locked --release --no-default-features --example shared_calls`.
Use the default release settings and one CPU inference thread with
`RAYON_NUM_THREADS=1`. Complete all builds and fitting before collection.
Record the runner, compiler, checkout revisions, source and executable
digests. Check the executable files independently of the workers’ own
identities. The following SHA-256 values must agree in both checkouts:

```text
ae9b6a650adcee6376cef4bd2f5f9d6c11bba8384abf8004289c68266452f571  Cargo.toml
0b31fcada22e1ef1bb7563bb9b03eb6e7ff142bd51b037beb3ec3cbdc169fb25  Cargo.lock
c1ea60c1626cbf7b48aba9023b256acf037f896d4812f4ad730ceb6e80e40fda  benchmarks/native/call_clock.rs
27f9e11db40ad2d102d12eed8d81ac8f5a7d070e5ed3cb0568f729a5aec0c71f  benchmarks/native/shared/inputs.rs
fcb6748169d316a77aa6896545ec3c317ffd7e841573db6a373c155d445d93da  benchmarks/native/shared/answers.rs
128ed1b1bafb9d63d8b5a7542ac9b51d92d5b9fd359ae3d072a155f8197b6249  benchmarks/shared-scratch-protocol.md
```

## Same fitted inputs and answers

On the runner, use `cargo xtask shared-fixtures` **once** for seed 42.
Use the [three shared recipes](shared-scratch-protocol.md#same-models-same-inputs)
with the same training, selection and calibration rows. The selection
and calibration hashes are fixed. Keep that runner’s selected epochs,
model **content** digests, temperature JSONs and CLI identity. Training
can differ across hosts; compare the two builds on the same saved files.
Use the selection CSVs only for inference. No test exports or tuning.

Before timing, export nine references with the fixture CLI, `predict`,
CPU, one thread, batch 512. Airfoil: full regression. For each classifier:
Raw and Scaled, each full and `--top-k` (1 for Spambase, 3 for Digits).
Keep the exact CSVs. Rank by the Raw mean then smaller class ID,
returning probabilities from the whole distribution even when scaled.

Follow the **[55 passes in declaration order](shared-scratch-protocol.md#55-matched-passes)**:
Airfoil, Spambase, Digits; Raw then Scaled; full then shortlist;
Direct 1, Rows 1, Dense 1, CSR 1, Rows 32, Dense 32, CSR 32.
Omit Scaled and shortlist for regression and Dense for shortlists.
Check all 55 pairs in this order, Before then Reuse, in 110 untimed
verification processes before starting either clock. Preserve file order,
all rows and the last short batch in every pass.

Require matching model, sidecar and input identities, plus SHA-256 of
the fitted matrix in row-major little-endian float32 order (both
zeros encoded as positive zero). Check prepared Dense and CSR inputs
against that matrix. In each process compare the complete requested
route with a full-row reference, including the first call. Verify IDs,
`f64` bits and CLI CSV digest with the same [answer checker](native/shared/answers.rs)
as the allocation study. A mismatch stops collection.

## Separate throughput and latency

For each of the 55 workloads, use the [outer clock, then the individual
clock](native/call_clock.rs). On **each clock** launch an excluded
warm-up pair (Before, Reuse), then six measured pairs, Before first in
odd rounds, Reuse first in even rounds. Use one fresh process per side,
never concurrently. Use the [build guard](story-filter-isolation.md)
on whole pairs including warm-ups. Save every attempt and retain the
first clear pair for each slot. This is **220 warm-up and 1,320 measured
processes**, or 770 accepted pairs, plus any rejected attempts.

| File | Rows | One row: passes × calls | Up to 32: passes × calls | Last batch |
| --- | ---: | ---: | ---: | ---: |
| Airfoil | 307 | 64 × 307 | 128 × 10 | 19 |
| Spambase | 425 | 64 × 425 | 128 × 14 | 9 |
| Digits | 364 | 64 × 364 | 128 × 12 | 12 |

Report load and request preparation together, then time the first
prediction through return separately. Verify it and one full pass
outside the warm clock. Every timed call includes input checks, raw
encoding on Direct and Rows, scoring, optional calibration, output
construction, `black_box` consumption and drop. Use prepared matrices
for Dense and CSR. No I/O, reference scoring, hashing or sorting of
timing samples inside the loop. The measured processes cover **9,871,872
calls and 22,960,128 rows per clock**, both sides combined.

Use the outer-clock processes for warm time per call ↓, calls/s ↑,
rows/s ↑, load and preparation ↓, first call ↓, process wall time ↓
and peak RSS through exit ↓. The latter two include verification.
For individual-clock processes keep exact nanosecond histograms and
report nearest-rank p50, p95 and p99 per call ↓, keeping zero ticks.
Show side medians and medians of the six paired Reuse minus Before
differences. Divide paired changes by the corresponding Before median
for percentages. Leave missing peak counters null.

## Decision

A workload qualifies for a speed claim only with identical answers,
**at least five** strictly faster warm pairs, **at least 10%** lower
paired warm time, **at most 5%** higher paired p99 and **at most 1 MiB**
higher paired peak, with all twelve outer-clock peak readings available.
Use signed integer middle sums for inclusive decisions. Flag warm or
p99 increases over 5%, peak increases over 1 MiB and missing peaks.
Report the primary outcome and every other workload, including misses.
Do not pool datasets, infer a benefit from allocation counts or replace
a completed schedule. Keep the first complete valid hosted collection;
document failures before retrying. Local and synthetic runs are checks
only.
