# Can independent dense projections share work?

Freeze before changing the solver. On [Ames](scores.md), 416 columns
and 299 iterations made the Rust solver slower than float64 LSQR
(146 vs 23 ms median). The cost to investigate is the Rust fit call on
already loaded matrices. Changing the stopping rule, reduction order or
the amount of work in a fit would confound the comparison.

## One candidate

Compare two Rust 1.100.1 release builds of `82c5d54`, changing only
`src/matrix/ridge/fit.rs` in the second. On macOS AArch64 with at
least 128 dense columns, accumulate four independent row projections
together, then apply the four updates to each output in row order.
Maintain column order within each projection and process remaining rows
normally. No extra heap buffers. Keep scalar prediction, the sparse path,
penalties, iteration caps, convergence checks and public API fixed.

## Workloads and acceptance

* Same CPU host, one thread. Run the [previous worker](protocol.md) on
  all eight pinned regression splits, plus deterministic synthetic dense
  inputs with 997 rows and widths 127, 128, 129, 256, 416 and 1,024.
  These straddle the cutoff, include an incomplete block and exercise
  larger dot products. Generate float32 values with a local NumPy PCG64
  seeded by width, include signed zeros, constant and duplicated columns.
  Predict 127 further synthetic rows, including 64 probes. Keep α=10 for
  MovieLens and 1 for all other cases, relative tolerance 1e-10 and the
  4,096-step cap. Synthetic data tests numerical
  behavior and cost, not prediction quality on unseen data.
* Six fresh pairs per workload, alternating first process by pair and
  workload. No warm-up fits, no outlier removal. Record solver wall,
  process wall including I/O and peak RSS. Require byte-identical models,
  iterations, residuals, workspace and full prediction files in every
  pair. On the eight recorded splits also require the previous Rust
  model, prediction and serving-probe hashes. Keep all clocks private
  except per-process aggregates.
* Adopt only if **Ames** and **each synthetic wide case** have at least
  five faster solves out of six, a median paired reduction of at least
  10% of baseline median solver time and median paired peak RSS growth no
  greater than 1 MiB. Report the other workloads as controls; investigate
  any increase above both 10% and 1 ms in median paired solver time.
  A miss leaves the previous implementation in place. This comparison
  tests a native optimization, not parity with LSQR timing.
