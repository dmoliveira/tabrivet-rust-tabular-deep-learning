# Are the recurring single-row slowdowns reproducible?

Two [cost flags](README.md#cost-screen) recurred among the first ten
verified jobs in pass 002. This replay covers those two flags only.
Single-row p95 for the Cancer ridge classifier went from 44.250 µs in
the original study to 67.208 and 68.875 µs in passes 001 and 002.
Fashion-MNIST XGBoost went from 96.417 to 154.083 and 149.583 µs across
three seeds. For seed 123 it fell both times. All four model and full
prediction hashes matched the originals.

## Decision before measurement

* Compare the original study's retained `atlas_tree` and `linear.py` from
  `5b3449c` against the pass 002 workers (`82c5d54`). Both use the same
  XGBoost 3.4.1 library, scikit-learn 1.8.0 and original saved models.
  The source differences concern fit-time version checks and a separate
  replay action. The timed serving logic is the same. This tests whether
  the slowdown follows the workers under alternating order. It does not
  compare different library versions or test training speed.
* Six blocks in this order: Cancer, then Fashion seeds 42, 7 and 123.
  One fresh process per worker per case, same CPU host, single compute
  thread. Start with the original worker for Cancer, alternate within a
  block and reverse all pairs in the next block. Keep all 24 pairs.
* Use the original first 64 encoded rows. Retain a cold call, 64 warm-ups
  before each request size, 512 rotating singles and 128 batches of 64.
  Include the Python boundary or fresh DMatrix as in the
  [study](../../bench-atlas-protocol.md). Require the original input,
  model and full-score hashes, byte-identical served outputs and the
  original probe-vs-export checks. Keep private clocks, including slow
  calls. Report nearest-rank p95 in µs and worker high-water RSS.
* For each model take the median single p95 over its six processes per
  worker. Require **both** +25% and +1 µs on a strict majority of models
  and on the median of their medians. Also require a strict majority of
  paired increases crossing both thresholds **in each execution order**.
  Otherwise the flag did not reproduce. Report the batch clock and peak
  RSS descriptively. A negative finding does not show equivalence or
  identify the cause of a slow run.
