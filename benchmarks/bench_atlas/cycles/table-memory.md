# Does finishing table preparation in a child reduce the whole-job peak?

[Pass 002](002.md#run-log) sampled 3,567 MiB on Porto Seguro, 3,077
on Santander and 3,030 on Home Credit. Each is over 1 GiB above its
largest training worker in both full passes 001 and 002. The measurements
can occur at different times. Subtracting them does **not** give the
parent's resident memory.

Compare the existing Python driver at `c52ed6f` with the same driver
running only [table preparation](../tables.py) in a fresh child. The
candidate waits for success and reads the child's `split.json` before
starting any trainer. Both run the unchanged exporter, with the same
source hashes, feature conversions, row order, stratification, missing
values, overlaps, schema, CSV and label bytes. Include child startup,
memory and exit in the whole-job measurement.

## Before measurement

* Use all rows and the [three-engine schedule](../scale.md) on **Porto
  Seguro, Santander and Home Credit**, in that order. Use the same pass
  003 releases, archives, Python, libraries, thread limits, allocator and
  [resource guard](README.md#replay). Run the full compact job through
  both tree runtime checks. Use fresh processes, one job at a time.
* Four blocks. In the first, run the original first on Porto and Credit,
  child first on Santander. Reverse each pair in each successive block.
  Keep every result in order, without warm-ups or timing exclusions.
* Verify the original split and channel signatures, all nine model and
  test-output digests, selected checkpoints, metrics, probe comparisons
  and saved-model compatibility. Independently recheck every retained
  clock and compare the seed-42 native, tree and linear costs. The
  classifier and regressor implementations are outside this change.
* Decide **per table**. Require a lower sampled whole-job peak in at
  least three of four pairs and a median paired saving of at least
  **256 MiB and 10% of the original median**. Reject a method if median
  paired whole-job wall grows by both **10% and 2 s**. Keep the original
  method on any miss. Report medians and ranges, individual pair deltas
  and worker high-water marks. No conclusion about performance on
  unmeasured tables or about the precise allocation behind a peak.
