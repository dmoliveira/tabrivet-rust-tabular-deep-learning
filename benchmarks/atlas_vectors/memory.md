# How many copies of the vector base do we need?

In [pass 004](../bench_atlas/cycles/004.md#run-log), SIFT1M needed a
541.69 MiB index. The Rust process peaked at 1,037.62 MiB and the largest
sample of the whole group was 1,599.67 MiB. GloVe's corresponding numbers
were 460.50, 468.36 and 992.19 MiB. These peaks need not coincide.
The [reader](run.py) loads the entire base before writing to the pipe.
On SIFT, [Rust](main.rs) also holds the original 128 coordinates per row
while building the 140-coordinate representation.

## Paired comparison

* **Original:** use both files at `b396723`. **Bounded:** send HDF5
  slices of at most 8,192 rows and read the base again in blocks for
  the SciPy checks. For SIFT reserve space for the wider rows up front,
  then expand in place from last to first. Keep the lift inside the
  build timer. GloVe keeps its original width and needs no lift.
* Build both release examples from the same Rust tree with the same
  toolchain and features. Check the original SHA-256 and byte size of
  each [archive](README.md#sources) on every run. Use all 1,000,000
  SIFT1M and 1,183,514 GloVe rows in file order. Keep the original
  [search protocol](protocol.md), including one warm batch per caller,
  two callers, 625 timed batches of eight per caller and one shared
  index. Limit numerical libraries to one thread.
* Four blocks, SIFT then GloVe. Start original first on SIFT and bounded
  first on GloVe. Reverse each order in each subsequent block. Use fresh
  Python and Rust processes on the pass host, standard allocator, one
  job at a time. Apply the [pass guards](../bench_atlas/cycles/README.md#replay)
  with a 2,304 MiB group limit and 900 s per job. Keep the first complete
  measurements, preserve interruptions and report any restart.
* Require identical ordered top tens for **every** query, including
  ties. Compare SHA-256 of the 100,000 row IDs as little-endian `u32`
  in query order. Require pass 004's strict Recall@10, miss and cutoff
  diagnostics, ten stable SciPy full scans, distance checks and exact
  index bytes. Retain only digests and aggregates for rankings. Recompute
  batch percentiles from the ordered nanoseconds and check each caller's
  sum separately against search wall. Keep raw clocks private.

## Decision before measurement

Decide per edition. Require at least three of four lower sampled group
peaks. The median paired saving must reach **700 MiB and 40%** of the
original median on SIFT, **270 MiB and 25%** on GloVe. Also require at
least 192 MiB median paired saving in Python high-water RSS on each.
Require 384 MiB saved in Rust on SIFT and allow at most 8 MiB growth
on GloVe. Never sum the high-water marks to estimate the group peak.

Reject if median paired growth exceeds both 10% of the original median
and 5 s for either full job wall or search wall, or both 15% and 20 ms
for batch p95. Report all pairs, median and range, build time, throughput
and batch p50/p95/p99. Job wall includes startup, archive verification,
transfer and the independent scans. Search wall excludes those costs.
The four pairs measure repeatability on this shared host, not four
independent datasets. Any correctness failure rules out adoption.
