# RCV1 · filter before or after ranking?

The [Rust topic worker](native.md) ranks up to 103 positive cosines per
article but only needs scores at or above **0.18**. In the original test,
2,566,801 of 80,470,295 decisions were positive. Does filtering before
the top-k heap reduce scoring time without changing any decisions?

## Matched inputs

Use the [official split and training rule](README.md) from `0fa47dc`:
23,149 fit articles, all 781,265 test articles in source order, all 103
topics and the same 47,236 terms. Recheck all six compressed files. Use
the 512-term centroids and the original training-only threshold. No new
search. Retain the two inactive labels and empty documents in the output.
These are known test inputs.

Prepare the Float32 CSR data once. Write the existing worker input format
to private scratch, in blocks of at most 8,192 rows within each file.
Compute SciPy Float64 decisions separately from the original weights.
Check the row and label counts, micro-F1 and macro-F1 against the archived
reference. Hash the input and the ordered byte decisions. Pass the same
bytes to every process. Compare all 103 flags on every row against SciPy.

## Four pairs

Use one locked release build of `atlas_topics` with two modes. Both use
one thread, the same inverted index, score arithmetic, K, output packing
and standard allocator on the shared Apple M5 Pro. The only difference:

* **After**: select the positive top-k and stop at the first score below
  0.18, as in the original worker.
* **Before**: apply an inclusive minimum of 0.18 to each completed cosine
  before heap insertion. Return the same ordered prefix. Check the SDK
  separately on ties, adjacent floating-point values, signed cancellation,
  eligibility filters, Int8, both layouts, tiles and session reuse.

Start After in pairs one and three, Before in pairs two and four. Use
fresh processes. Retain **all 98 blocks** per process, no warm-up. Time
query validation, scoring, ranking and packing, excluding CSR decoding,
transport and checks. Report the sum, nearest-rank p50/p95/p99, rows/s,
build time and worker peak RSS per process. Keep index and session bytes
separate. Require 778,188 index bytes and 4,848 session bytes on this host.
Keep hashes of each ordered timing series.

Use the [pass guards](../bench_atlas/cycles/README.md#replay), with a
1,536 MiB sampled group ceiling, at least 1,024 MiB free and 1,800 seconds
for data preparation and measurement together. Preserve any stops. Use
the first complete collection; never pair across an interruption.

## Before changing the routine worker

Require zero differing decisions in every process. For both **total time
and block p50**, require a median paired saving (After minus Before)
of at least 10% of the After median and a strict saving in at least
three of four pairs. Reject a median paired increase in p95 or p99 above
10% of its After median, or in peak RSS above 2 MiB. Otherwise keep After
as the routine path. This compares two modes of one binary on one corpus;
it cannot establish a speedup for other thresholds or data.
