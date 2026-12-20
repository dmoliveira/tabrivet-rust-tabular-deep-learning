# HIGGS · isolate the cost of writing three CSVs

The [bounded handoff](memory-scores.md) finished with less sampled group
memory, but dense preparation took 214.76 s against 152.80 s in pass 001.
The next full pass measured 228.68 s of preparation and 134.75 s of fitting.
Those observations do not identify a cause. Test one change: replace
`DataFrame.to_csv` with a Rust block formatter. Freeze before implementing it.

## Paired preparation

* Compare the [bounded driver](memory.md) at `82c5d54` with the same driver
  calling `atlas_higgs` for formatting. Keep the verified UCI gzip, order,
  pandas 2.2.3 decoding, 100,000-row float32 blocks, clipping, split, test
  labels and pandas round-trip check on **every block**. Use integers for
  labels and preserve NumPy 2.3.5's shortest decimal spelling, including
  signed zero, exponent notation and newlines. No cached decoded data.
* Check a generated case with rare small values, boundary magnitudes,
  ties and error inputs before timing. Reject any changed label, partition
  count, test-label digest, CSV length or SHA-256. Require all 3,083,879,418
  CSV bytes to match the earlier split digests. Score the first successful
  Rust-prepared split through [the four-epoch recipe](dense.md) once, after
  the preparation timer stops. Require the same validation trajectory,
  checkpoint, model content, prediction hashes and metrics as pass 001.
* Three pairs of fresh Python processes, one thread on the same host.
  Use pandas first, Rust first, pandas first. No warm-ups, dropped trials
  or retries for timing. One set of CSVs on disk at a time. Include input
  verification, decoding, formatting (including subprocesses), CSV readback,
  writes and final digests in preparation wall. Time the formatting calls
  separately. Sample memory for the entire process group, with the same
  4,608 MiB guard, normal host pressure and 1,024 MiB disk reserve.
  Record parent and child peaks separately at the end of preparation,
  before any training. No throughput claim about model serving.
* Use the Rust formatter in later passes only if preparation time falls
  in all three pairs, the median paired reduction is at least 15% of the
  pandas median, and its median parent peak plus maximum formatter peak
  is at most the pandas median parent peak plus 64 MiB. The sum of separate
  peaks is conservative and may exceed the concurrent peak. Report the
  full ranges and slower phases even if the decision is negative.
