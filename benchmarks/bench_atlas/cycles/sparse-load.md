# Can ordered column names lower sparse model load time?

In [passes 001–004](startup.md), the first IMDb prediction was faster
with TabRivet than with XGBoost on all 12 matched seeds, but the sum of
loading and scoring that row was slower. The classifier checks 41,883
feature names. Its duplicate check builds a hash set because the names
`0`, `1`, …, `9`, `10`, … are not in dictionary order.

## Change under test

Strict order by **(UTF-8 byte length, name)** also proves uniqueness.
Check the whole sequence under one ordering at a time. Accepting either
ordering separately for each adjacent pair would miss a repeated `b` in
`b`, `aa`, `b`. Preserve the dictionary-order shortcut, the general set
fallback, all string checks, feature and class order, tensor format and
checksum. Test separated duplicates, numeric length boundaries, Unicode
and arbitrary orders before measuring.

Compare the [pass 004](004.json) `atlas_native` release from `3128ce0`
with the same Rust sources plus this check and its tests. Use Rust
1.100.1, release settings, macOS AArch64, one compute thread and the
standard allocator. Record both binaries and the source change. This is
a saved-model comparison, independent of the [fit reader](../sparse/protocol.md).

## Matched trials

* Reuse all six [original](../results.json) CSR logistic models. Check
  ordered partitions, encoded inputs, labels and probes. Re-export every
  test row with each release and require exact scores and predictions.
  For `imdb-42` etc., map each key to an array of model content, test
  export and 129-row serving SHA-256 digests. The SHA-256 of the sorted
  compact JSON object is
  `dfbcd442565db7defac7592538b4c7298fb9eab0fd52a482669ddaa575543d8f`.
* Visit IMDb (25,000 test rows, two classes) and then 20 Newsgroups
  (7,532 rows, 20 classes), seeds 42, 7, 123 within each. Six blocks,
  alternating which build runs first across the six models. Reverse
  every pair in the next block. Original first on IMDb seed 42 in odd
  blocks. Keep all 36 pairs,
  three of each order per saved model. Measure in fresh processes after
  export, without flushing the file cache.
* Require each cold, single-row and batch output to equal its full export
  bytes. After the first prediction retain 64 warm-ups per size and all
  512 rotating single calls and 128 calls on the same 64-row batch. Use
  nearest ranks, count zero ticks, reject unresolved p95. Apply the
  [pass guards](README.md#replay) with 1,024 MiB group RSS, 1,024 MiB
  disk reserve and a 900 s measurement limit.

## Decision before measurement

On **each corpus**, require at least five of nine lower load times in
each order and median paired savings of at least 10% of the original
median **and** 0.25 ms across the 18 pairs. Require at least two of
three model medians to improve. Reject if the median paired increase
exceeds 0.25 MiB in serving peak RSS, or exceeds both 25% of the
original median and 1 µs for warm single p95 or 10 µs for batch p95.
Adopt only if both corpora qualify. Report first prediction time, load
plus first, full serving worker wall and CPU separately. This test does
not measure cold storage or training speed.
