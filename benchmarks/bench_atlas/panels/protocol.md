# Can wide batches reuse the same input weights?

[Pass 003](../cycles/003.md#scores-latency-and-ram) recorded higher native
batch-64 p95 than the sklearn linear control on both Fashion-MNIST and HAR.
Those are different models. Compare two builds of the **same** network
to find out whether reordering work across rows helps.

On the original 64 probes, each Fashion-MNIST row activates 784 columns
and each HAR row activates 561. At 64 hidden units, their active first-layer
weights occupy 196 and 140.25 KiB respectively. This host reports 128 and
64 KiB L1 data caches for its two core types. Cache reuse is a hypothesis;
this experiment measures latency, not cache misses.

## One change

Start both builds at `ecffd47f832a9b11cb17a4f5f60f8efc4247176c`.
Use the same `atlas_native` worker, locked release dependencies, Rust
1.100.1, macOS AArch64, Apple M5 Pro, one thread and the standard allocator.

* **Row** uses the existing [fixed 64-wide kernel](../width64/).
* **Panel** visits up to 128 consecutive columns (32 KiB of weights)
  across up to 16 rows before advancing. Carry the 64 sums per row in
  bounded scratch space. Use it only for dense, single-network batches
  with at least 16 rows, at least 1,024 inputs and 64 hidden units on
  macOS AArch64. Keep the original weight layout and skip both signed
  zeros. Preserve bias-first accumulation, column order, float32 rounding,
  residual blocks, output head and row order, including short final tiles.
  Check embeddings and logits against a row oracle, including uneven
  shards, boundary widths, cancelling terms and overflow, before timing.

No training, new features or model selection. These are known test inputs.
Require the [original](../results.json) scalar networks, test matrices,
probes and predictions from seeds 42, 7 and 123. Check both workers on all
40,059 test rows per build (354,606 output values). Require every export
and all 129 cold, single and batch probe rows per process to match byte
for byte. The 12 saved probe SHA-256 values keyed by `split-seed` have
sorted compact JSON SHA-256
`93b31e6178b92ab02e4c71716ccc5fcbb52d532fbde1b1c5aaec12ceb5a1427a`.

## Order and decision

Run six blocks. Within each block visit seeds 42, 7, 123 in order, and
within each seed visit `fashion`, `har`, `ames`, `cancer`. Ames and Cancer
have narrower inputs and test the unchanged route. Alternate Row/Panel
and Panel/Row at every pair, reversing the starting order on even blocks.
Start block one with Row. Run serially on the shared host under the
[pass guards](../cycles/README.md#reading-the-clocks), with 1,536 MiB group
RSS, 1,024 MiB free disk and 1,800 seconds for collection.

Use a fresh process for each side. Keep all 72 pairs, 144 processes and
92,160 timed requests. Exclude loading, the cold call and 64 warm-ups per
size. Rotate through the first 64 encoded rows for 512 singles, then make
128 batch-64 calls. Include decoding and returning the output values.
Retain zero ticks; reject unresolved p95. Report nearest-rank p50, p95
and p99, worker peak RSS, order counts and p95 ranges.

Decide separately per split using all 18 pairs. For each measure, take
the median of **Panel minus Row** and divide by the Row median for a
relative change. Do not divide independent time medians to claim a saving.

* On **each** wide input, require at least **8%** lower batch p50 and
  p95, with at least 12/18 faster pairs including at least 5/9 in each
  order for **each** percentile. Reject a batch p99 increase above 10%.
* On every split reject a median paired peak increase above 1 MiB or a
  single p95 increase exceeding both 10% and 0.25 µs. On either narrow
  control reject a batch p95 increase exceeding both 10% and 3 µs.
* Adopt only if all checks pass. Report every failed attempt and the
  first complete valid collection. Otherwise retain Row.
