# Did the three native batch flags in pass 005 follow the release?

All three [native flags](005.md#cost-increases-to-investigate) concerned
batch-64 p95 on regressions. None recurred from 004. The native serving
binary was identical in passes 003–005. Recheck the original and 005
releases back to back on the same nine saved models.

| Main split | Fit / validation / test | Inputs | Batch p95 µs · original → 005 | 005 batch / single time per row |
|---|---|---:|---:|---:|
| Housing | 14,035 / 2,477 / 4,128 | 23 | 45.084 → 60.875 | 79.1% |
| Concrete · grouped | 674 / 161 / 195 | 16 | 54.250 → 99.125 | 77.5% |
| Energy · cooling | 448 / 128 / 192 | 16 | 61.875 → 136.583 | 153.5% |

## Matched replay

Use the `atlas_native` releases from `7ed8b30` and `d02c0e8`, one
compute thread on the same Mac and the standard allocator. Keep the
[pass guards](README.md#replay) with a 1,024 MiB group ceiling,
1,024 MiB disk reserve and 900 s collection limit.

1. Use the [original study](../results.json) scalar networks, seeds
   42, 7, 123 within each row in table order. Check partitions, recipe,
   encoded matrices, labels and probes. Both releases must reproduce
   all 27,090 test predictions across 18 exports, including RMSE and MAE.
   Require cold, single and batch outputs to match the test export bytes.
   Use keys `housing-42`, `mixtures-42`, `energy_cool-42` and likewise
   for seeds 7 and 123. Each maps to the SHA-256 digests of the model
   content, test output and 129-row probe, in order. The sorted compact
   JSON object hashes to
   `53c58ecd0357a67f4428b63b8f1b2b43d985d59750923d3f2e7891dedafbab74`.
2. Six blocks, original first on Housing seed 42 in odd blocks.
   Alternate the first worker across the nine models in each block.
   Reverse every pair the next block. Keep all **54 pairs**. Use a
   fresh process per model and release. After the first call, each
   request size gets 64 warm-ups. Time 512 rotating single calls then
   128 batches on the same 64 rows. Retain all **69,120** clocks,
   including zero ticks. Use nearest ranks and require a resolved p95.
3. For each task independently, require an increase of at least **25%
   and 10 µs** in batch p95 over original. Both limits must hold for
   the median of the three seed medians, at least two seed medians and
   at least five of nine pairs in **each** launch order. Each seed
   median uses six processes per release. A miss does not prove equal
   latency. These selected splits do not estimate overall latency.

Show the batch p50, p95, p99, p95 range, peak RSS, process wall and
worker CPU. Also report the [cost per row](batch/README.md) and
fraction of batch time in the slowest seven calls. Compute the ratio
and fraction within each process before taking medians. A slower p95
need not make batching more expensive per row. These clocks cannot
identify why a request was slow.
