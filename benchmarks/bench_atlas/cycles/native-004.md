# Did the pass 004 batch reversals persist?

In [pass 004](004.md#cost-increases-to-investigate), all four flagged
native batch p95s rose on every scheduled seed. Three exceeded the
XGBoost DMatrix result even though their native p50s fell relative to the
[original study](../scores.md). The same native worker binary ran in
passes 003 and 004. Test the original and pass 004 releases back to back,
alongside the pass 004 tree worker. Separately check the only flagged
native training time: **Home Credit, 21.397 → 29.458 s**.

| Split | Fit / validation / test | Seeds | Batch-64 p95, µs · original native / 004 native / 004 tree |
|---|---|---|---:|
| ECG5000 | 425 / 75 / 4,500 | 42, 7, 123 | 170.375 / 780.583 / 494.875 |
| Home Credit | 209,106 / 36,902 / 61,503 | 42 | 250.792 / 897.500 / 528.833 |
| IEEE-CIS | 401,567 / 70,865 / 118,108 | 42 | 118.459 / 468.417 / 408.291 |
| 20 Newsgroups | 9,616 / 1,698 / 7,532 | 42, 7, 123 | 60.000 / 142.750 / 7,125.000 |

## Before measurement

1. Use the original `7ed8b30` and pass 004 `3128ce0` release workers,
   XGBoost 3.4.1, one compute thread and the standard allocator. Keep
   [the pass guards](README.md#replay). Use the original ECG5000 and
   Newsgroups models and inputs, including all three CSR arrays. Rebuild
   the [two compact splits](../scale.md) from source. Preserve ordered
   IDs, fit-only transforms, labels, features and seed-42 recipes.
2. Run **six Home Credit training pairs**, original first in odd pairs,
   pass 004 first in even ones. Use the first pass 004 model for serving.
   Refit IEEE-CIS native once and each missing tree once with the pass
   workers, outside the paired timing. Check validation lengths, earliest
   minima and model identities. Require the same loss trace in all 12
   Home Credit fits. Recheck each fit's full predictions and metrics;
   the archives retain selected losses rather than full native traces.
3. Before timing, check the complete test exports from all three serving
   builds for each split and seed against their own archived hashes and
   scores. Use the same 64 encoded rows for every worker in a triple.
   Require cold, single and batch outputs to match the corresponding
   export bytes, all 129 rows per process.
4. Six blocks in table and seed order. Let A, B and C be original native,
   004 native and 004 tree. Rotate `ABC ACB BAC BCA CAB CBA` by the
   zero-based block plus the zero-based position among the eight models,
   modulo six. This yields **48 triples, 144 fresh processes**, with
   each pair in either relative order three times per seed. Include
   DMatrix construction. After the cold call and 64 warm-ups per size,
   retain all 512 rotating singles and 128 batches per process: **92,160
   requests**. Use nearest ranks, include any zero ticks, reject an
   unresolved p95 and keep worker peak RSS separate from group samples.

## Decisions

* Test the four native batch flags and the Home Credit fit flag separately.
  Require 004 to exceed original by **at least 25% and 10 µs** per batch
  p95, or **25% and 1 s** per fit wall. Include process start, CSV input,
  validation and saving in fit wall. Show training-loop and worker CPU
  seconds separately.
* For the first three rows, also test the observed ordering: **004
  native batch p95 strictly greater than 004 tree p95**. A tie does not
  reproduce it. Newsgroups is a descriptive tree comparison.
* Each decision must hold on the median of seed medians, on a strict
  majority of seed medians and in a strict majority of matching pairs in
  **each** relative order (2/3 or 5/9). Each seed median uses six fresh
  processes per worker. The two contrasts share trials.
* Show batch p50/p95/p99, p95 range, counts of processes reaching the
  middle historical column above, and the share of batch wall spent in
  the slowest seven calls. Measure whole serving-child user plus system
  CPU outside the timed calls. It includes load, warm-up and output, so
  it cannot identify the cause of a slow request. A miss does not establish
  equivalence. These selected cases do not estimate fleet-wide latency.
