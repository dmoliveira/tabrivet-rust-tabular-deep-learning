# How much work does a top-ten report need?

17 December 2026. Plan at `41fee10`, before the new API, unlabeled-row
optimization or timing collection. The [heap study](sparse-reports-protocol.md)
only asked for prefixes as long as the stored rows. This time measure
elapsed time, tails and peak RAM for a **whole report**, with separate
allocation probes. Test both short rows and rows much longer than ten.

## Freeze the input and the answers

Use the two overlapping [UCI Online Retail](https://doi.org/10.24432/C5BW33)
catalogs (D. Chen, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Check both CSV hashes in the [input manifest](selected-history-anchors.json).
Use October **All** from the [buyer study](buyer-bm25-protocol.md):
earlier shoppers in ascending ID order, counts of distinct purchase
days before day 304, binary labels in `[304, 365)`, including rows
without a label. Day zero is 1 December 2010. Fit ten positive neighbors
per product with buyer BM25 (`k1 = 1.2`, `b = 0.75`), excluding self.
Multiply the counts by the graph in ascending source ID order, rounding
each product and sum to float32, allowing repeat purchases.

Use a 64 MiB logical limit each for the window, graph and score matrix.
Prepare either **Ten** (up to ten positive scores per row) or **Full**
(every nonzero score, all positive here). Select by descending score,
then ascending product ID. The stored scores stay in column order.
An independent Python reconstruction checked the window, graph, top-50
matrix, ordered IDs and four report depths against the published data
before this plan. [Expected counts and digests](prefix-reports-anchors.json):

| Products | Queries | With labels | Ten scores | Full scores | Full with labels | Full width per row | Rows over ten |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 128 | 3,351 | 1,521 | 33,510 | 140,830 | 78,240 | 10–126 | 3,057 |
| 2,877 | 3,602 | 1,706 | 36,020 | 778,916 | 478,877 | 10–2,117 | 3,510 |

```text
e175ab4dea7309ce15d847271b3686a6c2f5ab268b950d240864409002102fca  selected-history-anchors.json
e4b4e14b47f7b7bbd82ba78e530aca5f181c1570ff21c5c158105a72edeb1f5c  prefix-reports-anchors.json
9578984d5a93f093029d6770afdb895e6be5e5717b0a9b5c2adb08faa70af65d  results/sparse-reports-128.json
25d80d91767dda74b0687fb455d0e8763700fc797090497036dcec32d5562f50  results/sparse-reports-2877.json
```

## Eight paired workloads

Run 128 then 2,877 products; within each, Ten then Full; within each
matrix, **Ranking** then **Discovery**. Use `[1, 3, 5, 10]` in one call.

* **Lists**: stream `ranked_columns()` into `report_shortlists` or
  `report_discovery`. Include sorting and validating every ID.
* **CSR**: call the corresponding method directly on the same scores.
  Reuse selection scratch across rows, never across reports. Ranking
  may read just the row offsets for queries without labels. Discovery
  needs those queries’ suggestions for catalog exposure.

Count every stored score in `ranking.rows`, including unlabeled rows
and scores below tenth place. All other fields must match the selected
depths of the archived BM25 Sweep. Require exact equality between
native reports and integer references; allow `1e-12` absolute error
for archived floating-point scores. Verify the two paths’ per-query
visitors outside the measurements. For discovery use the [six-field
encoding](retail-runner.md#measure-sparse-reports). Check streamed
best-first `(ID, score)` pairs against the full sort, including score
bits. Hash the ordered top ten as little-endian `u32` length then
`u32` IDs per row, and check [CSR digests](../examples/retail/checksum.rs).
Separately test signed scores, empty rows, ties at the boundary,
invalid inputs, callback cancellation and exposure below ten.

## Measure and decide

Use a fresh [hosted runner](retail-collection.md), Ubuntu 24.04,
Rust 1.100.1, locked inference-only release, one caller with
`RAYON_NUM_THREADS=1`. Local development checks do not supply results.
Run the 16 [calibrated probes](native/allocations.rs) first, Lists then
CSR per workload. Count construction through return, then count drop
separately. Require balanced requests and bytes, with no allocation
on drop. Report cumulative bytes, requests (including reallocations)
and bytes retained by the returned report.

Use a single timing executable without the counting allocator.
Each workload has two clocks: throughput then individual latency.
Each clock has one excluded warm-up pair, then six alternating pairs
starting with Lists first. Use fresh processes for both arms, **32
warm-up and 192 measured** in total. Log every [guard](story-filter-isolation.md)
attempt. Keep the first complete valid schedule, including regressions
or missing peaks. Stop and document errors before retrying.

Report preparation separately (CSV to score matrix), then first call.
Verify its report outside the clock. Measure **200 warm reports per
process**, each with all scratch setup, selection, evaluation, consumption
with `black_box` and drop. No callbacks supplied by the benchmark, no
cached answers or serialization inside the clock. Check consumed counts.
Use throughput processes for warm time per report ↓, reports/s ↑, process
wall ↓ and peak RSS through exit ↓, including preparation and checks.
Keep missing peaks null. Record nearest-rank p50/p95/p99 ↓ within each
latency process. Report side medians and median paired CSR minus Lists
differences, using the Lists median for percentages.

Primary: **Discovery, Full, 2,877 products**. Call a workload faster if
at least five warm pairs improve, paired warm time falls by at least 10%,
paired p99 increases by at most 5% and all six paired peaks are available
with a median increase of at most 1 MiB. Flag warm or p99 increases over
5% and peak increases over 1 MiB. Recommend direct CSR for speed on the
primary workload only if it qualifies and uses no more cumulative bytes,
requests or retained heap. These are comparisons of complete APIs. Do
not attribute a timing difference solely to selection or skipping rows.
