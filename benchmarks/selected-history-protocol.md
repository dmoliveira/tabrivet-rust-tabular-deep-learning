# How much does one shopper’s history cost?

17 December 2026 (Sydney), at `22bac5a`, before implementing direct
lookup. The [active products example](../examples/active_products.rs)
constructs a new snapshot of every shopper to retrieve just one row.
Compare two ways to get the same **owned** count matrix from an
already indexed `PurchaseLog`. A service that caches a `Snapshot`
can borrow rows instead. This study does not time that case.

## Freeze the rows

Use both [UCI Online Retail extracts and their four CSV hashes](decay-protocol.md#data-and-clock)
(D. Chen, [UCI](https://doi.org/10.24432/C5BW33),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Read `examples/retail` then `data/shopping/retail-full`. Use the
complete event file in its original order, including future events.
Fit the 16,384-term TF-IDF encoder on the frozen catalog descriptions
and pass the resulting sparse matrix and owned events to
`PurchaseLog::from_sparse` once per process.

For each catalog use day 121 then 304, **strictly before** the cutoff.
Prepare three request lists before the first lookup:

1. **Single:** `[0]`.
2. **Mixed:** `[340, 0, 151, 209, 0, 18446744073709551615, 4276, 3976]`.
3. **All:** distinct shopper IDs with an earlier event, in ascending
   order, obtained from the input events.

Return one row per ID, in request order. Repeat duplicate rows.
An unknown shopper or one with no earlier purchases gets an empty
row. Count **distinct days** for each product and shopper. Keep
the full catalog width. Use a 64 MiB logical CSR output budget;
on a 64-bit target this counts eight bytes per stored pair and
eight per offset, including the final offset.

The [reference records](selected-history-anchors.json) come from
independent CSV counts. For each request append the shopper ID
(`u64`) and number of stored entries (`u32`), even if zero. Append
each product ID (`u32`) and count (`f32`) in ascending product order.
Hash the concatenated little-endian bytes with SHA-256. Require all
12 digests, dimensions, empty-row counts and logical sizes.

| Products | Day | Single cells | Mixed cells / empty rows | All rows | All cells | All bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 121 | 15 | 75 / 3 | 1,978 | 19,040 | 168,152 |
| 128 | 304 | 24 | 131 / 3 | 3,351 | 37,060 | 323,296 |
| 2,877 | 121 | 78 | 371 / 3 | 2,132 | 77,415 | 636,384 |
| 2,877 | 304 | 115 | 525 / 3 | 3,602 | 162,958 | 1,332,488 |

## Match the work

- **Snapshot:** call `before` each time. For Single, binary-search
  the returned IDs and `select_rows` as in the original example.
  For Mixed, binary-search each ID and append its row or an empty
  one with `CsrBuilder`. For All, move the history out with
  `into_history` and drop the IDs. Do not copy every row.
- **Direct:** look up the requested IDs in the chronological log
  and build the requested rows only. No cached cutoff or result.

Check the direct API independently with exact and one-byte-short
budgets, no requests, no events, same-day duplicates, out-of-order
events, extreme days and IDs, packed and wide logs and both catalog
formats. Require unchanged product suggestions and explanations in
the example. For each of the 12 cases and both paths, use a separate
calibrated `stats_alloc` process to count heap requests (allocations
plus reallocations), allocated bytes (including positive growth)
and frees for one repeated lookup through drop after a verified call.
Require balanced bytes. Keep these counters separate from the timer.

## Cost and decision

Time **day 304** for both catalogs in the order above, Single then
Mixed then All. Use one locked release `--no-default-features` worker,
one CPU caller on 64-bit Unix. Time the first request separately,
verify its complete answer outside the warm clock, then repeat the
same list **256 times**. Include lookup, constructing, consuming with
`black_box` and dropping the result on every call. Check the total
stored cells. A call is a whole list, including for All.

Use separate throughput then latency processes. For each clock exclude
one warm-up pair, then use six alternating pairs, Snapshot first in
round one. Apply the [build guard](story-filter-isolation.md). Keep
every attempt and the first clear pair in each slot, including warm-ups
(24 excluded and 144 measured processes). Stop on data, executable
or answer changes. Use the first complete collection.

Report median warm ns/request ↓, requests/s ↑, nearest-rank
p50/p95/p99 ↓, first request ↓, process wall time ↓ and exit peak
RSS ↓ (bytes and MiB). Use throughput processes except for percentiles.
Include parsing and log construction in wall time and peak RSS.
Take the median of six within-round Direct minus Snapshot differences.
Flag warm or p99 increases above 5% of the corresponding Snapshot
median, and peak increases above 1 MiB. Keep missing peaks and their
flags null.

Primary: **2,877 products, Single**. For a speed claim require at
least five warm wins, a paired median reduction of at least 10% of
the Snapshot median, p99 increase at most 5% and complete paired peak
increase at most 1 MiB. Recommend direct lookup for the primary case
only if it also cuts allocated bytes by at least 90%. Report the All
case separately; global buyer counts, ages and labels need a snapshot.
