# Can a shopper ID go straight to a recommendation list?

17 December 2026 (Sydney), at `9cf2d08`, before implementing a reusable
profile product. The [CSR comparison](csr-cosine-protocol.md) supplies
ready-made shopper vectors. A service with only a purchase log has to
build the vector when the request arrives. Compare the same live work
with owned intermediate matrices and with borrowed buffers. Neither
path may keep earlier answers, histories or profiles between requests.

## Hold the answers fixed

Use the two D. Chen [UCI Online Retail](https://doi.org/10.24432/C5BW33)
extracts ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)),
the [CSV digests](selected-history-anchors.json) and all ten
[CSR fingerprints](csr-cosine-protocol.md#freeze-the-answers-before-changing-storage).
Retain events strictly before 1 October 2011, day 304. Fit the same
16,384-term TF-IDF encoder on each frozen catalog. Build one sparse
`PurchaseLog`, one sparse cosine index and the list of products sold
on days 297–303. Use the original Float32 product rows to build
profiles, even for an Int8 index. The log normalizes its own copy.
Where the index already holds the original rows, borrow those.

Visit every earlier shopper in ascending ID order, once per pass.
Count distinct purchase days. Subtract previously purchased products
from the active list but use **all** purchases to build the query.
Multiply the count row by the product matrix with separate f32
products and additions in ascending product order. Drop exact zeros,
accumulate squared lengths in ascending feature order in f64, divide
in f64, round to f32 and discard rounded zeros. Use `search_within`
with `k = 50` and the same ties, codes and precision as the CSR study.

| Products | Earlier events | Requests | History cells | Profile cells | Eligible pairs | Ranked pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 61,152 | 3,351 | 37,060 | 111,212 | 385,429 | 167,415 |
| 2,877 | 227,050 | 3,602 | 162,958 | 361,977 | 5,447,715 | 180,100 |

Check the product digest and the full day-304 **All** history digest
in the [ordered history format](selected-history-protocol.md#freeze-the-rows).
Stream the profile, eligibility and answer digests in the original CSR
formats; never materialize the batch for verification. Require exactly
`min(50, eligible)` results on every call, including short lists. Test
signed weights, empty inputs, cancellation, underflow, overflow, malformed
IDs, exact and one-byte-short budgets, and reuse following a failure.

## Compare the two paths

* **Owned:** call `history_for` with one ID, `mul_sparse` and
  `normalize_rows` on each request. Allow 64 MiB logical output per
  matrix. Drop both matrices inside the request.
* **Borrowed:** call `HistorySession::row` and project its slice in
  one reusable buffer, at most **8 bytes per feature**. The session
  must not cache an answer. Check capacity after the pass.

Both paths reserve the same eligible-ID vector and cosine session
before the first call. Include their retained capacities alongside the
history and profile workspaces. The active ID list, catalog, log and
index are shared. On a 64-bit host the expected per-caller budgets are:

| Products | Index | Owned bytes | Borrowed bytes | Of which history + profile |
| ---: | --- | ---: | ---: | ---: |
| 128 | Float32 | 3,940 | 7,340 | 1,536 + 1,864 |
| 128 | Int8 | 3,241 | 6,641 | 1,536 + 1,864 |
| 2,877 | Float32 | 21,640 | 70,628 | 34,524 + 14,464 |
| 2,877 | Int8 | 16,216 | 65,204 | 34,524 + 14,464 |

Run eight separate [calibrated allocation probes](native/allocations.rs),
one per side and workload. Use quiet and forced allocation, growth
and release controls. Verify each full pass before and after counting.
Count one pass of live lookups, consuming each result with `black_box`.
Require positive balanced allocations and bytes for Owned and **zero
allocations, reallocations and frees** for Borrowed. Report positive
growth in allocated bytes and allocations plus reallocations as heap
requests. Workspace setup is outside the counters.

## Timings and interpretation

Use the [hosted collection rules](retail-collection.md) for a **new**
study on one Ubuntu 24.04 runner, Rust 1.100.1, 64-bit, one CPU caller,
locked release `--no-default-features`. Use the first complete valid
schedule, including slowdowns. Stop and document any failed collection
before retrying. No comparison to the clocks for precomputed queries.

Measure 128 then 2,877 products, Float32 then Int8. Use four passes
for 128 and one for 2,877. Exclude the allocation counter from the
timer. Record load, setup, then the first call. Verify a full pass
before timing repeated requests. Include history lookup, profile
construction and normalization, eligibility, validation, scoring,
selection, consumption and dropping any owned buffers. Check the total
number of ranked pairs.

Use separate throughput then latency processes, one excluded warm-up
pair and six alternating measured pairs on each clock, Owned first
in round one. Keep every [guard](story-filter-isolation.md) attempt
and the first clear pair per slot (16 excluded, 96 measured processes).
Report warm ns/shopper ↓, shoppers/s ↑, first call ↓, process wall
time ↓ and exit peak RAM in bytes and MiB ↓ from throughput processes.
Take nearest-rank p50/p95/p99 ↓ in each latency process. Report
medians per side and median paired Borrowed minus Owned changes.
Flag warm or p99 increases over 5% of the Owned median, or paired peak
increases over 1 MiB. Keep missing peaks and their flags null.

Primary: **2,877 products, Float32**. Require identical answers and
all allocation checks. Qualify a workload as faster only with at least
five warm wins, a paired warm reduction of at least 10% of the Owned
median, a paired p99 increase at most 5% and a paired peak increase
at most 1 MiB with all readings present. Recommend Borrowed for lower
latency on the primary workload only if it qualifies and adds at most
64 KiB of retained buffers per caller. Assess avoiding heap traffic
separately from latency or peak RAM.
