# Can we follow the words instead of reading each product?

17 December 2026 (Sydney), at `e223245`, before implementing an inverted
cosine index. A product with no words in common with a query gets a zero
dot product. It may still belong in the top 50. Test whether following
postings (the list of products for each word) saves time while keeping
the exact scores, including the sign of zero.

## Fix the requests and the work counts

Use the two D. Chen [UCI Online Retail](https://doi.org/10.24432/C5BW33)
extracts ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)),
the [four CSV hashes](selected-history-anchors.json) and all ten
[CSR input and answer digests](csr-cosine-protocol.md#freeze-the-answers-before-changing-storage).
Reuse the fixed pre-April catalogs, TF-IDF fit with at most 16,384 terms,
day 304 cutoff (1 October 2011), distinct earlier purchase-day weights,
normalized Float32 profiles in CSR and original shopper order. Rank the
products sold on days 297–303 that the shopper never bought before day
304. All earlier purchases contribute to the profile. This is a serving
comparison with fixed answers, not another test of purchase prediction.

Two independent CSV calculations give these counts per pass. A posting
visit is one nonzero encoded product coordinate for a nonzero encoded
query coordinate, **including** products outside the eligible list.
An overlap counts each eligible product at most once. On these
nonnegative inputs, positive cosine and overlap are equivalent.

| Products · precision | Query nonzeros | Posting visits | Eligible overlaps | Eligible without overlap | Zero results at 50 | Shoppers with ≥50 overlaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 · Float32 | 111,212 | 472,171 | 161,244 | 224,185 | 33,975 | 1,776 |
| 128 · Int8 | 111,212 | 472,171 | 161,244 | 224,185 | 33,975 | 1,776 |
| 2,877 · Float32 | 361,977 | 11,087,929 | 3,140,031 | 2,307,684 | 838 | 3,568 |
| 2,877 · Int8 | 361,786 | 11,086,974 | 3,140,011 | 2,307,704 | 838 | 3,568 |

Hash each shopper ID as `u64`, overlap count as `u32`, then the
overlapping eligible IDs in ascending order as `u32`, all little-endian:

| Products | Precision | SHA-256 |
| ---: | --- | --- |
| 128 | Both | `09de813fb1bacaf82d6a6f5cf7fed5494cfd50abc2f95daf2abc69a6ce296f59` |
| 2,877 | Float32 | `3932cb4fa9ea8cb21bf2f4abe9c74691766458a3f46e8a785c5d92f172912d56` |
| 2,877 | Int8 | `b3a689ed62b15863519dccea1c44d2b70c4ba6b8d4e41d03e22146e10a8aad31` |

## Compare two layouts

* **Rows:** the existing `SparseCosineIndex` expands one query and
  reads the coordinates of **eligible** product rows.
* **Postings:** convert that index once, releasing its row storage.
  Group the same weights or codes by feature with sorted original
  product IDs. Start fresh sums on every query. Walk the lists of its
  nonzero coordinates in order, even when some products are ineligible.
  Only the supplied IDs compete for the top 50, including untouched
  products. No cached profiles beyond the shared input matrix, partial
  sums across queries, approximate thresholds or post-filtered ranks.

Both paths must return `min(50, eligible)` results with smaller IDs
first on ties. Use the [same precision rules](csr-cosine-protocol.md#compare-two-complete-serving-paths)
including ordered f64 products and sums, Int8 rounding per row, integer
dots, full lengths, division and clamping. Require every ID and score
bit on both catalogs and both precisions. Test signed inputs separately:
negative scores, disjoint rows with either sign of zero, exact
cancellation, tiny and extreme values, ties and rounding boundaries.
Check empty eligibility, malformed requests, session reuse, explanations,
streaming, cancellation and exact and one-byte-short memory budgets.

On a 64-bit host store one 8-byte offset per feature plus a sentinel,
4-byte IDs, separate 4-byte weights or 1-byte codes, 8-byte lengths and
one 4-byte sign/length record per Float32 product. Both indexes discard
rounded zeros. One caller keeps the eligible-ID buffer, 50 heap and
result slots and either the expanded query or one sum per product
(f64 or i32). Keep the shared active list separate from caller space.
Use a 64 MiB logical limit per matrix, converted index and session.

| Products · precision | Index bytes, Rows → Postings | Profile bytes | Caller bytes, Rows → Postings |
| --- | ---: | ---: | ---: |
| 128 · Float32 | 6,704 → 8,056 | 916,512 | 3,940 → 4,032 |
| 128 · Int8 | 4,380 → 5,801 | 916,512 | 3,241 → 3,520 |
| 2,877 · Float32 | 148,152 → 151,108 | 2,924,640 | 21,640 → 37,424 |
| 2,877 · Int8 | 97,096 → 101,308 | 2,924,640 | 16,216 → 25,916 |

Use eight separate [calibrated allocation probes](native/allocations.rs).
Check all answer fingerprints before and after counting a complete
pass. Require zero allocations, reallocations and frees after setup
and unchanged caller capacities. Outside the counters and timing,
check the overlap counts and digests with all eligible results and
check posting visits against the encoded index.

## Clocks and decision

Follow the [hosted collection rules](retail-collection.md) on a new
Ubuntu 24.04 runner with Rust 1.100.1, locked release inference build
and one CPU caller. Time **both** layouts afresh. Use 128 then 2,877
products, Float32 then Int8, four passes on 128 and one on 2,877.
Use throughput then latency processes, each clock with one excluded
warm-up pair and six alternating measured pairs starting with Rows.
Save every [guard](story-filter-isolation.md) attempt and the first
complete valid schedule (16 warm-up and 96 measured processes).
Stop and document errors before any retry.

Report load and profile preparation separately from index and caller
setup (including conversion), then first call. Verify one full pass
before timing. Include query and history access, eligible-ID merge,
validation, clearing, scoring, selection and consumption with `black_box`.
Check total result counts. Report warm ns/shopper ↓, shoppers/s ↑,
process wall time ↓ and peak RSS through exit in bytes and MiB ↓ from
throughput processes. Use nearest-rank p50/p95/p99 ↓ per latency process.
Report medians by side and median paired Postings minus Rows changes.
Use the Rows median for percentages. Flag paired warm or p99 increases
over 5% and peak increases over 1 MiB. Keep missing peaks and flags null.

Primary: **2,877 products, Float32**. Require all correctness and heap
checks. Call a workload faster only if at least five warm pairs improve,
the paired warm reduction reaches 10%, paired p99 increases at most 5%
and all peaks are present with paired increase at most 1 MiB. Recommend
Postings for the primary workload only if faster with at most 16 KiB
extra per caller and at most 10% extra index storage. Report every
workload. Keep Rows the default, including for very short candidate lists.
