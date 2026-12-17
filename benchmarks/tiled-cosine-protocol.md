# Can a caller reuse a small page of product sums?

17 December 2026, `76c1ec3`, before implementation. An inverted index
normally needs a separate sum for every product **for each caller**.
Test a smaller workspace on the same index. This study measures retained
buffers, heap activity and work counts. No clock, process peak, purchase
labels or quality comparison.

## Fixed input and search rule

Use both complete [UCI Online Retail](https://doi.org/10.24432/C5BW33)
extracts (D. Chen, CC BY 4.0), the [four CSV hashes](selected-history-anchors.json)
and [frozen CSR inputs and answers](native/csr_cosine/design.rs).
Keep the pre-April TF-IDF catalog, day 304 normalized profiles in
ascending shopper order, and all products sold on days 297–303 minus
each shopper's earlier purchases. Use K = 50 and both precisions.

* **Whole:** use the ordinary [inverted session](inverted-cosine-protocol.md).
  Clear one sum per catalog product. Visit the complete lists of the
  encoded query features, then score the eligible IDs.
* **Tiled:** reserve **32** sums for 128 products and **512** for 2,877.
  Start each tile at the first remaining eligible ID `b`. Include all
  remaining IDs less than `b + width`. End at the last ID included.
  Clear that inclusive span, visiting only its portion of each list.
  Gaps inside the span may accumulate values but never enter selection.
  Visit eligible IDs in order and share one heap across all tiles.

Count tiles, sums cleared, encoded feature lists consulted (including
empty intersections), posting additions and additions at eligible IDs
over a full pass. Binary searches to find list boundaries are **not**
additions. Check work independently from the original CSVs. Expect extra
list lookups, especially with small tiles, even if additions decrease.

Before implementation, an independent CSV reconstruction gave these
Tiled targets. It checked every eligible ID's number of terms against
the complete lists, plus the earlier per-shopper overlap digests.

| Products · precision | Tiles | Sums cleared | List lookups | Additions | Eligible additions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 · either | 13,403 | 425,085 | 444,631 | 454,629 | 302,533 |
| 2,877 · Float32 | 21,612 | 10,261,213 | 2,171,862 | 11,031,134 | 5,870,910 |
| 2,877 · Int8 | 21,612 | 10,261,213 | 2,170,716 | 11,030,197 | 5,870,550 |

## Acceptance

Use a locked 64-bit inference release with `RAYON_NUM_THREADS=1`.
Run one process per catalog and precision: 128 then 2,877, Float32 then
Int8. In each, use the same inverted index for Whole then Tiled. Keep
the first valid records. Check complete ranked IDs and score bits,
including zero ties, and [positive prefixes](results/positive-cosine.jsonl)
before and after the counted pass. Measure ordinary full lists only.
Check the four corresponding live CSVs in both modes against the earlier
digests, outside the counters.

Use [allocator controls](native/allocations.rs). Measure the retained
requested bytes after reserving one session and the eligible-ID vector.
Require release on drop and **zero** heap events throughout one search
pass, including preparation of eligible IDs. Exclude the shared index,
input matrices, stack and allocator metadata. Count 40 bytes per heap
and result slot, 8 per active ID and 8 or 4 per sum.

| Products · precision | Active IDs | Caller bytes ↓ Whole → Tiled |
| --- | ---: | ---: |
| 128 · Float32 | 126 | 4,032 → 3,264 |
| 128 · Int8 | 126 | 3,520 → 3,136 |
| 2,877 · Float32 | 1,551 | 37,424 → 18,504 |
| 2,877 · Int8 | 1,551 | 25,916 → 16,456 |

Recommend Tiled **for a tight caller budget** only if all checks pass,
caller bytes drop by at least 50% on 2,877-product Float32 and no
workload adds caller or index bytes. Keep Whole as the default.
Separately test width one, zero and oversized widths, long gaps, empty
eligibility, both signs of zero, signed cancellation, Int8 rounding,
cross-tile ties, term explanations, callbacks, batch output limits,
and exact and one-byte-short caller budgets.
