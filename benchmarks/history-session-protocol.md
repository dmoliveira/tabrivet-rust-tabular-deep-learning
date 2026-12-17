# Can we borrow the next shopper’s counts?

17 December 2026 (Sydney), before implementing a reusable history
session. The [ordered history comparison](selected-history-protocol.md)
requests one **owned matrix per list**. Here one shopper ID arrives
at a time. The caller consumes the count row before asking for another.
Can it reuse a bounded workspace without allocating per lookup?

## Same rows, one request per ID

Use the same two complete Online Retail logs, sparse TF-IDF catalogs,
cutoffs, request order, empty rows, duplicate IDs and [12 frozen
digests](selected-history-anchors.json) as the ordered comparison.
The SHA-256 of the reference file is
`e175ab4dea7309ce15d847271b3686a6c2f5ab268b950d240864409002102fca`.
Use one log and one session per catalog, including across changes
of date. Do not cache individual results.

* **Owned:** request `history_for(cutoff, &[id], 64 << 20)` for each ID,
  read row zero and drop that one-row matrix.
* **Borrowed:** return a slice of sorted `(u32, f32)` product and
  purchase-day count pairs from the session. Unknown and future-only
  IDs return empty slices. Every event on the cutoff day is excluded.

Hash the rows in the [original byte format](selected-history-protocol.md#freeze-the-rows),
preserving list boundaries. Independent counts from the source CSVs:

| Products | Day | Single + Mixed + All lookups | Stored pairs | Longest row |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 121 | 1,987 | 19,130 | 84 |
| 128 | 304 | 3,360 | 37,215 | 117 |
| 2,877 | 121 | 2,141 | 77,864 | 688 |
| 2,877 | 304 | 3,611 | 163,598 | 1,208 |

## Allocation check

Use a locked release `--no-default-features` example, one process per
catalog, one caller and the [calibrated allocator](native/allocations.rs).
Prepare the log, lists and session before measuring. Require a quiet
traversal and a positive allocation, growth and free control. Check both
methods against every digest before the counted pass.

In the counted pass visit day 121 then 304, Single then Mixed then
All. For each list measure Owned then Borrowed separately. Pass each
row to `black_box`, consume its length and include dropping each owned
matrix. Verify the aggregate number of pairs and empty rows. Repeat
the digest checks after measurement in reverse **list** order, keeping
IDs in each list in the original order. Verify unchanged capacities.

Require **zero allocations, reallocations and frees** during all
11,099 borrowed lookups. For the owned control require at least one
allocation per ID, as many frees as allocations, and equal bytes
allocated and released. Report allocations plus reallocations as heap
requests and count positive growth in allocated bytes. Bound session
buffers to **12 bytes per product**: four for the count and eight for
one output pair, at most 49,152 bytes for 4,096 products. Test the
exact budget, one byte short, an empty log, all products present,
repeated and decreasing cutoffs, extreme IDs and packed and wide dates.
Report buffer sizes and heap events separately. No timing, process
peak or speed comparison is inferred from allocator probes.
