# Do purchase counts need a product matrix?

17 December 2026. Plan before implementing the event-only index.
[`history --counts-before`](../examples/history.rs) currently fits TF-IDF
just to learn the number of products. [`live_shoppers`](../examples/live_shoppers.rs)
already has a projection matrix but copies it into a `PurchaseLog`.
Compare the cost of constructing the **history index** in these two
cases with using the number of products and the events alone. Keep the
full log for snapshots, labels, popularity, related products and ranking.

## Frozen inputs and answers

Use the [UCI Online Retail extracts](decay-protocol.md#data-and-clock)
by D. Chen ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Check the four input hashes and 12 requests in the
[history anchors](selected-history-anchors.json), SHA-256
`e175ab4dea7309ce15d847271b3686a6c2f5ab268b950d240864409002102fca`.
Use all events in file order. For each index check **both** the owned
matrix and the borrowed rows against each [frozen count digest](selected-history-protocol.md#freeze-the-rows)
at days 121 and 304. Include duplicate, missing and future-only IDs.
Verify sorted unique recently purchased IDs against the raw events for
the seven days preceding each cutoff. Keep the 64 MiB CSR limit and
12 caller bytes per product.

At day 304 compare the old and new `live_shoppers` CSVs for all earlier
shoppers, Float32 and Int8, at 50 places. Check the ordered IDs and
score bits against the [four reference digests](csr-cosine-protocol.md#freeze-the-answers-before-changing-storage).
Apply the same checks to the new inverted option. Keep the profile
matrix at the original precision for every layout.

## One allocation probe per catalog

Use a locked release inference build on a 64-bit host, one caller and
`RAYON_NUM_THREADS=1`. Run 128 then 2,877 products. Inside each process,
read the names and events first, prepare one original TF-IDF matrix
(16,384-term limit) and calibrate `stats_alloc` with quiet and known
allocating controls. Keep the raw inputs alive throughout. Measure
each constructor once, in this order:

1. **Fit**: fit and transform the names again inside the counter, drop
   the encoder and move the matrix into `PurchaseLog::from_sparse`.
2. **Clone**: clone the original matrix inside the counter and move
   the copy into `PurchaseLog::from_sparse`.
3. **Events**: give `PurchaseHistory::new` the product count alone
   alongside the events.

All constructors take `events.iter().copied()` so the input vector
is charged once inside each measurement. This includes temporary work
that a caller transferring an existing vector could avoid. Capture
allocations, growth, frees and requested bytes through construction.
**Retained heap bytes ↓** are allocated minus released bytes before
dropping the index, including spare capacity. Check balance after drop
in a separate measurement of that drop. Do verification and reporting
outside the counters. Distinguish logical storage from retained capacity.

| Products | Shopper IDs | Distinct events | Logical event bytes | Logical product bytes |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 3,977 | 79,150 | 380,232 | 5,680 |
| 2,877 | 4,277 | 302,614 | 1,278,888 | 125,136 |

Each shopper uses a `u64` ID and a `usize` end offset, each event a
packed `u32`. A CSR product matrix stores `products + 1` offsets and
581 or 12,764 eight-byte cells. The primary comparison is **Clone vs
Events on 2,877 products**. Recommend Events for counts if all answers
match, retained heap falls by at least the logical product bytes and
neither requested bytes nor allocations plus growth increase. Report
both baselines and both catalogs. Keep the first valid records. These
are allocator measurements, not process peak RAM or latency claims.
