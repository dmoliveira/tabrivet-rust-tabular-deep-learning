# Do we need a catalog snapshot to evaluate a buyer graph?

17 December 2026. Plan at `f95197b`, before implementation. A product
graph needs the earlier shopper IDs, their purchase-day counts and, for
evaluation, later labels. Today [`PurchaseLog::window`](../src/baskets.rs)
also requires catalog vectors and prepares ages and popularity. Compare
the cost of **extracting the same owned outputs** from an existing index.
Keep reading the CSV, indexing, text fitting and graph work outside the
measurement. This extends the [index study](event-history-protocol.md).

## Freeze the rows

Use D. Chen’s [UCI Online Retail](https://doi.org/10.24432/C5BW33),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Check the four
CSV hashes in [the anchors](selected-history-anchors.json) and load all
79,150 or 302,614 events in file order. Use the two **All** cohorts
from [the graph comparison](buyer-bm25-protocol.md), on both dates:

| Products | Label days | Earlier shoppers | Count cells | Label cells | IDs + counts (bytes) | Labels (bytes) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 243..304 | 2,920 | 30,946 | 9,215 | 294,296 | 97,088 |
| 128 | 304..365 | 3,351 | 37,060 | 11,327 | 350,104 | 117,432 |
| 2,877 | 243..304 | 3,138 | 134,007 | 33,459 | 1,122,272 | 292,784 |
| 2,877 | 304..365 | 3,602 | 162,958 | 47,453 | 1,361,304 | 408,448 |

Day zero is 1 December 2010. Include exactly shoppers with a purchase
strictly before the cutoff, sorted by their original IDs. Count distinct
days per shopper and product. Labels are binary distinct products in
`[cutoff, end)`. Preserve empty label rows. Each CSR uses eight bytes
per cell and one `usize` per row plus a final offset. Each ID is a `u64`.

Require equality of every ID, count and label. Check history, labels and
the combined shopper-bound [window digest](../examples/retail/checksum.rs)
against the [August lock](results/native-buyer-bm25-lock.json) and
[October study](results/native-buyer-bm25.json). Also reconstruct the
windows independently from CSV. Exercise exact total output budgets and
one byte short, missing history, invalid intervals, duplicate events,
future-only shoppers, large IDs, unsold products and both day encodings.

```text
e175ab4dea7309ce15d847271b3686a6c2f5ab268b950d240864409002102fca  selected-history-anchors.json
62ebdb175cd7ef4b82192ef357c4af702ff16c6936c68154999a1627ddf572af  results/native-buyer-bm25-lock.json
0dd8322d047e3276bd7c3234ffe69ba73ba4368ee52c88c0793413e8ea7e1ef9  results/native-buyer-bm25.json
```

## Count allocations

Use a locked release inference build, one 64-bit caller and
`RAYON_NUM_THREADS=1`. Run 128 then 2,877 products in separate processes.
Prepare one sparse `PurchaseLog` per process with TF-IDF (16,384 terms).
Borrow its **same** event index for both paths. Run the [quiet and
allocating controls](native/allocations.rs) first. In table order, for
each date run **Counts** then **Window**. For each, measure once:

1. **Snapshot**: `log.before(cutoff)` or `log.window(cutoff..end)`.
   Call `into_history()` inside the counter to drop extra fields.
2. **Events**: construct the corresponding counts or labeled window
   from `log.purchases()` without a catalog or snapshot. Supply a single
   64 MiB logical limit covering IDs, counts and any labels together.

Stop each counter with only the requested outputs live. Verify outputs
outside the counter, then measure their drop separately. Require that
allocations equal frees and allocated bytes equal released bytes across
build and drop. Keep the first valid records. Report allocations,
reallocations, frees, cumulative allocated bytes including positive growth,
retained heap including spare capacity, and logical bytes separately.

Primary: **allocated bytes ↓ for Window, 2,877 products, day 304**.
Recommend Events for count-only workflows if all answers match, primary
allocation volume falls by at least **20%**, and allocated bytes, heap
requests (allocations plus reallocations) and retained heap do not
increase on any pair. Report failures. This tests allocation volume,
not process peak RAM or response time. Full snapshots still provide
ages, popularity, catalog features and reranking.
