# From a purchase CSV to a count index

17 December 2026. Plan at `9573b81`, before implementing the streaming
builder. The [constructor comparison](event-history-protocol.md)
started with events already in memory. A CSV import still builds a
vector of `(u32, u64, usize)` triples. Compare two single-pass ways
to get from a **file path** to a `PurchaseHistory`. No catalog features,
prediction, filtering or truncation during the import.

## Match the file and the results

Use the complete [Online Retail extracts](decay-protocol.md#data-and-clock)
from D. Chen, [UCI](https://doi.org/10.24432/C5BW33), CC BY 4.0.
Use the [history anchors](selected-history-anchors.json), SHA-256
`e175ab4dea7309ce15d847271b3686a6c2f5ab268b950d240864409002102fca`.
Check both CSV hashes per extract. Read `events.csv` in file order.

| Products | File bytes | Events | Shoppers | Logical index bytes |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 889,451 | 79,150 | 3,977 | 380,232 |
| 2,877 | 3,857,600 | 302,614 | 4,277 | 1,278,888 |

* **Collect** uses the `history --products` path at `9573b81`:
  `csv::Reader::from_path`, deserialize and collect into the owned
  vector, drop the reader and transfer that vector to `PurchaseHistory::new`.
* **Stream** reads named columns with the SDK's strict CSV decoder and
  pushes events one at a time. Set an input limit of **1,000,000** raw
  events for both files. The builder may stage compact purchase data
  and a shopper directory. Do not pre-size from the known row counts
  or assume dense shopper IDs.

Both must return the [12 ordered count digests](selected-history-protocol.md#freeze-the-rows)
from owned and borrowed rows, plus identical sorted active IDs for the
seven days before 121 and 304. Check the latter against raw events.
Require identical logical bytes and no change to caller budgets.
Separately compare live CSVs with `9573b81` and all four [reference
digests](native/csr_cosine/design.rs) for day 304, all earlier shoppers,
top 50, both precisions and both layouts. Exercise the exact input limit
and one row short, repeated events, gaps in shopper IDs, wide days,
malformed records, reordered columns and empty logs.

## Count each import once

Use a locked release inference build, one 64-bit CPU caller,
`RAYON_NUM_THREADS=1` and one process per file, 128 then 2,877 products.
Prepare the independent reference, path and width before calibration.
Keep the same inputs alive throughout. Use the [quiet and allocating
controls](native/allocations.rs) and run Collect then Stream. Start
each `stats_alloc` counter before opening the file. Include all reader
and index setup and temporary drops. Stop with the finished index live.
Validate answers outside the counter and check the remaining bytes and
allocations balance against an isolated drop. Keep the first valid
records regardless of outcome.

Primary: **total allocated bytes ↓ on 2,877 products**, including
positive growth. Recommend Stream for reducing allocation volume if
all answers agree, primary bytes fall at least **25%**, bundled bytes
do not increase, and retained heap (allocated minus freed) does not
increase on either file. Report heap requests (allocations plus growth)
separately; flag increases above 25%. This comparison includes two
different readers. It cannot attribute changes to one component, infer
peak RSS or measure speed.
