# Read a purchase CSV

Eight receipts arrive out of order. Two record the same purchase.
How many rows should you allow, and how many days did shopper 7 buy
a bag?

<img class="tr-cover" src="assets/purchase-csv.webp" width="1200" height="400" alt="A wren carries a receipt. Tickets picturing bags and teapots flutter into two rows of a teal card file.">

## Try eight receipts

Run this in the repository root. The example needs only
[`events.csv`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/tickets/events.csv)
and the catalog width. Product **0** is a teapot, **1** a bag and **2**
has no purchases.

```sh
{{#include ../design/start.txt:tickets}}
```

```csv
row,shopper,item,days
0,7,0,1.0
0,7,1,2.0
```

**Two days:** day 2 and day 4. Shopper 7 buys the bag again on day 6,
after the cutoff. The importer must still accept **all eight** records.

<div class="tr-response" data-purchase-tickets data-review-view hidden role="group" aria-label="Trace the eight receipts through the input limit and purchase cutoff">
<template><!--
{{#include ../examples/tickets/events.csv}}
--></template>
</div>

* Keep **Shopper 7** and **Before day 5**. Receipts 3 and 4 both say
  day 2. Only one counts. Change the date to day 7 to include receipt 7.
* Choose **One short**. Import fails on record 8, even though it’s
  for another shopper. A partial file could silently change the answers.
* Choose **All eight**, then **Shopper 8**. The last receipt is the
  earliest purchase. Shopper 9 has no purchases and gets `0,9,,`.
* Choose **All earlier buyers**. Move from day 2 to day 5. Which
  shopper moves from row 0 to row 1? Compare the counts with
  [the next three days](#export-every-earlier-buyer).

Here’s the entire input. Notice that `day` is the third column and a
note contains a comma. The example reads the columns **by name**, even
when you omit `--max-events`.

```csv
{{#include ../examples/tickets/events.csv}}
```

## Export every earlier buyer

```sh
cargo run --quiet --locked --no-default-features --example history -- \
  --data examples/tickets --products 3 --counts-before 5 --all-shoppers
```

```csv
row,shopper,item,days
0,7,0,1.0
0,7,1,2.0
1,8,0,1.0
```

**Shopper 8** was the only buyer before day 2. By day 5, shopper 7
has joined and sorts first. Use the shopper ID to compare dates.
`--all-shoppers` needs at least one earlier buyer. Use `--shopper 9`
instead to request an empty row explicitly.

On a 64-bit host, add `--max-bytes 64`: two IDs, three row offsets
and three stored counts take eight bytes each. Try 63. The command
returns an error before writing any CSV.

To evaluate recommendations, use the same IDs for the next three days:

```rust,ignore
use std::path::Path;
use tabrivet::baskets::PurchaseHistory;

let history = PurchaseHistory::from_csv(Path::new("examples/tickets/events.csv"), 3, 8)?;
let w = history.window(5..8, 112)?;
assert_eq!(w.shoppers, [7, 8]);
assert_eq!(w.history.row(0)?, [(0, 1.), (1, 2.)]);
assert_eq!(w.labels.row(0)?, [(1, 1.)]);           // bag on day 6
assert_eq!(w.labels.row(1)?, [(0, 1.), (1, 1.)]); // pot on day 5, bag on day 7
```

The labels add three more offsets and three purchases: **112 bytes**
in all. At day 2, shopper 8 buys nothing in `[2, 5)`. Their empty
label row still takes an offset. [Try the same split on 128 products](retail.md#export-a-purchase-window).

## Read your own file

```rust,ignore
use std::path::Path;
use tabrivet::baskets::PurchaseHistory;

let path = Path::new("examples/tickets/events.csv");
let history = PurchaseHistory::from_csv(path, 3, 8)?;
let mut reader = history.history_session(36)?;
assert_eq!(reader.row(5, 7), [(0, 1.), (1, 2.)]);
assert_eq!(history.purchased_items(4..6)?, [0, 1]);
```

Use a UTF-8 file with a header. Keep `day` (`u32`), `shopper` (`u64`)
and `item` (a zero-based product ID) in any order. Extra columns are
fine. The reader trims values and headers. Give every column a unique,
nonempty name without control characters. Check the row number in an
error: it counts CSV records starting at 1 after the header. Quoted
fields can contain line breaks. The decoder checks quoting, UTF-8 and
row width even in unused columns. It allows 4,096 fields and a 1 MiB
decoded record. A header alone makes an empty index.

Use the same day numbering for purchases and cutoffs. Each distinct
purchase takes four bytes when every day fits in 20 bits. A single
day of **1,048,576** or more switches the entire index to eight bytes
per purchase. `history.storage_bytes()` includes the shopper directory
and distinct purchases, excluding unused capacity.

| Limit | What it covers |
| --- | --- |
| `--products 3` | Full width, including unsold items. Use 2–4,096 with `--counts-before`. Omit to read `catalog.csv`. |
| `--max-events 8` | All input records, including duplicates, later days and other shoppers. |
| `--counts-before 5` | Only days strictly less than 5 appear in the answer. |
| `--session-bytes 36` | One [reusable caller](retail.md#borrow-one-history-row-at-a-time): 12 bytes per product. |
| `--max-bytes 32` | Instead of a session, keep [one CSR matrix](retail.md#look-up-one-shopper). Two offsets and two pairs fit in 32 bytes on a 64-bit host. |

Use `--data your/folder` with `history` and keep the filename `events.csv`.
`history`, `live_shoppers`, `related` and `graph_sweep` all stream named
columns. `--max-events` lowers the default limit of 4,294,967,295 records.
The Rust `from_csv` method takes a file path and an explicit limit.

## Append events from another source

For an API feed or database cursor, push the three numbers directly.
This example uses the first four receipts in the file.

```rust,ignore
use tabrivet::baskets::PurchaseHistoryBuilder;

let mut input = PurchaseHistoryBuilder::new(3, 4)?;
for (day, shopper, item) in [(4, 7, 1), (5, 8, 0), (2, 7, 1), (2, 7, 1)] {
    input.push(day, shopper, item)?;
}
assert_eq!(input.events(), 4);
let history = input.finish()?;
let mut caller = history.history_session(36)?;
assert_eq!(caller.row(5, 7), [(1, 2.)]);
```

`push` checks the item and the remaining slots before accepting a
record. A failed push leaves earlier events intact. `finish` consumes
the builder and sorts and deduplicates each shopper’s purchases.
If you already have an owned vector in memory, you can pass it straight
to [`PurchaseHistory::new`](retail.md#work-from-events-alone).

### Add features later

Keep the event index and attach product rows in ID order to get a
`PurchaseLog`. Use features known at the earliest cutoff.

```rust,ignore
use tabrivet::features::Tfidf;

let names = ["gold teapot", "spotted bag", "blue scarf"];
let items = Tfidf::fit(names, 100)?.transform(names)?;
let log = history.with_sparse_items(items)?;
let (past, labels) = log.window(5..8)?;
```

For a dense embedding matrix, use `history.with_dense_items(items)?`.
Both calls move the index into the log and normalize the vectors once.
`log.into_purchases()` lets you replace the catalog without reading the
file again. Keep the same product IDs and width.

Try the larger bundled extract with [three prediction windows](retail.md#follow-one-shopper-across-windows)
or [live recommendations](live-profiles.md#reserve-space-once):

```sh
cargo run --quiet --locked --no-default-features --example history -- --max-events 79150 --shopper 0
cargo run --quiet --locked --no-default-features --example live_shoppers -- --max-events 79150 --inverted
```

## What does one import allocate?

On the file with **302,614 records**, streaming requested **45.86%
fewer bytes** during import. The finished index kept **4.67% fewer
bytes**. On the 79,150-record file those reductions were 7.78% and
0.50%. The counts and recommendations matched.

<div class="tr-figures">
<img src="assets/benchmark-history-csv-allocated.svg" loading="lazy" alt="Allocated MiB ↓ for Collect and Stream: 3.404 and 3.139 on 128 products; 13.321 and 7.212 on 2,877 products.">
<img src="assets/benchmark-history-csv-retained.svg" loading="lazy" alt="Retained KiB ↓ for Collect and Stream: 373.18 and 371.32 on 128 products; 1,310.09 and 1,248.91 on 2,877 products.">
</div>

* **Collect** reads every event into a vector before building the index.
  Each triple takes 24 bytes on this host.
* **Stream** decodes one record at a time. It keeps a 12-byte entry
  per event: day, product and a link to the same shopper’s previous
  receipt. A separate table holds the newest link per shopper. Even
  a very large shopper ID needs just one slot in that table.

Both methods read the file once. Both need memory proportional to the
input. The row limit is checked as records arrive, so setting it to a
million doesn’t reserve space for a million purchases.

{{#include ../design/history-csv.md}}

Heap requests count allocations and reallocations together. Allocated
bytes include temporary work and positive growth. Retained bytes count
the index including spare capacity. These figures measure neither peak
process RAM nor speed. The [in-memory comparison](retail.md#how-much-memory-does-the-index-keep)
starts after decoding and answers a different question.

[Data, protocol and reproduction commands](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/retail-runner.md#measure-a-complete-purchase-import)
· [Rust builder](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/src/baskets/purchases/builder.rs)
