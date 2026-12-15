# Can one log serve several purchase windows more cheaply?

16 December 2026 (Sydney), at `12d8c07`. Plan before changing `PurchaseLog`.

Today we sort and deduplicate events by day at construction. Each snapshot
then copies the prefix and sorts it by shopper, item and day. Test avoiding
repeated sorting and reducing storage for events, ages and future labels.
Count setup costs even if work moves from a snapshot into the constructor.
This is a preparation benchmark. It does not measure training or index search.

## Inputs and outputs

Use the two frozen [UCI Online Retail extracts](decay-protocol.md#data-and-clock)
and their four CSV hashes, CC BY 4.0. Preserve file order except for the
explicit sorted-input check. Use `examples/retail/mod.rs` and the same
TF-IDF catalog as [the hybrid comparison](hybrid-age-protocol.md).
Pass the owned event vector into `PurchaseLog::from_sparse`. Do not
shrink its capacity or collect a second copy for measurement.

| Products | Input rows | Before day 121 | Before 182 | Before 243 | Before 304 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,877 | 302,614 | 91,195 | 136,171 | 178,243 | 227,050 |
| 128 | 79,150 | 24,286 | 36,172 | 47,448 | 61,152 |

Run each of these five jobs separately with counts and with 60-day
decay, for each catalog. Use one log per process. Start each window
from that immutable log and release its results before the next window.
The first four jobs supply the full event file, including later events.

| Job | Cutoff days | Labels | Purpose |
| --- | --- | --- | --- |
| Rolling | 121, 182, 243, 304 | Next 61 days each | Reuse one log |
| Early | 121 | Next 61 days | Most events are in the future |
| Ordered | 121 | Next 61 days | Input already sorted by day, shopper, item |
| Late | 304 | Next 61 days | One evaluation window |
| Serving | 304 | None | Retain only earlier events before construction |

Use `before` or `before_with_decay` (64 MiB extra CSR budget), then
`labels_until` where applicable. Require identical non-timing output
in every process, including warm-ups. Check shopper counts, CSR sizes,
history and decay score bits, and full shopper–history–label digests
against the All windows of the [earlier lock](results/native-hybrid-age-lock.json)
and [final report](results/native-hybrid-age.json). Include ordered shopper
IDs and gaps since last purchase in a separate digest. Serving must match
Late on every field that does not require labels. Verify the original
`window` API separately, including duplicate dates and empty label rows.

## Measurements and decision

Build a common worker before changing the library. Save it separately.
Build both revisions with Rust 1.100.1 and `cargo build --locked
--release --no-default-features --example history_speed`. Record hashes
for the plan, worker source, binaries, reference files and inputs. Run on
the same machine with one CPU caller, one process at a time. For each job
exclude one warm-up per build, then run six fresh-process pairs alternating
control first and candidate first. Keep all 280 records.

- Report the time to construct the log and the summed times to create
  snapshots and labels. **Preparation** sums these stages, excluding
  parsing, TF-IDF, input ordering or truncation, checksums and teardown.
- Report wall time and peak process RSS through exit, including those
  extra steps. Keep peaks in bytes and report MiB (1,048,576 bytes);
  leave unavailable counters null. Show medians, paired changes within
  each round (candidate minus control) and counts of lower measurements.
  Do not add stage medians to estimate the median total.
- Primary: **Rolling, 2,877 products, counts**. Require lower paired
  median preparation time with at least five wins, and lower paired
  median peak RSS. Investigate any paired median preparation or wall
  increase above both 5% of its control median and 0.5 ms, or a paired
  peak increase above 1 MiB. Report follow-ups separately.

Before adopting a change, independently check out-of-order input, extreme
IDs and days, rejection before any narrowing cast, missing buyers, same-log
labels, exact CSR limits, zero affinity and callback order. Compare exported
ranking features, including item ages and recent buyer counts. Require
exact agreement on the four hybrid queries in the earlier windows.
