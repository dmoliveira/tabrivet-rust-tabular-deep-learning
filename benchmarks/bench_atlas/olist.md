# Olist · can we flag late orders at purchase?

Exploratory follow-up to the [one-seed screen](scale.md). The known
validation split has only **34 late arrivals among 8,271 orders**, compared
with **510 among 9,695** in test. Original test average precision (AP)
was 0.04624 for TabRivet and 0.07303 for XGBoost. Specify the audit and
both new recipes before counting missed outcomes or training. Retain all
results. No test-based selection or new claim about an unseen period.

## Check the cutoff

Verify the pinned archive and reconstruct all 99,441 purchase ordinals.
Use the original 80% and 90% purchase timestamps, keeping ties together.
The question is conditional on eventual delivery with an observed date:
**strictly after the promised calendar day** counts as late. Do not
assign on-time labels to cancellations or missing outcomes.

Within each purchase window separately, count eventual deliveries and
late cases. Split these into arrivals visible strictly before the next
boundary and arrivals excluded by the original embargo. Among exclusions,
count orders whose promised day had already ended at the boundary.
Show both the recorded and eventual prevalence for the same windows.
The retrospective counts are diagnostics only. They must never provide
future labels to a fit, history or checkpoint choice.

## Fixed comparisons

Keep the original fit, validation and test rows, order, labels and
embargo byte-for-byte. Do not use raw IDs as model inputs.

1. **Original.** Retain all seed-42 fits, predictions and costs from
   the original screen. Verify their hashes. Complete seeds 7 and 123
   for TabRivet and XGBoost with the identical original encoding.
2. **Route.** At purchase, use customer state and the first item's seller
   state (lowest order item number), purchase weekday and hour, promised
   calendar days and weekdays in the interval from purchase date inclusive
   to promise date exclusive (no holidays). Use log(1 + x) for item count,
   total price, total freight and distinct sellers. Include freight as a
   fraction of total price plus freight (zero if both zero), fraction of
   items shipped within the same state and fraction sharing the first two
   of five postal digits. Drop month and day of month. Treat the seller
   directory and address prefixes as static. Exclude shipping deadlines,
   approval, status, dispatch, reviews and payments from features.
3. **Prior deliveries.** Add three histories: first seller, first seller
   state to customer state, and the first three customer postal digits.
   At each purchase, query deliveries **strictly earlier** than purchase.
   Observe only fit deliveries at their recorded arrival time. Freeze
   state before validation. Values are elapsed calendar days from the
   original purchase to arrival. For each key include log(1 + count),
   mean duration, and promised days minus mean duration. Unknown keys
   have count zero and missing mean and difference. Never insert an
   outcome at purchase. Bound each Rust `PriorEvents` map at 100,000
   keys. Check every count and mean against independent sorted lookups.

Use the [same CPU schedules](../bench-atlas-protocol.md), first minimum
validation log loss, one thread, width 64, 12 epochs and up to 200
XGBoost 3.4.1 rounds. Use the fit-only TabRivet encoding for all engines,
including a deterministic scikit-learn 1.8.0 ridge control per recipe.
Keep the saved-model Rust and XGBoost 3.2.0/3.4.1 replay checks.

## Decision and cost

Primary: test AP ↑ (group equal scores), mean, population SD and seeds
42, 7, 123. Compare Route to Original and Prior deliveries to Route.
Credit an improvement only if mean AP rises and at least two native
seeds improve. For each new recipe also compare against Original and
its own matched trees. Closing the gap requires higher mean and at
least two seed wins over matched trees. Report ROC-AUC, accuracy, log
loss when probabilistic, and late arrivals caught among the highest
scoring 1% (floor, ties by test order). Include the prevalence baseline.

Report median fit wall and trainer peak RSS. Measure the history worker
separately. On both new recipes use the [paired serving procedure](ieee.md#metrics-and-decision):
optimized Rust and in-place XGBoost 3.4.1 on the first 64 encoded test
rows, four alternating pairs per seed. Check prediction identities,
then report medians across processes per seed, then across seeds for
single-row and batch p95 and peak RSS. Exclude feature creation, file
parsing and network I/O from request times. Do not compare clocks from
the original screen with these paired measurements.
