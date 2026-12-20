# Does visiting only shared products reduce request time?

Freeze before measuring. Reuse the [complete two event replays](PROTOCOL.md).
Baseline `7ed8b30` clears and ranks a full scratch array. Candidate: for
positive-only, whole-catalog Float32 inverted searches, use three passes over
the postings when both feature count and total posting visits are at most
1/16 of the catalog (at least 256 products). Clear only those slots, sum
in feature order, drain each product once. Compare ties by original ID.
Keep the ordinary scan in all other cases.

Require identical returned IDs in order for **every** request, matching
stored quality and the same logical index, output and session budgets.
Check cancellation, equal scores at the boundary, unknown inputs, retries
and switching modes separately. Use the same worker, release profile and
one thread. Run three fresh process pairs per dataset, alternating which
binary starts first. Exclude popularity-only requests from the primary
clock. Keep the first valid series; publish each p50/p95/p99, total known
request time and lifetime peak RSS. Keep the change only if total known
time and p50 improve in at least two pairs on **each** dataset, with no
increase in median p95. Descriptive shared-host results only.
