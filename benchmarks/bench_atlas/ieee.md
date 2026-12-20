# IEEE-CIS · do earlier transactions help?

20 December 2026. Exploratory follow-up to the [one-seed screen](scale.md),
specified after seeing that test and before the new fits. The original
TabRivet network scored 0.84669 ROC-AUC against 0.88695 for XGBoost.
Can the same network use transaction history to narrow that gap?
Keep all three recipes, including regressions. No tuning or selection
between recipes. No claim about an unseen competition test.

## Fixed comparisons

Use the pinned labelled training archive, the same one-to-one left join,
54 original inputs and all 590,540 rows. Keep the original chronological
boundaries at seconds 10,117,687 and 12,192,900. Check ordered IDs, labels
and class counts for 401,567 fit / 70,865 validation / 118,108 test rows.
Construct histories **before** permuting fit rows. Leave validation and
test in source order. Learn normalizers and category levels on fit only.

* **Original.** Reuse all three saved seed-42 results, including the
  single ridge control. Complete the native and tree schedules with
  seeds 7 and 123. Require the published CSV and encoded input hashes.
* **Current row.** Replace elapsed time with sine and cosine pairs for
  daily and weekly phase (86,400 and 604,800 seconds). Add fractional
  amount and an integer-amount flag, computed at the nearest thousandth.
  Replace amount, distances, C1–14 and D1–15 by signed log(1 + absolute
  value), preserving missingness. Keep all other original inputs.
* **With history.** Use Current row plus four histories: `card1`,
  `(card1, addr1)`, that pair plus amount in thousandths, and the pair
  plus `floor(TransactionDT / 86400) − round(D1)`. Use the raw fields
  and nearest-even rounding. Use a separate missing-address bucket per
  card code. Skip the last key when D1 is absent. These are recurring
  patterns, **not** known customer or account IDs.

For each key use log(1 + count), log(1 + seconds since last event) and
log(1 + mean amount) minus log(1 + current amount). Omit the redundant
mean contrast for the amount key. A new or skipped key has count zero,
missing gap and missing contrast. All observations at the current
timestamp are invisible to one another. Advance the stream through
validation and test using only earlier **inputs**, never labels. This
models online arrivals, not prediction of a whole future period at once.
Use the Rust feature API, bounded at 600,000 keys per stream. Verify every
count, time gap and mean against independent grouped timestamp sums.
Reject mismatches, including on tied timestamps and at split boundaries.

## Metrics and decision

For each changed input set, fit TabRivet, XGBoost and ridge on the same
training-only encoded channels. Same [CPU recipes](../bench-atlas-protocol.md),
width 64, 12 epochs, at most 200 tree rounds, first minimum validation log
loss, one compute thread. Seeds 42, 7, 123 for both stochastic engines.
Use the original training workers, same model export checks on both Rust
revisions, and saved tree checks under XGBoost 3.2.0 and 3.4.1. No new
competition data, validation refit, seed selection or model averaging.

Primary: mean test ROC-AUC ↑, population SD and individual seeds.
Require higher native mean and at least two paired wins over Current row
to credit history. A narrower gap also requires a smaller mean tree
minus native AUC than on Original. Closing it requires beating the
**matched** history trees on mean AUC and at least two seeds. Report AP,
accuracy and log loss separately. Report recall in the highest-scoring
1% of test rows (floor, ties by test order) to expose the cost of a
limited review queue. The original seed-42 score files were compacted;
report queue recall only for the two changed input sets.

Record median training process wall and peak RSS, preparation time and
separate Rust history worker wall and peak RSS. Keep the original
serving and numerical checks. For both changed input sets additionally
compare the optimized Rust serving worker and in-place XGBoost 3.4.1
on the same first 64 encoded test rows. Four sequential pairs per seed,
native first on pairs 1 and 3. Same warm-ups, 512 single and 128 batch
calls and response checks as [the width study](compact.md). Take the
median of process p95s and peaks per seed, then the median across seeds.
This excludes parsing, updating histories, normalization and network I/O.
Do not infer speedups between separate studies.
