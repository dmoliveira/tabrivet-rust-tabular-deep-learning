# Olist · which labels mattered?

The [four-week comparison](olist-wait-scores.md) changed both purchase
dates and label availability. Isolate the second change on the **same
purchase cohorts**. Freeze this exploratory follow-up before refitting.
The test period and the results with both waits are already known.

## Hold purchases fixed

Use the [four-week purchase windows and exclusions](olist-wait.md).
Drop purchases in both gaps in every cell, even if already delivered.
Only vary the **arrival** cutoff, always exclusive. No arrival cutoff
applies to the same 9,695 test orders.

| Labels | Fit before | Validation before |
|---|---|---|
| At close | 2018-03-29 18:04:31 | 2018-06-20 10:33:46 |
| Fit only | 2018-04-26 18:04:31 | 2018-06-20 10:33:46 |
| Validation only | 2018-03-29 18:04:31 | 2018-07-18 10:33:46 |
| Both | 2018-04-26 18:04:31 | 2018-07-18 10:33:46 |

Reuse Both from [the first run](olist-wait.json). For each other cell,
run Original and Route with the [same settings](olist-wait.md#paired-decision):
three TabRivet and three XGBoost 3.4.1 seeds each, one ridge control.
Retain all 42 new fits, failures and regressions. No recipe changes.
Use minimum validation log loss, earliest on ties. Never choose a cell
or checkpoint by test results.

Check Rust `audit-labels` against independent arrival comparisons on
the same 87,955 non-gap purchases. Verify identical ordered test IDs,
labels and raw features. Varying only validation must preserve the
fit CSV, fit-only representation, encoded test and ridge predictions.
Check whether the same selected epoch or round gives the same test
scores, and replay saved models across both Rust and XGBoost versions.

## Read each pair

For each recipe and stochastic engine, subtract the earlier cutoff's
test AP from the later cutoff's AP at the same seed (42 / 7 / 123).
Report both fit effects, both validation effects and Both minus At close.
A gain requires a positive mean and at least two seed wins. A consistent
effect requires a gain under **both** settings of the other cutoff.
Changing fit availability also changes row count, preprocessing, shuffle
and update budget. Changing validation availability can change early
stopping and the selected checkpoint, but supplies no training examples.

Report tied-score AP, ROC-AUC, accuracy, probability log loss, hits in the
top 96 (ties by test order), selected checkpoints, median fit wall and
peak process RSS. The question is about quality and checkpoint choice.
Use [the paired serving study](olist-wait-scores.md#paired-serving) for
Both. Do not infer deployment speed from the control workers.
