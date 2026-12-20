# Olist · leave four weeks for outcomes

The [original validation window](olist-scores.md) hid 131 of 165 late
deliveries. Does adding a fixed observation period retain a larger share
of late labels? Does training and selecting that way improve test average
precision (AP)? Freeze this exploratory comparison before counting the
new windows or fitting. This is a known test period.

## One schedule

Use the [same archive and target](olist.md#check-the-cutoff). Let A and B
be the original 80% and 90% purchase cutoffs. Keep B and the exact outer
test. Choose W = 28 days (four whole weeks, preserving weekday and local
clock). Shift the validation purchases back W, preserving the duration.
Give **both** earlier cohorts a full W to accumulate outcomes.

| Cohort | Purchase start, inclusive | Purchase stop, exclusive | Arrival strictly before |
|---|---|---|---|
| Fit | First purchase | A − 2W · 2018-03-29 18:04:31 | A − W · 2018-04-26 18:04:31 |
| Validation | A − W · 2018-04-26 18:04:31 | B − W · 2018-06-20 10:33:46 | B · 2018-07-18 10:33:46 |
| Test | B · 2018-07-18 10:33:46 | End | No cutoff |

Drop purchases in either gap regardless of status or outcome. In each
cohort, count missing outcomes separately. For the **same** purchases
compare visible labels and visible late cases at purchase stop and after
the wait. Divide by eventual deliveries and eventual late cases respectively.
Verify the counts after waiting with Rust `audit-labels` on all non-gap
purchases. Waiting improves coverage if the share of late cases visible
rises in both fit and validation. Never use later outcomes to train or
select. Check exact test ordinals, targets and feature CSVs against the
published [Original and Route](olist.json) recipes.

## Paired decision

Run both recipes without histories. Preserve all other settings from
[Olist](olist.md#fixed-comparisons): a seed-42 fit-row permutation, fit-only
encoding shared by all three engines, seeds 42 / 7 / 123, width 64 up to
12 epochs, XGBoost 3.4.1 up to 200 rounds, earliest minimum validation
log loss and one scikit-learn 1.8.0 ridge control per recipe. Retain all
14 fits and first complete measurements, including regressions and failures.

Primary: test AP ↑ with complete tie groups. Compare each stochastic
engine with its published result on the same inputs, and TabRivet with
matched XGBoost and published Original XGBoost. A gain requires a higher
mean and at least two paired seed wins. Report both recipes regardless
of outcome. This compares entire schedules: fit size, season and recency
change too. Only the within-cohort coverage check isolates waiting.

Report AP by seed, mean and population SD, ROC-AUC, accuracy, log loss
for probabilities, selected checkpoints, hits in 96 reviews (descending
score, ties by test order), median fit wall and trainer peak RSS. Use the
[same serving pairs](olist.md#decision-and-cost) and verify saved models
across Rust revisions and both XGBoost runtimes. Compare latency and RAM
only within the new serving pairs. No tuning or model choice on test.
