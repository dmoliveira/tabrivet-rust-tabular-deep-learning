# Additional full-table comparisons

This is a separate, lower-budget screen. One fit per engine per split (seed
42), same channels, workers, checkpoints, clocks, differential checks and
metric definitions as the [prepared study](../bench-atlas-protocol.md).
No selection across recipes. Cap the network at 6 epochs above 500,000
fit rows, 12 from 2,001 to 500,000, 80 below. XGBoost caps: 40 rounds
for Arxiv, 60 for CIFAR, Taxi and Rossmann, 200 otherwise. Report each
fold, not five independent ESC datasets. See [sensor inputs](sensors.md).

Use complete labelled tables only. Keep all blind rows sealed. Check
downloaded bytes and hashes, unique IDs, counts and partitions. Disclose
row exclusions. Random splits below use scikit-learn stratification 80/20,
then reserve 15% of training for selection. Time splits keep ties intact;
keep chronological order within holdouts. Permute fit rows with seed 42.

| Source and metric | Holdout / features |
| --- | --- |
| Home Credit AUC ↑ | Stratify applicants, application fields only. Remove ID, treat employment sentinel 365243 as missing. No history joins. |
| Santander AUC ↑ | Stratify rows, 200 continuous features, no ID or distribution features. |
| Porto Seguro Gini ↑ | Stratify rows, remove ID; −1 missing, one-hot `_cat`. Normalized binary Gini = 2 AUC − 1. |
| IEEE-CIS AUC ↑ | First 68% / next 12% / last 20% by transaction time. Amount, elapsed time, product, card, address, distance, C and D fields and a one-to-one left join of numeric identity fields and device type. |
| Rossmann RMSPE ↓ | Last six weeks for test, preceding six for validation. Fit all rows. Score relative errors only for positive sales. Use date, promotions, open status, holidays, static store type and assortment, and store ID split into two categorical base-32 digits. Exclude customers. |
| Olist AP ↑ | Boundaries at 80/90% of all purchase timestamps. Predict delivery after the promised **date** among delivered orders. Exclude unobserved outcomes and fit/validation deliveries not complete before their next boundary. Use calendar, promised days, customer state, item count, price and freight totals known at purchase. No delivery status, payment, review or past-order features. |
| NYC Yellow Taxi MAE ↓ | January 2024 pickups. Validate Jan 21–24, test Jan 25–31. Reject out-of-month, nonpositive and over-24-hour trips; embargo trips ending on or after the next boundary in fit and validation. Duration in seconds. Pickup calendar, vendor and pickup zone split into two categorical base-10 components only. |
| RelBench Amazon churn AUC ↑ | Additional comparison on the supplied train/val/test IDs. Same four history features as the [independent logistic control](../atlas_temporal/README.md). Strictly earlier reviews only, 91-day horizons, no future aggregates. |

Identifier components keep dense references within the worker's file limit;
they are a fixed representation, not learned target statistics. Report
feature coincidences separately from ID overlap. Use the licensed local
archives (Kaggle competitions, Olist and NYC TLC) following the source
terms linked from Bench Atlas. No raw rows, predictions or models in Git.
