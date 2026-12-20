# Do the remaining serving slowdowns follow the worker?

All 34 main splits in pass 003 have receipts. Seventeen warm p95
measurements crossed the [cost screen](README.md#cost-screen) in both
passes 002 and 003. [Bike Sharing](bike-serving.md) accounts for three.
These are the other 14. No follow-up request crossed the screen in
pass 002. Test each row separately, including the regressions already
examined with [just two workers](homes.md).

| Split | Engine | Rows | Original → 002 → 003 p95, µs |
|---|---|---:|---:|
| MovieLens | XGBoost | 1 | 18.833 → 30.958 → 69.500 |
| MovieLens | XGBoost | 64 | 291.125 → 518.084 → 697.000 |
| MovieLens | Ridge | 1 | 14.125 → 29.250 → 26.167 |
| Housing | XGBoost | 1 | 14.000 → 45.833 → 36.750 |
| Housing | XGBoost | 64 | 148.334 → 287.583 → 333.459 |
| Housing | Ridge | 1 | 13.708 → 40.166 → 119.583 |
| Housing | Ridge | 64 | 14.125 → 32.167 → 130.333 |
| Grouped Concrete | Ridge | 1 | 20.041 → 36.833 → 26.917 |
| Heating | Ridge | 1 | 19.708 → 52.125 → 28.917 |
| Cooling | Ridge | 64 | 20.584 → 47.125 → 69.167 |
| Ames | XGBoost | 64 | 309.083 → 450.042 → 554.666 |
| ECG5000 | XGBoost | 1 | 27.166 → 40.292 → 55.167 |
| ECG5000 | Ridge | 1 | 23.166 → 30.500 → 43.542 |
| ECG5000 | Ridge | 64 | 31.625 → 62.000 → 46.250 |

## Decision before measurement

* Use the [Bike workers, order and decision rule](bike-serving.md)
  unchanged. Compare each retained pass build with the original using
  XGBoost 3.4.1 or scikit-learn 1.8.0. Show 002 → 003 separately. The
  latter two use byte-identical Python scripts and identical tree serving
  source. A difference in that comparison cannot identify a code change.
* Use the original saved models in table order, once per distinct
  split and engine, with XGBoost seeds 42, 7 and 123 in that order.
  Check model, full score and probe hashes against the [study](../results.json).
  For MovieLens verify the CSR row pointers, column IDs and values. Pass
  the same sparse rows to both engines. Use dense probes elsewhere.
  Confirm the original probe-vs-full tolerance and class decisions.
  The sorted compact JSON mapping `split-engine[-seed]` to served SHA-256
  has digest `5061784588c43ea10c0122009bc09882a67ef6aa30008a4fa6a4c022caa1ee29`.
* Run all six orders per model: **108 triples, 324 fresh processes**.
  Keep one single-threaded worker at a time. Require byte-identical cold,
  single and batch outputs against the saved 129 rows per model, including
  five margins per row on ECG. After 64 warm-ups per size, keep all 512
  rotating singles and 128 batches of 64, including Python or DMatrix
  construction. Report nearest-rank p95 ranges and worker peak RSS.
* For each original → pass contrast, require p95 growth of at least
  **25%** and **1 µs** (one row) or **10 µs** (64 rows) on the median of
  model medians, on a strict majority of model medians and on a strict
  majority of pairs in each relative order. Count a flag as reproduced
  only when both pass builds meet that rule. All 207,360 request clocks
  count. The contrasts reuse observations and the flags were selected
  for previous slowdowns. A miss does not establish equal speed.
