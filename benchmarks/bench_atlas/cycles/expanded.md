# Did the long waits on the expanded Bike split repeat?

In [pass 003](003.md#cost-increases-to-investigate), the seventh slowest
of 128 ridge batches took 852.208 µs, up from 31.875 µs. The median was
49.958 µs. Five batches exceeded 1 ms. None did in the original study
or either earlier pass. These are all five serving flags on the
[expanded inputs](../followup.md), separate from the [14-channel Bike
check](bike-serving-scores.md). None was flagged in pass 002.

| Split · channels | Worker | Rows | Original → 002 → 003 p95, µs |
|---|---|---:|---:|
| Bike · 111 | XGBoost | 1 | 40.292 → 10.959 → 77.333 |
| Bike · 111 | XGBoost | 64 | 413.625 → 153.459 → 843.541 |
| Bike · 111 | Ridge | 1 | 64.709 → 11.542 → 326.583 |
| Bike · 111 | Ridge | 64 | 31.875 → 15.625 → 852.208 |
| Concrete · 30 | Ridge | 64 | 26.833 → 11.166 → 67.875 |

## Decision before measurement

* Use the [same three workers and order](bike-serving.md). Keep the
  original follow-up's **saved** Bike trees (seeds 42, 7, 123), Bike
  ridge, then random-split Concrete ridge. Validate the full score and
  model hashes, first 64 encoded test rows and all 129 served values
  against the follow-up, including the recorded ridge rounding differences.
  The sorted compact JSON map of `bike-tree-42`, `bike-tree-7`, `bike-tree-123`,
  `bike-linear` and `concrete-linear` to served SHA-256 hashes has digest
  `0cd2064b954385600b19f0aa61bb8244aecbc76537b6eca0ece5f2df25126790`.
* Run six blocks in all relative orders: 30 triples, 90 fresh single-threaded
  processes and 57,600 timed requests. Keep every observation. Include
  the Python boundary or fresh DMatrix. Report nearest-rank p50, p95 and
  p99 over 512 rotating singles and 128 batches of 64 per process. Show
  process ranges for p95, worker peak RSS and how many of the six Bike
  ridge processes per worker reached the earlier **852.208 µs** batch p95.
  This last count describes the tail; it does not change the decision.
* Decide each flag using **original → 003** only. Require increases of
  ≥25% and ≥1 µs per single or ≥10 µs per batch on the median of model
  medians, most model medians and most pairs in **each** order (≥5/9 for
  trees, ≥2/3 for ridge). Show original → 002 and 002 → 003 as diagnostics.
  The pass builds have identical Python scripts and the same tree serving
  source. Each triple supplies all three comparisons. A miss cannot prove
  equivalence or identify why the original requests were slow.
