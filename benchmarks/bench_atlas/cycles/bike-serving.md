# Bike Sharing · do slower requests follow the worker?

Three [serving flags](README.md#cost-screen) recurred on the main Bike
split in [pass 002](002.md#cost-increases-to-investigate) and the sealed
Bike job of pass 003. The model and full test-score hashes agreed. This
is a serving check, separate from the [native training pairs](bike.md).

| Worker | Rows | Original → 002 → 003 p95, µs |
|---|---:|---:|
| XGBoost | 1 | 17.625 → 23.875 → 29.167 |
| XGBoost | 64 | 121.625 → 228.000 → 174.458 |
| sklearn ridge | 1 | 17.875 → 54.000 → 45.250 |

## Decision before measurement

* Use the [same workers and runtime](latency.md) as the previous pairs
  plus the pass 003 release at `c52ed6f`. The tree executables differ,
  but the two pass builds use the same tree source and identical Python
  scripts. All use XGBoost 3.4.1 and scikit-learn 1.8.0. Compare **each
  pass to the original**, then show 002 → 003 as a diagnostic. That last
  comparison runs the same Python code twice for ridge.
* Use the original [main split](../scores.md), 14 encoded columns and
  first 64 test rows. Check full test, probe and model hashes before
  and after. Require byte-identical copies of the 129 served values per
  process. The sorted compact JSON digest of `bike-tree-42`, `bike-tree-7`,
  `bike-tree-123` and `bike-linear` served hashes is
  `12d70fde10056b17c37de879f25f8b5615924a20b607c7df7e0706be4c82823c`.
  The original ridge probe differs from full scoring by at most
  0.000030517578125, within the original tolerance.
* Use six blocks, visiting the models in that order. Enumerate all six
  permutations of `(original, 002, 003)` in input order. Choose permutation
  `(block + model) mod 6` with zero-based indices. This puts every build
  in each position twice and each pair in each relative order three times
  per model. Keep all 24 triples. Use fresh single-threaded processes,
  one cold call, 64 warm-ups per size, 512 rotating singles and 128
  batches of 64. Include the Python boundary or fresh DMatrix. Retain
  all 46,080 clocks. Report nearest-rank p95 ranges and worker peak RSS.
* Apply the [paired limits](homes.md) to each row above: an increase of
  at least 25% **and** 1 µs for one row or 10 µs for a batch. Require
  both limits on the median of per-model medians, on a strict majority
  of model medians and on a strict majority of pairs in **each** relative
  order. Call a recurring flag reproduced only if both pass builds meet
  this rule against the original. Show each comparison separately. A
  negative result cannot establish equivalence or explain a slow pass.
