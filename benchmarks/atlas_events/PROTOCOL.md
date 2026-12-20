# Frozen event replay v1

Decision: does native item similarity improve macro NDCG@10 (All Beauty)
or macro Recall@20 (RetailRocket) over popularity? Higher wins per dataset;
timing cannot compensate for a loss. One specification, no tuning.

* Read every All_Beauty review (user_id, parent_asin, timestamp in ms;
  all stars count as interactions). Test from 2023-01-01 UTC, reserve
  2022-07-01 UTC through year-end for validation. Read every events.csv
  row (visitorid, itemid, timestamp in ms; view/cart/transaction equally).
  Rocket test is [max timestamp + 1 ms − 14 days, max + 1 ms), validation
  the previous 14 days. Report partition counts. No validation selection;
  final fit includes validation. No attributes, category tree or text.
* Freeze items and binary item × distinct user profiles strictly before
  test. Popularity = descending distinct audience, ties by item number
  (first chronological appearance, source order within a timestamp).
  Native TabRivet inverted Float32 cosine against the last interacted
  item's audience, positive scores only, same tie rule, fill to K with
  popularity skipping duplicates. Unknown or absent seed → popularity.
  Full catalogue, no sampling, repeats and seed itself eligible.
* Replay per user across sessions (no gap), one request per distinct test
  timestamp. Predict **before** consuming the whole simultaneous group;
  its last source row seeds the next request. Never update fitted weights.
  Cold users and out-of-catalogue targets stay in. Binary distinct targets
  per group, recall denominator all targets; ideal DCG sums 1/log2(rank+1)
  to min(K, all targets), including unreachable ones. Average equally over
  groups. Also score Rocket transactions alone on groups containing them,
  using identical predictions. Report reachable target and distinct-item
  fractions, repeats, cold starts, known-seed and unseen-target slices.
* Five builds from in-memory training pairs, then one paired timed replay
  per dataset (no discarded warm-up); nearest-rank p50/95/99, process peak
  RSS, logical storage. Check native results independently before publication.
