# Can next-item counts improve discovery on OTTO?

Fix before fitting. The [fill-only replay](session.md#result) found just
80 of 15,488 orders for products absent from the session prefix. Can a
directed transition table fill spare slots better than global popularity?
This is an exploratory comparison on known targets. Do not tune on them.

* Use the same verified `train.jsonl`, all 12,899,779 sessions, source order
  within timestamp ties and one final event held out per session. The
  remaining 203,816,317 events are the only fitting inputs. A prefix can
  postdate another session's target. This tests session-local chronology,
  not a common calendar cutoff or competition test.
* **Control:** newest 20 distinct items, then the most popular unused
  products for the action, as in [the earlier run](fill.json). Require
  identical targets, repeats, popularity, recency and filled-list hits for
  each action. No dropping rare products or short histories.
* **Candidate:** use the same recent prefix, then the 20 most frequent
  direct successors of its last item, then the same popularity fallback.
  Count each adjacent pair of different products within the fitting part
  of one session. Pool all actions. Repeated transitions count again.
  Break ties by smaller numeric product ID. Skip duplicates across sources.
  No cross-session edges, updates at test time or item attributes.
* Generate all three lists before reading the held-out action. Check the
  entire scored list for both methods in every session by independent
  direct deduplication. Independently tally transitions for every source
  divisible by 4,096 and all three popularity lists, using dictionaries
  and a full sort. Check their ranked IDs, the global transition total
  and the absence of self-links, duplicates and invalid IDs in the index.
* Primary score: Recall@20 ↑ weighted 0.1 clicks / 0.3 carts / 0.6 orders.
  Report repeats and new products separately, including wins and losses
  against the control on the same targets. Require a strict weighted
  improvement and **no lost repeat hits** to recommend using the index on
  this replay. Report every action even if it loses. No default change.
* One release process, one Rust thread, no warm-up, no repetitions. Alternate
  which method goes first on successive blocks of 4,096 sessions. Time
  reading the history, lookup, three fills and output copies, excluding
  verification. Report sessions/s and nearest-rank block p50/p95/p99,
  including the final short block. No paired speedup claim. Report common
  preparation (including ZIP streaming), extra index build, added logical
  storage, whole-worker peak RSS and wall after archive verification.
  Cap new index build buffers at 1 GiB and retain the 4,608 MiB sampled
  process-group guard and 1,024 MiB free disk reserve. Keep only aggregates.
