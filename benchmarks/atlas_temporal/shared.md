# OTTO · can three recommendation lists share the same work?

In the [discovery replay](successors-scores.md), likely next products
improved weighted Recall@20, but the three-list rate fell from 3.75 to
1.87 million sessions/s. The action changes only the popularity fallback.
The original implementation removes duplicates in the same next-item
list three times. Freeze this comparison before changing how lists are built.

* Same labelled OTTO archive, prefix-only transition index, popularity
  lists, sessions, cutoff, equal-timestamp order and scoring as the
  [successor study](successors.md). Use one lookup per session for both
  methods. The **control** calls `fill_from` with successors then
  popularity for each action. The **candidate** adds successors once to
  the common prefix, then fills from each action's popularity list.
  Keep the newest 20 distinct products first. No new per-request buffers.
* Compare every position for **all three actions** before scoring the
  held-out action, including the short final block. Require exact agreement
  on the 773,986,740 positions per process, all three hit counts, the split,
  number of transitions and retained index size with the earlier control.
  Verify the scored lists independently by direct deduplication. Recount
  the same sample of source rows as in the original index audit. Keep
  target identity out of both list generators. Reject any mismatch.
* Four fresh Rust release processes on the same CPU host, one thread,
  no warm-up or discarded observations. Each process runs both paths on
  each block of 4,096 sessions. Alternate the first method by block, and
  reverse the starting method each process. Use separate, reusable shelves
  and output buffers. Time history lookup, index lookup, deduplication,
  all three lists and output copies. Exclude scoring and correctness checks.
  Include every block in nearest-rank p50/p95/p99 and the total time.
* Recommend sharing the prefix for this workload only if at least three
  of four pairs cut total generation time by ≥15% **and** block p95 by
  ≥10%, and median paired p99 growth is at most 10%. Report all pairs,
  sessions/s, the share of shelves already full before popularity, index
  construction and process high-water RSS. The peak covers **both**
  methods; it cannot show a memory saving between them. Retain the 1 GiB
  index build budget, 4,608 MiB sampled process-group limit, 1,024 MiB free
  disk reserve and pressure guard. Keep the earlier single-method API.
