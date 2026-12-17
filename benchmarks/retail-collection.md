# Which Retail collection counts?

17 December 2026 (Sydney), before the first hosted run. The shared
macOS machine keeps encountering unrelated builds. Use the same
[build guard](story-filter-isolation.md) on GitHub-hosted Ubuntu 24.04
with Rust 1.100.1, one 64-bit CPU caller and a locked release inference
worker. The VM can share hardware with other jobs.

Apply the first-valid-collection rule **per study**. Keep the first
complete schedule that passes the frozen checks, including slowdowns,
missing peak counters and failed recommendations.

* [Selected history](selected-history-protocol.md) and [CSR cosine](csr-cosine-protocol.md):
  use a fresh hosted runner for the first schedules. Local correctness
  and allocation checks do not produce timing pairs.
* [Dense filtering](dense-filter-protocol.md): give the [original macOS
  collection](dense-filter-continuation.md) priority. If the guard or
  outer launcher exhausts its time budget before the schedule is
  complete, preserve the partial logs and exclude the entire incomplete
  schedule. Collect both precisions from round zero on the hosted
  runner. Require the same two window fingerprints and all the
  original answer digests.
* Stop on a worker, input, answer or replay error. Investigate and
  document any correction before another collection. If a later study
  in the same job fails, retain the earlier completed studies. Select
  only outstanding studies on the next dispatch.

Record the run ID, attempt, revision, host and guard counts alongside
each published schedule. Never mix rounds across runs or machines.
Compare paired measurements on the same host; the three studies have
different workloads and setup costs.
