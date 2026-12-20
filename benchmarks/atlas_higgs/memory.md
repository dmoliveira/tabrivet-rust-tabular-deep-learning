# HIGGS · bounded preparation and handoff

The first full pass hit the disk reserve preparing the dense CSVs, then
the 4,608 MiB group RSS limit while handing the pilot input to the first
worker. The pilot parent holds 11,000,000 × 29 float32 values even when
the worker has its own training matrix. The Python workers also copy the
entire table to separate predictors and labels.

**Decision before replay.** Keep the [pilot budgets](README.md) and
[dense recipe](dense.md). Can both jobs complete under the same limits
without keeping the whole decoded table in the parent? Compare against
`81a7af8` on the same UCI 280 gzip, Python dependencies, CPU and one
compute thread. Never raise the cap to finish a comparison. Record a
stopped job as a failure, not a usable timing.

* Decode 100,000 rows at a time. Preserve source order, float32 parsing,
  clipping to [−8, 8], labels and split boundaries. In the pilot, write
  one anonymous scratch file (1,276,000,000 bytes) and rewind between
  processes. In the dense job, write CSV blocks directly. Include the
  scratch tradeoff and wall time for each job.
* Compare each decoded block byte for byte to the original in a separate
  preparation check. Verify exact CSV hashes, class counts, first minimum
  validation checkpoint, model content hash and prediction digest for
  dense. Require the same held-out ROC-AUC, accuracy and log loss for
  **each** pilot worker to within 1e-12 absolute; no tolerance for a
  changed count of correct decisions. Recheck the pilot metrics from
  probabilities independently. Do not equate metric agreement with
  identical prediction files.
* Report successful process-group RSS samples and worker high-water RSS
  separately. Require both full jobs to finish with less than 4,608 MiB
  sampled group RSS, normal memory pressure and ≥1,024 MiB disk reserve.
  This tests feasibility, not a paired latency improvement. Keep the
  first valid results, including regressions. Compare training and
  serving clocks only within their [original scopes](README.md).
