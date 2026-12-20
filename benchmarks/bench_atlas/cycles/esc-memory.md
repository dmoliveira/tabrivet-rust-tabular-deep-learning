# ESC-50 fold 2 · does the XGBoost training peak follow the worker?

The original fold-2 fit reported **74.00 MiB**. The next two full passes
reported **112.67 and 114.56 MiB**. The other four folds did not cross
both memory limits twice. These are process high-water marks, not sampled
group peaks. Test this one recurring flag before attributing it to a change.

* Use the verified [ESC-50 archive and transform](../sensors.md), seed 42,
  test fold 2 and validation fold 3. Keep the two shared recording IDs
  between validation and test. Neither overlaps fit. Recreate the 1,200 /
  400 / 400 split and encode the 192 features to 384 channels using the
  original scalar recipe, fitted on training only. Require the original
  ordered partitions, recipe and native content hash, all seven encoded
  file hashes, and the [original tree results](../results.json).
* Compare the retained original and `82c5d54` workers used in the
  [serving study](latency.md), both linked at runtime to the same 3.4.1
  library. Use a single thread, the standard allocator and the existing
  CPU histogram recipe. Six consecutive pairs, alternating first worker
  and starting with the original. Each fit is a new process. No discarded
  warm-ups or slow runs.
* Require 157 validation losses, selecting the first minimum at round 137.
  The original validation list has compact JSON SHA-256
  `072c0c7cb76a497482ec666ced1a4c9ec045cd290622dfdb4e37d99a49b444ae`.
  Every model and full 400 × 50 prediction export must match the original
  bytes. Check accuracy, macro F1 and log loss on all 400 clips.
* Reproduce the flag only if **both** +10% and +16 MiB hold for the
  two worker medians and for at least two of the three pairs in **each**
  order. Report every peak, fit wall time including startup and I/O,
  and separate group guard measurements. Keep this single-seed diagnosis
  distinct from model-quality testing. A negative result cannot establish
  equivalence or identify the reason for an earlier high or low peak.
