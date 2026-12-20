# HIGGS · write each block straight to its partition

The [captured-output comparison](format-scores.md) saved time, but the
parent peak plus the largest child peak grew by 610 MiB. The Rust child
itself peaked at 2 MiB. Test whether removing the in-memory handoff can
meet the **same** memory and time limits. This tests a different handoff,
not the cause of the earlier peak.

## Before measuring

* Use the [original six-process schedule](format.md) and a **new** pandas
  control in each pair. Same machine, allocator, releases, Python, libraries,
  one thread and group guard. Keep the 100,000-row decoder, clipped float32
  matrix, Rust formatter and pandas control. No cached input or extra CSV.
* Instead of capturing stdout, give Rust the current partition file at
  EOF. Seek back to the start of the appended block, reparse it with pandas
  and compare to the input before appending anything else. Read only that
  block. Verify the file position and release the parsed frame before the
  next block. Include writing in the Rust call time. Compare **complete
  preparation** for the decision, including verification and all I/O.
* First check alternating header and no-header blocks in one file, their
  byte positions, signed zeros, exact bytes against pandas and rejection
  of bad inputs. Require the [first study](format.json)'s three CSV
  lengths and hashes and the test-label digest in all trials. Train and
  score the first direct split and require the same validation curve,
  epoch, model, test predictions and metrics as [pass 001](../bench_atlas/cycles/001.md).
* Use the direct handoff only for three faster pairs with a median paired
  saving of at least 15% of the fresh pandas median. Median parent peak
  plus maximum formatter peak must be at most 64 MiB above the fresh pandas
  median parent peak. Keep all trials in order, including slower ones.
  No change to the pilot. These measurements do not estimate serving speed.
