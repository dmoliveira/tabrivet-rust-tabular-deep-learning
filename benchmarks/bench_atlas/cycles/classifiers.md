# Did fitting the two classifiers get slower?

Two native training flags appeared in the first 30 verified jobs of pass
002. Median Bank Marketing fit time with numeric ramps rose from 2.273 to
4.049 s; Human Activity Recognition (HAR) rose from 4.153 to 5.559 s.
Two of three seeds crossed the [cost screen](README.md#cost-screen) on
each task. Neither crossed it in [pass 001](001.md). These measurements
were taken at different times on a shared host.

## Decision before running the pairs

* Compare the original `7ed8b30` and pass 002 `82c5d54` release binaries.
  Run four blocks, each with seeds 42, 7 and 123. At each seed run Bank
  then HAR, one fresh fit per build and task. Start with the original
  build for Bank and the newer one for HAR. Reverse both orders at each
  block boundary. One CPU thread. Keep all 24 pairs, including slow fits.
* Rebuild the [original splits](../../bench-atlas-protocol.md) from the
  pinned exports. Check every partition's ordered IDs, CSV and labels and
  all six recipe hashes. Bank excludes call duration and has 30,742 fit,
  5,426 validation and 9,043 test rows. HAR uses 5,879 / 1,473 / 2,947
  rows from 17 / 4 / 9 disjoint participants. Both networks have width 64.
* Require the original validation log loss at **every epoch**, earliest
  minimum, selected model content, encoded test and probe hashes, test
  probabilities and all 129 probe rows. Recompute Bank average precision
  and HAR macro F1 (higher is better). The six original loss curves contain
  125 epoch values. Their SHA-256 is
  `7ee253838c05bc24060a75356bc4de2f2b59a69223b8db5eb757cdf0e9f55a95`
  over compact, sorted-key JSON mapping `ramps-SEED` and `native-SEED` to
  arrays in epoch order. No model selection on the test data.
* Primary clock: training subprocess wall, including CSV handling and
  checkpoint writes. Also record training-loop wall (including validation
  and checkpointing), child user + system CPU, training and serving peak
  RSS and the [study's request clocks](../../bench-atlas-protocol.md#correctness-and-cost).
  Exclude split preparation and subsequent encoding and scoring from fit.
* Apply the [Bike decision](bike.md) separately to each task. Compare
  median fit wall over four processes per seed per build. Require both
  +25% and +1 s on the median of these medians, on at least two seeds and
  on at least four of six individual pairs **in each order**. Otherwise
  the flag did not reproduce. Repetition tests a build-level association,
  not a specific kernel. A negative result cannot establish equivalence
  or explain an earlier slowdown.
