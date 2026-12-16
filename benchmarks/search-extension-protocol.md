# Grow a completed restaurant search

16 December 2026 (Sydney). Freeze this comparison before implementing
search extension. A completed sample already has a winner. Can we try
two more settings without repeating its twelve fits? Unlike [recovery](search-recovery-protocol.md),
the plan changes and the winner can change.

## Plans and split

Use the [original restaurant comparison](search-budget-protocol.md)
and its [archived trials](results/native-search-budget.json). Same native
CPU ranker, one thread, recipe, inputs and split: 610 ratings from 72
training diners, 238 from 28 validation diners, 23 with positive gain.
Keep the test split closed. Use `examples/restaurants/search.yaml`
and change only `sample.trials`, from 4 to 6. Keep search seed 2026
and model seeds 42, 7, 123. Require dry runs to match an independent
shuffle of all twelve trial numbers.

- Setup: finish the four-trial search (1, 3, 6, 8) in a new directory.
- A: train all six trials (1, 3, 4, 6, 8, 10) in another new directory.
- B: extend setup into a separate directory. Verify the twelve earlier
  fits and train the six new ones (trials 4 and 10). Include verification
  and all copying in B's wall time. Keep the original files intact.

Rank by mean validation loss ↓ (`1 − NDCG@10`), break ties by lower
full-grid number, deploy the winning trial's first declared model seed.
Check all selected and completed epochs, selected metrics, settings,
seed and trial order, paths and best-model `content_sha256` against
the original exhaustive run. Require 3 before 4 on their exact tie.
Require an independent model in B for every reused fit. Preserve
original fit times but omit them from B's new training cost.

## Measurements

One release CLI. Fresh processes, serial execution, no concurrent builds
or benchmarks. Keep the first valid study. Run setup in each round,
then one excluded AB warm-up and six measured AB, BA, AB, BA, AB, BA
pairs. Retain 21 reports and 252 actual fits, including warm-up. Hash
the source plan, report, selected recipe, per-fit settings, receipts,
logs, model bundles and checkpoints before and after. Audit outside
the timers. Also record the logical file bytes in each completed output
tree; these are not physical disk usage.

Report the next command (A vs B) separately from planning six trials
up front (A vs setup + B). Use the Rust supervisor for wall time through
exit and exit peak RSS in bytes and MiB. Sum sequential wall times
and new fit times; take maxima of sequential peaks. Omit paired RAM
comparisons when a required measured peak is missing. Show medians,
within-pair median differences and strict wins, including regressions.
Bind the CLI, protocol, reference and process observations for replay.
