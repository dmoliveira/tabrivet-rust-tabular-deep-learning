# What does automatic group weighting cost?

Protocol fixed before measurement. Use the [expanded study](combined.md)
and the [equal-unit check](stability.md) as an independent reference
for `score-predictions --equal-groups`. Measure **offline scoring of
saved predictions**, including CSV reading. No inference or training.

Use the same inference-only Rust release executable throughout. Take
Housing, random Concrete and grouped Concrete in that order, and all
four recipes in the expanded report, seeds 42, 7 and 123. Verify every
input file against the published hashes. Export one labeled CSV per
split with a test ordinal, group ordinal, target and `1 / group_size`.
Use a separate score CSV with the same row ordinals. Use lossless
decimal representations of the retained float32 labels and float64
predictions. Never export raw group keys. Keep both files private.

Compare `--weight-column` with `--equal-groups` on the **same files**.
Require identical row counts, input and prediction file digests, weight
summary and regression metrics, including R² and MAE. Require one vote
per unit within 1e-10 and RMSE agreement with each independent NumPy
reference within 1e-9 in the original units. Stop on any mismatch.

For each of 36 file pairs, run explicit then automatic, then automatic
then explicit. Use sequential fresh processes, `--row-id`, no other
local benchmark jobs and no discarded pairs. Record the CLI's inner
seconds, process wall seconds including startup and exit, and process
peak RSS. Exclude file creation and computing the explicit weights.
Take the median of the two orders for each file, then the median of
the 12 files per split. Also summarize the **within-pair differences**
in that order. Costs are descriptive on this shared host. These 12 files
share test rows and do not represent 12 independent datasets.
