# Does the serving gap persist in the new build?

Frozen before the [smaller-model study](compact.md) began, after the
[width-64 kernel decision](width64/scores.md). Keep the original width
comparison on `7ed8b30`. Then run the same balanced validation schedule
in a second block with the optimized worker built from `5b3449c` plus
the accepted kernel. Use the exact same fitted files, validation probes,
seed order and XGBoost 3.4.1 in-place control. No retraining.

Use `--locked --release --example atlas_native` on both builds. The
second block must match **every** validation score from the original
build on all 30 neural checkpoints before timing. Require every exported
request to match the same oracle. Save the worker identities, probe and
prediction digests and per-process measures. Show all paired comparisons
within each block, including unchanged 32-unit networks. Count a batch
p95 gap as closed only under the three-seed rule in `compact.md`.
Do not estimate a kernel speedup by comparing these separate blocks.
The isolated two-build experiment answers that question.
