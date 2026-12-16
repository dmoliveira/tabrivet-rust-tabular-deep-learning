# When is a small gain worth another epoch?

16 December 2026 (Sydney), before implementing `training.min_delta`.
Use the inputs, YAML recipes, validation histories and group assignments
fixed by [the five-fold study](cross-validation-protocol.md) and the
source-ordered export at `9009751`. This is a comparison of two
checkpoint policies on the same neural networks. The splits have been
studied before. No new architecture or tree comparison.

## Decision rule

At epoch one accept the validation result. Thereafter replace the
selected model and reset patience only if the new **loss is strictly
less than the selected loss minus the absolute margin** in `f64`.
Equality keeps the earlier checkpoint. Compare against the last
accepted result, not against the previous epoch. Accept only finite,
nonnegative margins. Zero, including omitted settings in old v1 files,
preserves the existing rule. `patience: 0` disables stopping but still
uses the margin for checkpoint selection.

Use RMSE ↓ in original units, pinball loss ↓, mean Poisson deviance ↓,
classification log loss ↓ or `1 − NDCG@10` ↓ for ranking. The margin
changes neither gradients nor epoch order. Verify strict boundaries,
small gains accumulating across epochs, checkpoints where the last
score is slightly better than the accepted score, stopping after a
pause, rejected changes on resume, a tuning grid and zero compatibility.

For identical scores a positive-margin replacement must also be a
new strict minimum. The positive-margin policy cannot finish later
than the zero-margin policy at fixed patience and epoch cap. Use this
to predict the selected epoch and completed epoch count for all 45
fits directly from the old validation histories before fresh training.
Do not estimate wall time or held-out performance from those counts.

## Matched experiment

Use the same **0.01 absolute** margin for the three recipes, an
illustrative threshold in each metric's units, not a tuned value.
A: default, omitted margin. B: add `min_delta: 0.01`. Run both with
`cross-validate --out-of-fold`, one CPU thread. Keep the original
selection data disjoint, the five whole-group folds and split seed 42.
No official test rows, warm starts, extra weights, search or refit.

| In order | Source / selection rows | Source / selection IDs | Epoch cap / patience | Primary pooled outer score |
| --- | ---: | ---: | ---: | --- |
| Cars | 1,152 / 288 | 32 / 8 queries | 16 / 4 | NDCG@10 ↑ |
| Restaurants | 610 / 238 | 72 / 28 diners | 25 / 5 | NDCG@10 ↑ |
| Motion | 5,962 / 1,390 | 17 / 4 people | 80 / 10 | Log loss ↓ |

Pin the following SHA-256 values under `benchmarks/results/`:

| File | SHA-256 |
| --- | --- |
| `native-cross-validation.json` | `b0e0e0df70f47f1d791ce362d1070a9c3d9be396f172786d862539b125f736b3` |
| `cross-validation.jsonl.gz` | `6e9ac21f6e9b68dd16f3742dac9f2db4c5cab21c55941eec37abf926ce888ca7` |
| `native-out-of-fold.json` | `e8fbd56561cedfb4fe3f217320c7efb022b04fddf4d610e6929d4e4ba58b78dd` |

Require the default arm to reproduce every original model content
digest, selected and completed epoch, validation and outer score,
and prediction file. Check that each B history is the exact prefix
predicted by replay. If selection stays at the same epoch, require
identical model content and predictions for that fold. Require repeat
commands to reproduce their full outputs apart from cost and paths.
Reconstruct source-order CSVs, verify their digests and check all
fold, pooled and equal-fold scores independently within `1e-12`
absolute, with exact counts. Use full stable query sorts and global
six-class counts. Report MRR@10 ↑ or accuracy ↑ and macro F1 ↑ too.
Average the three **seed scores**, not the predictions or repeated
processes. Report epochs and changed selections over the 15 distinct
fits per arm per dataset. Retain regressions. No default change.

## Costs

Use one release executable. Keep the first complete valid run. Follow
the [export study](out-of-fold-protocol.md) schedule: per dataset one
excluded AB warm-up with seed 42, then AB, BA, AB, BA, AB, BA with
seeds 42, 7, 123 repeated twice. Record all 42 serial processes, 210
fits. No concurrent builds or benchmarks. Bind each observation to
its executable, recipe, dataset, mode, round, seed, costs and report.
Verify files after the timers. Compare CLI time through CSV publication
↓, wall time through exit ↓ and peak RSS through exit ↓ (bytes and MiB)
as arm medians and median within-round B − A differences with strict
win counts. Missing measured peaks suppress that paired RAM summary.
