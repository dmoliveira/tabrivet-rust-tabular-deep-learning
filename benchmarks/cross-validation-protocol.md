# What changes when each fold gets one vote?

16 December 2026 (Sydney), before implementing `cross-validate`. The
[earlier experiment](folds-protocol.md) already reports pooled scores
on Smartphone HAR. Use those splits and archived predictions as a
reference. Test a single native grouped fitting and scoring command,
including two new ranking applications. This is a workflow and
aggregation comparison, with no new model choice.

## Keep the selection data separate

Use the bundled [UCI inputs and recipes](../examples/README.md), in
this order. Use only `train.csv` and `validation.csv`. Never open the
official test sets. Group only the first file, following the frozen
five-fold assignment, split seed 42 and original row order. Enforce
exact group disjointness against the entire fixed selection file.

| Recipe | ID | Source rows / IDs | Outer rows, folds 0–4 | Selection rows / IDs |
| --- | --- | ---: | --- | ---: |
| `cars/ranking.yaml` | query | 1,152 / 32 | 252, 252, 216, 216, 216 | 288 / 8 |
| `restaurants/ranking.yaml` | diner | 610 / 72 | 124, 121, 121, 121, 123 | 238 / 28 |
| `motion/classifier.yaml` | subject | 5,962 / 17 | 1,078, 1,076, 1,356, 1,076, 1,376 | 1,390 / 4 |

Freeze the recipes, source and exact routed file digests with
`native-folds.json` (`b9ce6c5ad8fa17b55a41841b91d89d35edcbd65eef7db506166a35aa3a6dad6e`).
The old routed `validation.csv` is the **outer** file, never used to
choose epochs here. Selection CSV SHA-256, in the same order:

```text
6efe1689856e3d30b3d708db6f67edf909cf44e1ae515c7a96383a3b859132ee
93ae136f0bebf6e448dcb86e9a7f4443c29a175f524df0d7f4750f9484a418e5
bdaea4139ee6c0acb6a8093519dad68dcf98d8597517084bbd62202627f108e3
```

Run training seeds 42, 7, 123 in order within each dataset. Hold the
seed fixed across the five complements. Fit every transform on that
complement only. Use each original recipe except the seed: one CPU
thread, one residual block, AdamW at 0.003. Cars uses six categorical
attributes, width 32, batch 48, at most 16 epochs, patience 4.
Restaurants uses eight categorical attributes, width 16, batch 64, at
most 25 epochs, patience 5. Both use uniform RankNet. Motion uses 36
signal summaries and their missing flags, width 64, batch 128, at most
80 epochs, patience 10. Keep the earliest strict best selection epoch.
No warm start, grid search, averaging of predictions, refit or weights.

## Score each held-out row once per training seed

- **Pooled**: compute one score over the outer predictions. For ranking,
  average NDCG@10 ↑ and MRR@10 ↑ over all queries with positive gain,
  keeping the full candidates and stable input ties. For classification,
  compute log loss ↓ from logits, accuracy ↑ and macro F1 ↑ over all
  six classes from global counts. **Equal-fold**: separately average
  each finalized score over the five folds. Counts always refer to the
  full source. Report both summaries per seed, their means, and the
  effect of changing the aggregation. Folds share training observations.
- Match the earlier independent split audit on every fold. Re-export
  held-out predictions from every selected checkpoint using the recipe
  batch size outside the timer. Verify by an independent full sort for
  ranking and global class counts for Motion. Check all fold, pooled and
  equal-fold scores to `1e-12` absolute, with exact counts. Compare the
  Motion predictions and selected epochs with the prior grouped run;
  disclose any differences. For the TabRivet / XGBoost 3.4.1 comparison
  use the previous paired exports for **both** engines and the original
  row normalization and epsilon floor. Do not infer a new speed
  comparison from the older tree processes.
- Check invalid IDs, overlap even with just one outer fold, aliasing
  weights, missing classes in training, zero-mass folds, interruption,
  output collisions and the effect of changing only held-out labels.
  Also test regression, quantile, Poisson, binary and explicit weighted
  scoring. No aggregate report on partial success.

## Cost of one command

Use `cargo build --release --locked` and a fresh process for each
dataset and training seed, serially. Keep the first complete valid
run, including the first start. Nine commands, 45 fits, no warm-ups.
Archive the executable identity and selection and outer metrics apart.
Report medians over the three seeds of end-to-end wall time ↓ and
process peak RSS through exit ↓ in bytes and MiB. Include splitting,
all five fits and their checkpoints, scoring, report and process exit.
Keep the CLI's internal elapsed time and pre-report peak distinct.
No substituting a pre-report peak for a missing exit observation.
Report stored split bytes separately; five copies of the source rows
on disk are different from a process memory peak.
