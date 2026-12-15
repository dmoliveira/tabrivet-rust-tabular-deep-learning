# Are we measuring new people or new rows?

15 December 2026 (Sydney). Design recorded after inspecting the group
counts, before fitting this comparison. The [smartphone recipe](../examples/motion/classifier.yaml)
and its original results were already public.

## Check the partitions first

Use only the training CSVs from these [bundled UCI datasets](../examples/README.md).
Use five folds and split seed 42. Preserve row order inside each file.

| Dataset and group | Training rows | Distinct IDs | Largest group |
| --- | ---: | ---: | ---: |
| Car Evaluation · `query` | 1,152 | 32 | 36 |
| Restaurant & consumer data · `diner` | 610 | 72 | 16 |
| Smartphone HAR · `subject` | 5,962 | 17 | 409 |

- **Groups:** rank distinct IDs by their exact UTF-8 bytes. Process groups
  by descending size, breaking ties by ascending SplitMix64 value at that
  ID's zero-based rank. Give each group to the fold with the fewest rows,
  then lowest zero-based fold number.
- **Rows:** order original row numbers by the same SplitMix64 function,
  then take sorted position modulo five. This intentionally ignores IDs.
  Both policies use the unsigned SplitMix64 finalizer on
  `42 + (rank + 1) × 0x9e3779b97f4a7c15`, modulo 2⁶⁴.
- Record training and validation counts and the number of IDs on both
  sides. Every source row must be held out exactly once per policy.
  Check all 15 grouped file pairs against an independent partition.
  Measure the grouped CLI split in a fresh process for each fold after a
  preview. Report median wall time and peak resident memory across folds.
  No training on partial ranking queries.

## Compare motion on the same 5,962 windows

Classify six activities under both policies. Train on four folds and
predict the fifth. Consecutive windows overlap by half. A row split can
share sensor samples as well as people. A grouped split asks about new
participants. The policies change training sizes and composition too;
their difference does not isolate the effect of overlapping samples.

Select checkpoints on the **same separate four participants** (1,390
windows in the original `validation.csv`) for all fits. Neither the fifth
fold nor any of the nine official test participants selects checkpoints.
Keep the official test file closed. The local comparison worker calls
the outer fold `test`; this always means an inner subset of the 5,962
original training windows.

- [36 signal summaries](../docs/motion.md#from-1152-readings-to-36-inputs)
  with training-only standardization and missing flags: 72 channels.
  Exclude `subject` and the target `activity` from features.
- Use the bundled 64-wide residual network with one block, AdamW, rate
  0.003, batch 128, 64 batches per shuffle block, at most 80 epochs and
  patience 10. XGBoost 3.4.1 gets identical fitted inputs, CPU `hist`
  trees, `multi:softprob`, eta 0.05, at most 2,000 rounds and patience 50.
  Keep the earliest minimum validation log loss. One CPU thread per fit.
- Use seeds 42, 7 and 123 in order for each model and fold. No retuning,
  model selection between engines or averaging of probabilities. Include
  all five outer predictions per seed in original row order before scoring.
- Primary measure: **log loss ↓** in nats per window. As in the earlier
  comparison, divide the true-class probability by the row sum and floor
  at `f64::EPSILON`. Also report **accuracy ↑** and **macro F1 ↑**, with
  the first class winning exact ties. Average scores over the three seeds.
  Compare both policies within each model, including per-person differences.
  These folds share training sets. Do not treat 15 fits as independent.
- Measure peak process RSS and wall time. Rust train time includes CSV
  preprocessing, checkpoints and validation. Tree time starts with prepared
  matrices and includes prediction export. Report those boundaries separately.
