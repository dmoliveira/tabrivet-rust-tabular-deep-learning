# HIGGS · can a dense model close the gap?

Exploratory: the [original pilot](README.md) scores were known before this
protocol. Freeze one new recipe before running it. Keep the original three
fits as controls. The primary question is whether the validation-selected
dense model improves on the pilot CSR ROC-AUC. Report the difference from
both other engines even if the result is negative. One seed, different
training budgets and input paths. No claim of matched speed or generalization
to other datasets.

* Reuse the full pinned gzip, float32 decoding, clipping to ±8, original
  order and 10,000,000 / 500,000 / 500,000 split. Write round-trip CSV and
  check the decoded values. Fit scaling only on training. Use all 28 numbers,
  no ramps or added features. Same release CLI `7ed8b30` as the main study.
* [One residual block](dense.yaml), width 64, AdamW, seed 42, one CPU
  thread, four passes, batches of 512 and shuffling within 32 batches.
  Learning rate 0.003 with cosine decay to 0.0003 over 78,128 updates,
  dropout 0.05 and weight decay 0.01. Select the earliest minimum validation
  log loss. No test-driven stopping or refits.
* Score test only with that model. Check ROC-AUC ↑, accuracy at 0.5 ↑,
  log loss ↓, class order, probability mass and labels against the original
  formulas. Replay CSV predictions on `5e70b7e` at batch size 512 and compare
  against encoded predictions. Use the [same request probes and tolerance](../bench-atlas-protocol.md)
  as the supervised study. Any changed decision or score discrepancy outside
  tolerance disqualifies the timing.
* Report preparation separately. Fit wall includes process startup, CSV
  scans, normalization, validation and checkpoint I/O. Request times start
  on prepared rows. Peak RAM covers each Rust process separately, excluding
  the Python preparation and audit. These clocks differ from the in-memory
  pilot. Keep the first complete result, with no repeat timing trials.

Use the [historical worker build and environment](../bench_atlas/README.md#rebuild-the-workers)
and a fresh scratch destination with at least 4 GiB free. As in the pilot,
the Atlas checkout must contain `data` (a symlink works). `--compact`
discards the CSVs, weights and predictions when the process exits.

```sh
"$PY" -B benchmarks/atlas_higgs/dense.py "$BENCH_ATLAS" runs/atlas/higgs-dense \
  --previous runs/atlas/5e70b7e/target/release --compact
```
