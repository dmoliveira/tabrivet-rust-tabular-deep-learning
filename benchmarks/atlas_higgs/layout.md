# HIGGS · does the online classifier need a sparse copy?

The [pilot](README.md) clips 28 float32 columns. Its native worker
builds three CSR matrices, storing a column ID alongside almost every
value. In [pass 002](../bench_atlas/cycles/002.md#run-log) this worker
peaked at **2,411.5 MiB**. Can we train and serve the same model straight
from dense rows? This is the one-epoch online classifier, separate from
the [four-epoch dense CSV study](dense.md).

## Decision before fitting

* Reuse the [verified handoff](memory-scores.md) and its decoded SHA-256.
  Check the gzip, clip predictors, keep the labels and all 11 million
  ordered rows. Write one private 1,276,000,000-byte scratch file and
  rewind between processes. Use 10,000,000 training rows, 500,000
  validation rows and the last 500,000 rows for testing.
* Check logistic regression and the ReLU classifier on dense and CSR
  fixtures first. Include negative inputs, signed zeros, empty sparse
  rows, bad widths, rejected budgets and inference without training
  features. Omit exact zeros and preserve ascending feature order.
* Run the retained pass 003 pilot executable (`c52ed6f`) once to fix the
  reference probabilities. Then run **four pairs** with one new release
  executable supporting both layouts. Start CSR first and alternate.
  Use fresh processes, one CPU thread, the standard allocator and the
  [pass limits](../bench_atlas/cycles/README.md#replay). Retain every
  attempt. Run no other worker alongside it.
* Keep seed 42, fan-in 28, ReLU width 32, AdaGrad step 0.03, one global
  shuffle, one epoch, two classes and the original float32 parameters
  with float64 reductions. Require identical parameters, epoch losses
  and byte-identical exports of all 500,000 class-1 probabilities across
  the eight paired workers.
  Require each probability export to match the retained worker and
  recompute ROC-AUC, accuracy and log loss against the original pilot
  to absolute tolerance 1e-12, including exactly 348,594 correct labels.
* Measure worker high-water RSS, process wall including input and output,
  fit through validation, and one probability call on the full test set.
  Show medians and ranges over four processes per layout. Report the
  sampled group guard separately. Do not infer an equal drop in whole-job
  memory: XGBoost and sklearn still build their own inputs.
* Switch the pilot's native layout only if dense lowers worker RSS in
  at least three pairs and the median paired saving is at least **700 MiB
  and 30%** of the CSR median. Reject if the median paired increase
  exceeds both 10% of that cost's CSR median and an absolute allowance:
  1 s for fit or process wall, 10 ms for inference. Keep the sparse API
  for sparse workloads. These repeats test storage cost, not accuracy on
  new data.
