# Can three predictions share one network?

17 December 2026 (Sydney). Freeze before implementing shared training.
Compare a three-member shared residual network **H** with three independently
trained networks **I** and a single network **S**. The primary comparison
is **H versus I**. Can we cut the deployed file size at comparable quality?
These are engineering checks on previously studied splits.

## Fixed design

At `d2f0c4f87ef3dc2152d7ad55c631d9f53f6cbba6` use the same
[recipes, data and scores](ensemble-protocol.md) and
[individual SHA-256 pins](../xtask/src/compare/paired/ensemble/design.rs)
as the independent ensemble. Use each split in file order. Only train
determines scales and preprocessing. Use the native CPU release backend.

| In order | Train / validation / test | Encoded | Width × residual blocks | Threads | Primary ↓ | Secondary |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| [Airfoil](../examples/airfoil/regression.yaml) | 887 / 307 / 309 | 10 | 32 × 2 | 1 | RMSE (dB) | MAE ↓, equal-sweep RMSE ↓ |
| [Spam](../examples/spam/classifier.yaml) | 2,871 / 875 / 855 | 114 | 48 × 1 | 1 | Binary log loss | Brier ↓, accuracy ↑, AP ↑ |
| [Digits](../examples/digits/classifier.yaml) | 3,054 / 769 / 1,797 | 128 | 96 × 2 | 2 | Ten-class log loss | Brier ↓, accuracy ↑, macro F1 ↑ |

* Fit I in `[42, 7, 123]` order. S is the first member. Use the existing
  `Ensemble` equal mean. Recheck individual and mean predictions against
  the [previous study](results/native-ensemble.json) on the study host.
* Fit H at seed 42 with `model.shared_members: 3`. Change nothing else.
  For each transformed row `x`, member `j` predicts `Wj F(x ⊙ rj) + bj`
  before decoding. The `rj` are trainable, initialized with independent
  random signs per encoded channel. `F` is the shared TabRivet input
  projection and SiLU residual stack. Each head has separate weights
  and bias. Use distinct deterministic dropout positions per member.
  Minimize the **mean of member losses**, one clipped AdamW step per
  positive-mass physical batch. Keep the existing stopping rules. All
  heads share a single epoch selected by the validation score of the mean.
  This borrows the [MiniEnsemble idea](https://arxiv.org/abs/2410.24210)
  from Gorishniy, Kotelnikov and Babenko, ICLR 2025. It is a TabRivet
  architecture, not a benchmark of their TabM implementation.
* Average restored values or each class probability in declared member
  order in `f64`. Divide once. Lowest class ID wins exact ties. Verify
  the mean independently from all constituent exports on each split.
  Follow the earlier score conventions, including original decimal
  Airfoil labels for reporting and the log floor for exported probabilities.
  Training validation uses the SDK’s own labels and metrics.

## Choices before test

Finish every validation export and lock all three decisions, selected
epochs, model content digests and validation export digests before any
test export. Test is opt-in. No tuning, calibration, reweighting or
substitution of a different seed after seeing results.

1. For **H versus I**, recommend H for storage on a task only if total
   best-model **bytes ↓** drop at least 40%, and primary loss and the
   first secondary loss (MAE or Brier) each rise by at most 1% relative
   to I. Require the quality checks on validation **and** test.
2. Separately, for **H versus S** and **I versus S**, retain the original
   quality rule: primary loss drops at least 1% and first secondary
   loss does not rise, on both splits. Report all comparisons whatever
   the outcome. Keep the single network as the default.
3. Show per-member metrics, mean of the individual losses, loss of the
   combined predictions and row counts with lower/equal/higher absolute
   error or true-class log loss. No pooled score, significance claim or
   claim that fewer parameters imply fewer forward passes.

## Check costs and correctness

Record parameter counts, deployed SafeTensors bytes, selected epochs and
updates. Run each fit once in a fresh process. Record wall time ↓ and
exit peak RSS ↓. For I, sum sequential wall times and file sizes and
take the **maximum** fit peak. Describe fit costs as single observations.

For each validation CSV, then that file repeated 32 times with one
header, time S, I (resident) and H. Use the same uninstrumented release
CLI, a fresh process and output per export, one CPU thread, 512 rows per
batch. Require identical exported bytes to the reference for that mode
and repeat count. One warm-up SIH, then SIH, ISH, HSI, SHI, IHS, HIS.
Apply the [build guard](story-filter-isolation.md) to each triple, allowing
up to an hour to start a clear attempt. Keep the first valid collection
regardless of measurements. Record attempts and check all outputs.
Report load and prediction separately (prediction includes CSV read,
scoring and atomic write), process wall through exit, and exit peak
RSS in bytes and MiB. Keep missing peaks null. Show medians, median
within-round differences and strict wins. Only describe a prediction
speedup for a median paired reduction of at least 5% and at least five
of six wins. Timing and peak RAM never select a model.

Before measurement check gradients numerically, member and shard dropout,
row and class weights, exact restart including the best snapshot, dense
versus sparse inputs, artifact integrity, legacy single-model identity
and inference-only agreement.
