# Can we trust the mean of three classifiers?

17 December 2026 UTC. Freeze at `1107e9b`, before implementing temperature
scaling for shared models. In the [earlier Digits comparison](shared-ensemble.md)
the shared model made fewer mistakes but had higher log loss than three
separate fits. Here the question is narrower: **does one temperature
improve the probabilities from the same shared model?** Use fresh fits.
The test sets have been studied before. Do not use this comparison to
revise the earlier storage decision.

## Four disjoint roles

Use the [pinned CSVs and YAML](../xtask/src/compare/paired/ensemble/design.rs)
from UCI [Spambase](../examples/README.md#spambase) and
[Optical Recognition of Handwritten Digits](../examples/README.md#handwritten-digits),
both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Keep training and test files intact. Split only `validation.csv`, preserving
the header, input order and LF endings. Use the original SHA-256 buckets
(first eight bytes, unsigned big-endian, modulo 100). Never hash labels.

| In order | Train | Selection | Calibration | Test | Input to SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| Spam | 2,871 | 425 · 60–69 | 450 · 70–79 | 855 | 57 little-endian float32 measurements, both zeros as +0 |
| Digits | 3,054 | 364 · 80–89 | 405 · 90–99 | 1,797 | 64 one-byte counts in grid order |

```text
f966d02558af411ddddd60d7dc84a03f45881b9f993096c2a678777fbb5ba888  spam/validation.csv
0cddce59731829d36e02004a3919662e578b9cbb0dfbaac3d8cabffa91fd2041  spam/calibration.csv
485fe6841e65f783dfe100c00b6dedf81c80c56e5837f350939e14a09b854553  digits/validation.csv
18776aa0befbf5f69ee63d58cd6b04e0beb86e96143a29bca2a2b53405a64df6  digits/calibration.csv
```

Spam selection and calibration contain 400 and 429 distinct vectors,
165 and 168 positives. Digits keeps all 13 test writers separate.
Selection and calibration are not writer splits. Only training fits
preprocessing. Use `shared_members: 3`, seeds **42, 7, 123** in order on
each dataset and otherwise the original recipes. Spam: width 48, one
block, batches of 64, patience 5, up to 30 epochs, one thread. Digits:
width 96, two blocks, batches of 128, patience 6, up to 40 epochs, two
threads. Select the first minimum mean-probability log loss on selection
for each fit. Freeze weights before calibration.

## Calibrate once, after averaging

* **Raw**: softmax each member, sum in `f64` in member order, divide
  once. **Scaled**: raise each Raw probability to `1/T`, then divide
  by the sum over **all** classes. Keep zeros at zero and make `T = 1`
  an exact identity. Preserve Raw class order, ties by smaller ID, and
  binary ranking by Raw class-1 probability even if scaling creates a
  numerical tie. Do not average logits or separately adjusted heads.
* Use the existing bounded inverse-temperature solver, `0.25 ≤ T ≤ 4`.
  Fit negative log likelihood on the calibration file only. A true
  class with zero support cannot be rescued; count its loss as constant.
  For all reported shared-model log losses use `−ln(max(p_true, 1e−15))`.
  Keep identity if the fitted candidate does not improve that calibration
  score. Check the single read, bounded 8 MiB score cache, spill, identity,
  dense and CSR agreement, shortlists, grouped reports, review queues,
  sidecar and split checks, and existing single-network results.
* Save the six chosen epochs, model content hashes, calibration answers
  and sidecars in a single lock before any test prediction. Test is
  opt-in. Check class IDs, all probabilities (absolute tolerance `1e−12`),
  full shortlist order and the CLI reports against the saved rows.
  Use one CPU thread and batch size 512 for fitting T and exporting.
* As a separate quality reference run scikit-learn 1.8.0
  [`CalibratedClassifierCV`](https://scikit-learn.org/1.8/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)
  with `method="temperature"` on a frozen adapter returning the very
  same Raw probabilities. Fit all six before scoring test. Its log
  transform adds `1e−12`, it reconstructs the binary complement and
  optimizes log inverse temperature in `[−10, 10]`. Report observed
  differences. This is a comparison of calibrators on fixed scores.

## Decision and costs

Report each seed and the arithmetic mean of its task’s three scores.
Primary: **Digits test log loss ↓**. Apply the same rule separately on
Spam. Call Scaled an improvement only if mean test log loss drops by
at least 1% relative to the Raw mean, at least two of three seeds
strictly improve, mean Brier does not rise and all native rankings
are unchanged. Report accuracy ↑ and expected calibration error ↓
(ten equal-width confidence bands, 1 in the last). Brier ↓ uses class
1 for binary, the sum over all classes for Digits. No pooling across
tasks, best-seed choice or automatic change to serving defaults.

Use the first complete valid run on a fresh GitHub-hosted Ubuntu 24.04
runner, Rust 1.100.1, locked native CPU release. Retain failures and
investigate before retrying. Record one training process and one T fit
per model, wall time ↓, temperature operation time ↓, peak RSS through
exit ↓, model and sidecar bytes ↓. These are individual observations.

For seed **42** only, run `benchmark` on the **selection** file for
32 passes, one thread, batch sizes **1 then 32**, Spam then Digits.
Use fresh processes, one excluded Raw/Scaled pair then six alternating
[guarded pairs](story-filter-isolation.md) per workload, Raw first in
odd measured rounds. Keep the attempt logs. Record p50/p95/p99 batch
latency ↓ (encoded input through decoded predictions), rows/s ↑ including
CSV reads, load time ↓, process wall ↓ and exit peak RSS ↓. Report
side medians and median within-pair Scaled minus Raw differences.
Flag p99 increases over 5%, throughput losses over 5% (relative to
the Raw median), and paired peak increases over 1 MiB. Keep missing
peaks unavailable. Do not select a temperature by cost.
