# Bench Atlas · six specialized reference workloads

All six pinned editions passed, 79 trial summaries, no execution or score
check failures. **Reference results only**: sklearn Isolation Forest and
K-means, independent online predictors and SciPy-optimized Cox regression.
No native TabRivet measurement. [Frozen methods](protocol.md) ·
[Aggregate evidence](results.json)

| Task · method | Complete input → scored | Quality ↑ mean ± SD | Fit ms | Rows/s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| AnnThyroid · isolation | 7,200 → 1,430–1,440 | AP .3250 ± .0037 | 102 | 95,036 | 159 |
| Shuttle · isolation | 49,097 → 9,820 | AP .9813 ± .0039 | 313 | 127,812 | 168 |
| Electricity · persistence | 45,312 → 44,312 | rolling accuracy .8530 | .265 | 3,762,881 | 110 |
| Electricity · logistic SGD | same | rolling accuracy .7743 | 4.15 | 153,330 | 110 |
| Veterans · Cox | 137 → 137 across folds | C .7133 ± .0203 | 7.20 | 11,890 | 147 |
| Digits · k-means++ | 1,797 → same set | ARI .5175 ± .0375 | 34.8 | 2,344,216 | 167 |
| Digits · random | same | ARI .5131 ± .0433 | 25.4 | 2,355,666 | 167 |
| MNIST · raw | 70,000 → 10,000 | ARI .3654 ± .0312 | 4,718 | 1,609,372 | 1,033 |
| MNIST · PCA 50 | same | ARI .3925 ± .0177 | 1,690 | 610,954 | 1,033 |

* Three anomaly splits each. Full prevalence was 7.42% and 7.15%;
  AnnThyroid had 138 repeated rows, Shuttle none. Zero cross-split matches.
* One chronological stream. Persistence beat SGD by 7.87 percentage points
  over full rolling windows. Worst → final: .792 → .858 and .662 → .773.
  Recovery took 2,875 and 955 steps to **different** initial levels.
  The supplied ARFF already includes normalization and missing-value
  replacement; this tests the delivered sequence, not raw live collection.
* Five Veterans folds, 128 events, nine censored, 1,707 comparable pairs.
  Small-sample software check only.
* Across 30 Digits seeds, the initialization gap was small relative to
  seed variation. On MNIST, PCA led on two of three seeds, with mean
  held-out reconstruction MSE .011501 on [0,1] pixels. Raw seed 42 hit
  the iteration limit; retained as measured. Convergence is unconfirmed.

Apple M5 Pro, one compute thread per sequential worker, concurrent machine
load. Descriptive wall-clock means; no timing repeats or separate warm-up.
Fit includes learned preprocessing. Rows/s covers batch transform and
prediction, or the stream loop including updates after timed warm-up.
Both exclude input decoding, fixed input conversion, scoring and audits.
Peak is whole worker lifetime RSS per dataset, shared across its trials
including libraries, arrays, model and checks; excludes launcher, other
workers and filesystem cache outside the process. No disk dataset copies.
JSON `mean_sd` arrays are [mean, population SD]; singleton SD is zero by
construction. `quality` follows the table.

## Offline replay

From repository root, use an existing Bench Atlas checkout with authorized
raw editions, receipts and documentation. Python 3.11+ on macOS/Linux;
tested package versions in JSON. Both commands accept an optional Atlas
root argument. Redirect replay stdout to a fresh file to retain another run.

```sh
../BenchAtlas/.venv/bin/python -B benchmarks/atlas_special/replay.py
../BenchAtlas/.venv/bin/python -B benchmarks/atlas_special/verify.py
```

Replay checks pinned metadata and raw bytes before fitting. Independent
in-memory checks use tie-block precision, rolling convolution, explicit
censored pairs, contingency pair counts and direct reconstruction error.
`verify.py` audits the committed aggregates, checks raw hashes, OpenML MD5s
and decoded UCI digest, and matches all 60 selected Digits ARIs, inertias
and iteration counts to `docs/digits-crosscheck.json`. It cannot reconstruct
other scores without replay. No individual records or assignments are saved.

## Access and credit

Use [Bench Atlas](https://github.com/dmoliveira/bench-atlas) dataset
metadata for exact source URLs and provider terms. No redistribution of inputs.

* Han et al., [ADBench](https://arxiv.org/abs/2206.09426), binary
  [AnnThyroid and Statlog Shuttle variants](https://github.com/Minqi824/ADBench).
* NSW electricity market, [OpenML 151](https://www.openml.org/d/151).
* Veterans Administration lung cancer trial, [scikit-survival 0.25.0](https://github.com/sebp/scikit-survival/tree/v0.25.0).
* E. Alpaydın and C. Kaynak, [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), scikit-learn
  1.8.0 test subset, standardized for clustering.
* Yann LeCun, Corinna Cortes and Christopher Burges, MNIST,
  [OpenML 554](https://www.openml.org/d/554).
