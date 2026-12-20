# Bench Atlas · full streaming references

Frozen before fitting. One independent Python reference per task, one CPU
thread, seed 42, one measured pass per fit, no warmup or test selection.
These establish quality and resource costs, not native TabRivet performance.
Reject pin, shape, split, join or finite-value failures. Keep source order
within streams, no deduplication or resampling. No entity keys supplied
for the CSVs; repeated feature vectors may cross splits.

* **HIGGS**: first 10,500,000 train, final 500,000 test. ROC-AUC ↑ for
  signal. Primary all 28 features; paired low (first 21) and derived (last 7)
  ablations. Clip to ±8, float32, sklearn ReLU MLP (64,32), default Adam,
  512 minibatch, partial_fit in 100k blocks with within-block shuffle.
* **Criteo v2.1**: randomly permute 8:1:1 assignments within each
  treatment × conversion stratum (floor 80% and 90% boundaries). Only
  f0–f11, standardized on fit, clip to ±8. Two averaged logistic SGDs
  (constant step .01, L2 .00001), 100k source blocks. Rank by treated
  minus control probability. Report validation and test separately, no
  selection. AUUC ↑ is trapezoid area from zero over population fraction
  in descending score order, joining complete ties. Gain = cumulative
  treated conversions / total treated minus cumulative control conversions
  / total controls (arm-normalized inverse propensity; no ideal scaling).
  Expected random area = half the final conversion-rate difference.
* **RCV1-v2**: official 23,149 train / 781,265 test; join by document
  key, all 103 topics, no hierarchy correction. Sparse cosine with positive
  centroids truncated to largest 512 term sums per topic before L2
  normalization. Pool three shuffled training-fold out-of-fold scores;
  maximize micro-F1 on global thresholds .01 through .50 by .01 (lowest
  wins ties, inclusive cutoff). Refit on all train. Test micro-F1 ↑ primary,
  macro-F1 ↑ includes all topics (zero for undefined).

## Reproduce

From the repository root with the pinned local Atlas checkout and Python
environment (Python, NumPy, SciPy, pandas and sklearn versions in each JSON):

```sh
../BenchAtlas/.venv/bin/python -B benchmarks/atlas_stream/run.py higgs ../BenchAtlas
../BenchAtlas/.venv/bin/python -B benchmarks/atlas_stream/run.py uplift ../BenchAtlas
../BenchAtlas/.venv/bin/python -B benchmarks/atlas_stream/run.py rcv1 ../BenchAtlas
```

Run serially with assertions enabled. Each run checks the metadata SHA-256
and every compressed size and SHA-256 before fitting, then prints one
aggregate JSON document. Compressed entries follow lexical
filename order (RCV1: test parts 0–3, train, topics). No extracted files.
Criteo reads assignment/outcome for splitting, then streams scaling and
fitting separately, retaining held-out covariates in memory. `strata` rows
are train/validation/test, columns control negative/positive then treated
negative/positive. RCV1 holds sparse labels and reads one vector file at a
time; scoring uses up to 8,192 documents per batch.

`verify_s` covers pin checks. `workload_s` is wall time after verification,
including gzip, parsing, splits, fitting, inference and metrics. `fit_s`
sums in-memory training calls and feature preparation including scaling
or threshold selection (also broken out as `selection_s`). Rows/s measures
in-memory test inference including feature transforms and scoring both arms
or applying the cutoff, excluding metrics, sorting and input loading.
HIGGS shares input and process peak across all three fits. Peak bytes are
the whole process high-water RSS including imports, verification, buffers
and metrics (macOS bytes, Linux KiB converted to bytes). Load is host
one-minute load average before verification and after evaluation, alongside
logical CPU count. Concurrent host activity was uncontrolled; single-run
timings are descriptive, without spread or speedup claims.

## Observed full runs

| Test reference | Quality ↑ | Fit s | Test rows/s | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| HIGGS combined | ROC-AUC 0.811375 | 21.17 | 4,146,927 | 1,158 |
| HIGGS low | ROC-AUC 0.744981 | 22.39 | 3,852,611 | shared |
| HIGGS derived | ROC-AUC 0.783499 | 18.38 | 5,807,901 | shared |
| Criteo conversion | AUUC 0.00106672 | 7.43 | 10,505,434 | 1,335 |
| RCV1-v2 | micro-F1 0.472792 | 0.83 | 71,965 | 902 |

Criteo split: 11,183,672 / 1,397,958 / 1,397,962. Overall treatment
85.00%, conversion 0.2917%. Test expected random AUUC 0.00057465.
Some source blocks had only one arm; skip empty updates and check both
arm totals. RCV1 selected 0.18 on train; test macro-F1 0.376386.
Workload wall times were 191.34 s (all HIGGS variants), 87.68 s and
48.91 s respectively. Host load samples ranged from 11.36 to 36.08
on 18 logical CPUs.

The [native RCV1 replay](native.md) reproduced all 80,470,295 decisions
using the same centroids and threshold. The [three-engine HIGGS pilot](../atlas_higgs/)
keeps a separate validation set and uses a different timing boundary.
