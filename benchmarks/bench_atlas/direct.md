# How much does the XGBoost call path matter?

Additional protocol frozen after the [main comparison](../bench-atlas-protocol.md).
The Rust binding builds a DMatrix on every request. That avoids prediction
cache hits but also costs time. Measure the CPU **in-place** C API on all
12 prepared tasks plus grouped Concrete, using the same three saved UBJ
prefixes per task. No retraining, seed selection or changes to the earlier
measurements. This comparison measures the sensitivity of the original
result to the serving interface, not a paired speedup between studies.

* One optimized C++17 worker per task, seed and version. Alternate 3.2.0
  and 3.4.1 first, single compute thread, same shared host. Read the first
  64 encoded test rows. Prepare the array descriptors once, before timing,
  like TabRivet's prepared matrices. Dense except the two text tasks and
  MovieLens, which keep their original CSR sparsity. No proxy DMatrix or
  cached prediction handle.
* Time a cold call, warm up 64 times per size, then 512 rotating singles
  and 128 calls on all 64 rows. Include the C API call, output shape check
  and copy to an owned float64 vector (both probabilities for binary).
  Check every returned value **after** the clock, including cold and warm-up
  calls, against the saved Rust tree predictions. Any difference in values,
  shape, model identity or runtime invalidates the timing. Keep failures.
* Report nearest-rank p50, p95, p99 per request and worker peak RSS, with
  per-seed results and medians. Lower is better. Compare each version's
  single and batch p95 with the original paths descriptively. No inference
  about relative performance from different execution dates or host loads.

## Replay

Keep the [original runs](README.md#run-and-inspect) **without** `--compact`
for the 13 tasks. Use the same two wheel directories, a C++17 compiler and
the [XGBoost 3.4.1 C API header](https://github.com/dmlc/xgboost/blob/v3.4.1/include/xgboost/c_api.h).
On macOS, install `libomp` (the dynamic library used by the wheels).
From the repository root:

```sh
"$PY" -B benchmarks/bench_atlas/direct.py runs/atlas/main runs/atlas/direct \
  --header /absolute/path/to/c_api.h \
  --old-xgb runs/atlas/old-xgb --xgb runs/atlas/xgb
```

The output directory must be new. It contains the two local workers,
library links and one aggregate per process. Only `direct.json` is needed
for the [summary](scores.md#in-place-requests).
