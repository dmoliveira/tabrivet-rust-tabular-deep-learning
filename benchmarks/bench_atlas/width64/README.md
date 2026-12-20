# Width 64 · the same predictions with fewer memory accesses?

[Decision and measurements](scores.md) · [Frozen protocol](protocol.md) · [Round data](results.json)

The [original comparison](../scores.md#in-place-requests) pointed to
two tasks with relatively expensive batches: random Concrete and Cancer.
Could a change to the inner loop help? For every nonzero input, the
CPU multiplies that value by a row of weights and adds the products to
64 running sums. With a fixed array the compiler knows the size of the
loop. This can keep more of the sums in registers. It can also increase
register pressure.

We compared two Rust builds on exactly the same **validation** inputs,
not the test probes that motivated the experiment. The time includes
returning, consuming and dropping owned predictions. A 64-row cap means
two full requests for 128 Concrete rows but one full and one five-row
request for Cancer. Bank and Ames add wider inputs. These times do not
measure a speedup over XGBoost or a change in training speed.

## Read the evidence

Run `python3 -B benchmarks/bench_atlas/width64/summary.py` from the
repository root to check the published records and regenerate the table
in memory. No access to the datasets or models is needed.

In `results.json`, each case records the fitted matrix, validation
prediction and hidden-vector SHA-256 digests. `heap` counts a warmed
pass; the collector requires both builds to agree. `outer` and `latency`
each contain one excluded warm-up pair, then six measured pairs. Object
key order gives execution order. Arrays contain:

- `outer`: elapsed loop ns, process wall ns and peak resident bytes.
  Divide elapsed time by `calls` for warm ns per request. The peak is
  measured inside the worker after setup, output checks and requests.
- `latency`: nearest-rank p50, p95, p99 in ns per request. Individual
  histograms stay in the local scratch directory.

## Repeat on a compatible host

Use a full history clone, Python 3.12+, Rust 1.100.1 on Apple silicon,
and the [original noncompact study](../README.md#run-and-inspect) for
`concrete cancer bank ames`. All models and `valid.f32` inputs must match
the published digests. Use fresh scratch destinations. Build both workers
before timing. The builder adapts only the input guard and test cases in
both scratch trees, and the two dispatch arms in Fixed.

```sh
scripts=benchmarks/bench_atlas/width64
python3 -B "$scripts/build.py" runs/atlas/build64 generic
python3 -B "$scripts/build.py" runs/atlas/build64 fixed
python3 -B "$scripts/replay.py" runs/atlas/build64 runs/atlas/main runs/atlas/replay64
python3 -B "$scripts/summary.py" --input runs/atlas/replay64/results.json
```

The collector saves each process record before checking its output.
Run outside other local benchmarks. Keep partial records if any check
fails. Each complete collection includes 40 allocation processes, 80
excluded timing processes and 480 measured timing processes.

## Post-decision compatibility check

After deciding on the validation measurements, we ran
[`parity.py`](parity.py) on retained test files. All **83 models**
matched `7ed8b30` byte for byte: **1,633,495 test predictions** including
repeated rows across seeds and recipes. We compared complete float64
exports in batches of up to 512 after checking the input, model content
and reference digests. This check had no latency clock or refitting.

The replay covers every retained 64-unit network in the main and
five follow-up studies, plus dense HIGGS. It excludes the two text
tasks, width-16 MovieLens and the 14 compacted scale fits. To reproduce
it, retain `olist` as well as the main and additional three-seed tasks.
Run the [dense HIGGS replay](../../atlas_higgs/dense.md) without
`--compact`. Build the optimized serving worker as in the
[width comparison](../README.md#compare-32-and-64-hidden-units).

```sh
python3 -B benchmarks/bench_atlas/width64/parity.py \
  "$fixed/target/release/examples/atlas_native" runs/atlas/main \
  runs/atlas/followup runs/atlas/higgs-dense runs/atlas/scratch
```

The [optimized worker](../compact.json) returned
`3c20d1d7eba5615920ef17fbbcba955ee02b8520112e313e984527224ab26f30`.
This digest covers a sorted JSON mapping from study, split and model to
row count, matrix SHA-256, model content SHA-256 and score SHA-256.
The executable digest can differ across rebuilds.
