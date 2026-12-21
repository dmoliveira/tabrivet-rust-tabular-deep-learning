# Can a blocked transpose speed up loading wide models?

In [passes 001–004](startup.md), median load time on Fashion-MNIST
and HAR exceeded the sklearn control's load time. These are different
models. Test one part of TabRivet's load
path against itself, using the same 18 saved models on both sides.

## Change under test

On load, the CPU predictor transposes the verified output-major weights
into one row per input. At width 64, successive floats go to addresses
256 bytes apart. Compare the original with **64 input columns at a
time**, writing four adjacent output weights together. The destination
tile occupies at most 16 KiB in the final allocation. Read little-endian
float32 values directly, keeping all checks, file contents, bias and
weight bits, heap sizes, activation and accumulation order.

Limit the change to loading layers with 64 outputs and at least 512
inputs on macOS AArch64. Use `d02c0e89c3179facef6ae2e93b56d29c4de571cd`
for both releases, differing only in `src/model/row.rs` and its tests.
The original `atlas_native` binary has the [pass 004](004.json) digest.
Use Rust 1.100.1 on the Apple M5 Pro, one compute thread and the standard
allocator. Before timing, compare every packed bit with a scalar
transpose for adjacent widths, the input cutoff, tile boundaries, short
last tiles, signed zeros, subnormals and extreme finite values.

## Saved models and inputs

Use the [original main study](../results.json), scalar recipes and seeds
42, 7, 123 within each task. The first two rows exercise the new path.
MovieLens uses two-hot CSR rows with a narrower network. The other
controls fit below the input cutoff.

| Order | Test rows | Inputs → hidden | Score |
|---|---:|---:|---|
| Fashion-MNIST | 10,000 | 1,568 → 64 | Accuracy ↑ |
| HAR | 2,947 | 1,122 → 64 | Macro-F1 ↑ |
| MovieLens 100K | 20,000 | 2,569 → 16 | RMSE ↓ |
| ECG5000 | 4,500 | 280 → 64 | Macro-F1 ↑ |
| Ames | 292 | 416 → 64 | RMSE ↓ |
| Bank | 9,043 | 74 → 64 | Average precision ↑ |

Check split identities, labels, encoded files, 64-row probes, model
sizes and contents. Re-export all **280,692 test rows** across seeds
and releases before timing. Require identical predictions, metrics and
probes. For each `fashion-42` etc. map the key to the model content,
test output and 129-row probe SHA-256 digests in that order. The sorted
compact JSON object must hash to
`1ec4d24b02688601ee2932e5af0eed3894da46ab1c8f09350bd293b8ccee0ad2`.

## Timing and decision

Use the [pass guard](README.md#replay) with a 1,024 MiB sampled group
limit, a 1,024 MiB disk reserve and 900 seconds for collection. Six
blocks in table and seed order. Original first on Fashion seed 42 in
odd blocks; alternate the first release across models, reversing each
pair the next block. Keep all 108 pairs, using fresh processes and
no cache flush. Load includes opening, verification and packing. It
excludes launch and the first call. Report load + first within each
process, worker peak RSS, wall and CPU. After 64 warm-ups per size
retain all 512 rotating single calls and 128 batches per process
(138,240 requests). Use nearest ranks, include zero ticks and require
a resolved p95.

Adopt only if **both** primary tasks save at least **8% and 40 µs**
of load time, with at least five of nine wins in each order and lower
medians on at least two of three seeds. Use the median within-pair
saving over 18 pairs divided by the original median for each task.
Reject if any task's median paired peak grows by more than 0.25 MiB,
or warm p95 grows by both >25% and >1 µs for singles or >10 µs for
batches. Reject any control load increase above both 10% and 40 µs.
Show every result. These clocks cannot isolate transpose time or
measure startup with a cold filesystem cache.
