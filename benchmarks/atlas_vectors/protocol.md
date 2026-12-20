# Full-base retrieval · frozen before scoring

Use the pinned ANN-Benchmarks SIFT1M (1,000,000 × 128) and GloVe-100
(1,183,514 × 100) HDF5 splits in file order. One exhaustive TabRivet
CosineIndex scan per query, no tuning, filtering, deduplication or test
selection. Reject invalid vectors and zero angular norms. Keep all 10,000
queries per edition. Mean Recall@10 ↑ = intersection size with supplied
first ten distinct zero-based neighbors divided by ten. Earlier catalog
row wins equal native scores; no alternate credit for provider boundary
ties. Count equal stored distances at ranks 10/11 and audit misses.

GloVe: f32 coordinates, f64 cosine. SIFT: append squared norm / 1024
to each integral base vector and -512 to each query. Pad bases to norm
1024 with successive integer square roots of remaining squared length
in units of 1/1024; pad queries with zeros. Constant denominator within
query, numerator q·x − ‖x‖²/2: exact L2 order, including ties. Require
exactly representable padding and zero remainder.

Independent check: SciPy float64 cosine / Euclidean full scans for
zero-based queries 0, 1000, …, 9000. Compare ordered native top ten
with stable reference order and check supplied distances for their IDs.
Exercise an artificial cutoff tie. No quality or speed comparison across
machines.

One release run each, two simultaneous Rust callers sharing one index,
eight queries per synchronous search_batch. Warm one batch per caller
before timing. Report nearest-rank p50/95/99 wall latency per batch
(including query preparation), total queries / wall second, build wall
time including lift but excluding input, logical index storage_bytes,
and worker lifetime peak RSS including input. Exclude output, validation
and reference from retrieval timing. Shared host under concurrent load;
descriptive observations, not isolated service latency or speedups.
