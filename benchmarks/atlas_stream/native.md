# Can the Rust index serve 103 labels per article?

Inference-only follow-up to the [RCV1-v2 control](README.md). Freeze before
replay: reuse its full fit set, 512-term training centroids and training-only
threshold 0.18. Keep all 781,265 official test articles and all 103 topics.
No new threshold or model search. Use TabRivet Float32 inverted cosine with
K = 103, positive scores only, inclusive threshold. Empty input predicts
no topics. Compute the reference in SciPy float64. Compare **every** binary
decision. Report discrepancies, micro/macro F1 ↑ and counts even if the
decisions disagree. No native training or speedup claim.

Single Rust worker, one thread, 8,192-row blocks within each of four files.
Time each block once, no discarded warm-up. Count query validation, ranking
and packing decisions as one byte per topic. Exclude pipe transport and CSR
decoding from search time. Report nearest-rank block p50/p95/p99, throughput,
index construction, logical bytes and process high-water RSS. Measure under
concurrent load. From the checkout with the reference dependencies:

```sh
cargo build --locked --release --no-default-features --example atlas_topics
python -B benchmarks/atlas_stream/native.py ../BenchAtlas target/release/examples/atlas_topics
```

The first build stopped before scoring: at least one training centroid
was empty, which the cosine index correctly rejects. Keep a mapping of
nonempty centroids to original topic positions. Inactive columns always
predict false (zero cannot pass 0.18). Count them in all denominators.

## Measured result

**Zero differences in 80,470,295 binary decisions** against the SciPy
reference. Only 101 of 103 topics had nonzero centroids. Both paths
predicted 2,566,801 labels; 1,205,614 matched out of 2,533,178 actual
labels. Micro-F1 was 0.472792 and macro-F1 was 0.376386.

The [Rust run](native.json) processed 73,898 articles/s. Across 98 blocks,
p50 / p95 / p99 were 102.3 / 156.2 / 270.6 ms. The worker peaked at
18.03 MiB, excluding Python. Indexing took 0.83 ms; the index and session
used 778,188 and 4,848 logical bytes, excluding the topic mapping.
