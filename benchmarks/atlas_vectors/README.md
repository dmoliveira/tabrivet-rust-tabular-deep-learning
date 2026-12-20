# Bench Atlas vector retrieval

[Frozen protocol](protocol.md) · [SIFT aggregates](sift.json) · [GloVe aggregates](glove.json)
· [Paired memory study plan](memory.md)

The worker exhaustively searches both supplied bases. Only transient pipes
contain predictions; the Python driver checks archive size and SHA-256
against Bench Atlas metadata and writes one aggregate per edition.

| Edition | Recall@10 | Build s | Index bytes | Worker peak RSS bytes | Batch p50 / p95 / p99 ms | QPS |
|---|---:|---:|---:|---:|---:|---:|
| SIFT1M | 0.99935 | 0.578 | 568,000,000 | 1,089,421,312 | 243 / 388 / 505 | 60.246 |
| GloVe-100 | 0.99999 | 0.123 | 482,873,712 | 490,536,960 | 241 / 442 / 625 | 59.165 |

All 20 preselected SciPy full scans matched the ordered native top ten.
All 65 SIFT disagreements had identical distance profiles. GloVe's one
disagreement occurred at its sole stored cutoff tie. A post-run SciPy
full scan of that query put supplied rank 11 ahead of 10 by 1.99e-9 in
cosine distance, indistinguishable at stored f32 precision. Neither
diagnostic changes strict recall. Timing is for two concurrent callers,
1,250 batches of eight per dataset, under variable shared-host load.

## Reproduce offline

From the TabRivet checkout set `ATLAS` to a local Bench Atlas root containing
`data/raw` and `docs/datasets`. Install h5py 3.15.1, NumPy 2.3.5 and
SciPy 1.18.1 into the active Python environment. The measured build used
an isolated example with default features off. The registered example uses
the same source. JSON goes to standard output.

```sh
export ATLAS=${ATLAS:-../BenchAtlas}
cargo build --locked --no-default-features --release -j2 --example atlas_vectors
for name in sift glove; do
  python -B benchmarks/atlas_vectors/run.py "$ATLAS" \
    target/release/examples/atlas_vectors "$name" || exit 1
done
```

To repeat the supplemental GloVe tie check in the same Python environment:

```python
import h5py
import numpy as np
import os
from pathlib import Path
from scipy.spatial.distance import cdist

root = Path(os.environ.get("ATLAS", "../BenchAtlas"))
with h5py.File(root / "data/raw/glove/glove-100-angular/glove-100-angular.hdf5") as f:
    i, = np.flatnonzero(f["distances"][:, 9] == f["distances"][:, 10])
    r = f["neighbors"][i, :11]
    d = cdist(f["test"][i:i+1], f["train"][:], "cosine")[0]
    assert np.array_equal(np.argsort(d, kind="stable")[:10], r[[*range(9), 10]])
    assert np.float32(d[r[9]]) == np.float32(d[r[10]])
    print(d[r[9]] - d[r[10]])
```

Use a fresh Python process for each dataset so `RUSAGE_CHILDREN` measures
only that worker (macOS bytes, Linux KiB converted to bytes). SIFT keeps
the original input during the 140-coordinate lift; GloVe reuses its input
allocation. Logical storage counts f32 coordinates and one f64 norm per row.
The run host was an Apple M5 Pro, 18 logical CPUs, macOS 26.4.1, arm64,
rustc 1.100.1. Load samples are host one-minute averages around each worker.
The SciPy distance check covers the first eleven supplied ranks at each
audit query (absolute error below 0.001 L2 or 0.00001 cosine distance).
Miss diagnostics count queries, including whether the two top tens have
identical sorted float64 distances in the original metric.

## Sources

[ANN-Benchmarks](https://ann-benchmarks.com/) HDF5 editions and reference
neighbors ([Aumüller et al.](https://arxiv.org/abs/1807.05614)):
[SIFT1M](https://ann-benchmarks.com/sift-128-euclidean.hdf5), INRIA TEXMEX
descriptors, and [GloVe-100](https://ann-benchmarks.com/glove-100-angular.hdf5),
Stanford NLP Group ([Pennington, Socher and Manning](https://aclanthology.org/D14-1162/)).
See the providers for data access and terms.
