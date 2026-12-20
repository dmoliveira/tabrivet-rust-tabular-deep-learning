Explicit weights → automatic group counts. Δ is automatic minus explicit
within each pair. Score and wall times are in milliseconds, peak RSS in MiB.

| Test | Rows | Score ms | Δ ms | Wall ms | Δ ms | Peak MiB | Δ MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Housing | 4,128 | 1.153 → 2.150 | +0.990 | 8.917 → 9.895 | +0.961 | 3.934 → 3.961 | +0.031 |
| Concrete · random | 206 | 0.214 → 0.338 | +0.126 | 7.717 → 7.651 | +0.058 | 3.930 → 3.961 | +0.031 |
| Concrete · grouped | 195 | 0.210 → 0.313 | +0.101 | 7.384 → 7.596 | -0.062 | 3.930 → 3.961 | +0.031 |

Range of paired changes across the 12 files per test, after combining
both orders for each file:

| Test | Δ score ms | Δ wall ms | Δ peak MiB |
|---|---:|---:|---:|
| Housing | +0.832 to +1.274 | -0.689 to +2.189 | -0.016 to +0.117 |
| Concrete · random | +0.068 to +0.176 | -0.556 to +0.816 | -0.008 to +0.070 |
| Concrete · grouped | +0.060 to +0.122 | -0.261 to +1.135 | +0.000 to +0.055 |
