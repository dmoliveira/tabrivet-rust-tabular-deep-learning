**Airfoil**

| Output | Input · batch | Warm wins ↑ | Warm Δ ↓ | p99 Δ ↓ | Peak Δ MiB ↓ | Speed rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Value | Dense · 1 | 3/6 | +0.01% | -0.68% | +0.086 | missed (warm target) |

**Spambase**

| Output | Input · batch | Warm wins ↑ | Warm Δ ↓ | p99 Δ ↓ | Peak Δ MiB ↓ | Speed rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Raw · full | Direct · 1 | 6/6 | -9.46% | -6.63% | +0.031 | missed (warm target) |
| Raw · full | Rows · 1 | 6/6 | -8.42% | -10.18% | -0.002 | missed (warm target) |
| Raw · full | Dense · 1 | 6/6 | -6.43% | -12.19% | -0.098 | missed (warm target) |
| Raw · full | CSR · 1 | 6/6 | -10.05% | -9.14% | +0.072 | met |
| Raw · full | Rows · 32 | 6/6 | -10.73% | -6.79% | +0.178 | met |
| Raw · full | Dense · 32 | 6/6 | -9.52% | -8.31% | -0.055 | missed (warm target) |
| Raw · full | CSR · 32 | 5/6 | -9.30% | -10.75% | -0.145 | missed (warm target) |
| Raw · top 1 | Direct · 1 | 6/6 | -9.19% | -35.24% | -0.037 | missed (warm target) |
| Raw · top 1 | Rows · 1 | 5/6 | -8.82% | -5.45% | +0.150 | missed (warm target) |
| Raw · top 1 | CSR · 1 | 6/6 | -9.80% | -12.34% | -0.082 | missed (warm target) |
| Raw · top 1 | Rows · 32 | 5/6 | -8.86% | -7.67% | -0.236 | missed (warm target) |
| Raw · top 1 | CSR · 32 | 5/6 | -9.48% | -10.97% | -0.020 | missed (warm target) |
| Scaled · full | Direct · 1 | 6/6 | -10.34% | -10.22% | -0.256 | met |
| Scaled · full | Rows · 1 | 6/6 | -9.62% | -12.98% | +0.080 | missed (warm target) |
| Scaled · full | Dense · 1 | 6/6 | -10.48% | -8.48% | -0.084 | met |
| Scaled · full | CSR · 1 | 6/6 | -9.24% | -5.79% | -0.094 | missed (warm target) |
| Scaled · full | Rows · 32 | 6/6 | -9.66% | -9.03% | -0.014 | missed (warm target) |
| Scaled · full | Dense · 32 | 6/6 | -9.04% | -8.26% | -0.074 | missed (warm target) |
| Scaled · full | CSR · 32 | 6/6 | -7.36% | -15.05% | -0.197 | missed (warm target) |
| Scaled · top 1 | Direct · 1 | 5/6 | -8.78% | -11.80% | +0.068 | missed (warm target) |
| Scaled · top 1 | Rows · 1 | 5/6 | -9.99% | -7.44% | +0.125 | missed (warm target) |
| Scaled · top 1 | CSR · 1 | 6/6 | -9.43% | +24.26% | -0.109 | missed (warm target, p99) |
| Scaled · top 1 | Rows · 32 | 6/6 | -9.90% | -10.24% | -0.027 | missed (warm target) |
| Scaled · top 1 | CSR · 32 | 5/6 | -10.13% | -8.50% | -0.193 | met |

**Digits**

| Output | Input · batch | Warm wins ↑ | Warm Δ ↓ | p99 Δ ↓ | Peak Δ MiB ↓ | Speed rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Scaled · top 3 | Rows · 32 | 3/6 | +0.40% | -3.73% | -0.123 | missed (warm target) |
