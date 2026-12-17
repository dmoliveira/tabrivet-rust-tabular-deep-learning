**MSNBC**

| Output | Input · batch | Warm wins ↑ | Warm Δ ↓ | p99 Δ ↓ | Peak Δ MiB ↓ | Speed rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Solo · top 3 | Direct · 1 | 6/6 | -28.76% | -26.63% | -0.078 | met |
| Solo · top 3 | Rows · 1 | 6/6 | -31.05% | -29.25% | -0.123 | met |
| Solo · top 3 | Dense · 1 | 6/6 | -24.79% | -22.63% | +0.033 | met |
| Solo · top 3 | CSR · 1 | 6/6 | -28.91% | -24.69% | +0.045 | met |
| Solo · top 3 | Rows · 32 | 6/6 | -12.11% | -10.26% | -0.354 | met |
| Solo · top 3 | Dense · 32 | 6/6 | -5.11% | -4.61% | -0.027 | missed (warm target) |
| Solo · top 3 | CSR · 32 | 6/6 | -6.45% | -5.63% | +0.125 | missed (warm target) |
| Solo · top 3 | Rows · 512 | 6/6 | -9.98% | -9.82% | +0.305 | missed (warm target) |
| Solo · top 3 | Dense · 512 | 5/6 | -2.71% | -2.60% | +0.021 | missed (warm target) |
| Solo · top 3 | CSR · 512 | 6/6 | -4.27% | -6.95% | +0.047 | missed (warm target) |
| Mean · top 3 | Direct · 1 | 6/6 | -22.18% | -23.16% | -0.439 | met |
| Mean · top 3 | Rows · 1 | 6/6 | -22.08% | -22.54% | -0.029 | met |
| Mean · top 3 | Dense · 1 | 6/6 | -21.13% | -16.51% | -0.004 | met |
| Mean · top 3 | CSR · 1 | 6/6 | -21.58% | -20.79% | -0.025 | met |
| Mean · top 3 | Rows · 32 | 6/6 | -12.37% | -15.07% | +0.059 | met |
| Mean · top 3 | Dense · 32 | 6/6 | -4.51% | -6.98% | -0.010 | missed (warm target) |
| Mean · top 3 | CSR · 32 | 6/6 | -4.76% | -4.38% | -0.094 | missed (warm target) |
| Mean · top 3 | Rows · 512 | 6/6 | -11.72% | -11.08% | +0.205 | met |
| Mean · top 3 | Dense · 512 | 6/6 | -2.24% | -2.03% | -0.135 | missed (warm target) |
| Mean · top 3 | CSR · 512 | 6/6 | -3.04% | -1.81% | +0.096 | missed (warm target) |

**Spambase**

| Output | Input · batch | Warm wins ↑ | Warm Δ ↓ | p99 Δ ↓ | Peak Δ MiB ↓ | Speed rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Solo · top 1 | Direct · 1 | 6/6 | -13.13% | -28.52% | -0.072 | met |
| Solo · top 1 | Rows · 1 | 6/6 | -16.47% | -30.46% | -0.145 | met |
| Solo · top 1 | Dense · 1 | 6/6 | -33.86% | -34.14% | -0.023 | met |
| Solo · top 1 | CSR · 1 | 6/6 | -31.38% | -31.57% | +0.010 | met |
| Solo · top 1 | Rows · 32 | 6/6 | -1.84% | +0.47% | -0.189 | missed (warm target) |
| Solo · top 1 | Dense · 32 | 6/6 | -2.62% | -12.45% | -0.404 | missed (warm target) |
| Solo · top 1 | CSR · 32 | 5/6 | -1.36% | -14.10% | +0.289 | missed (warm target) |
| Solo · top 1 | Rows · 512 | 4/6 | -1.21% | -2.60% | +0.350 | missed (warm target) |
| Solo · top 1 | Dense · 512 | 6/6 | -2.18% | +13.12% | -0.053 | missed (warm target, p99) |
| Solo · top 1 | CSR · 512 | 6/6 | -2.93% | -1.23% | -0.014 | missed (warm target) |
| Mean · top 1 | Direct · 1 | 6/6 | -8.18% | -16.10% | -0.344 | missed (warm target) |
| Mean · top 1 | Rows · 1 | 6/6 | -8.12% | -15.72% | -0.080 | missed (warm target) |
| Mean · top 1 | Dense · 1 | 6/6 | -14.41% | -12.82% | -0.139 | met |
| Mean · top 1 | CSR · 1 | 6/6 | -21.95% | -26.00% | -0.092 | met |
| Mean · top 1 | Rows · 32 | 5/6 | -0.60% | +1.16% | +0.082 | missed (warm target) |
| Mean · top 1 | Dense · 32 | 4/6 | -0.24% | -0.70% | +0.041 | missed (warm target) |
| Mean · top 1 | CSR · 32 | 0/6 | +0.46% | +3.53% | -0.527 | missed (warm target) |
| Mean · top 1 | Rows · 512 | 2/6 | +0.83% | +0.88% | +0.189 | missed (warm target) |
| Mean · top 1 | Dense · 512 | 2/6 | +0.75% | +0.58% | +0.174 | missed (warm target) |
| Mean · top 1 | CSR · 512 | 0/6 | +1.93% | +3.13% | +0.631 | missed (warm target) |
| Scaled · top 1 | Direct · 1 | 6/6 | -17.00% | -15.89% | +0.510 | met |
| Scaled · top 1 | Rows · 1 | 6/6 | -18.44% | -16.27% | +0.107 | met |
| Scaled · top 1 | Dense · 1 | 6/6 | -14.56% | -21.10% | -0.230 | met |
| Scaled · top 1 | CSR · 1 | 6/6 | -17.99% | -15.74% | -0.307 | met |
| Scaled · top 1 | Rows · 32 | 6/6 | -6.14% | -8.67% | +0.268 | missed (warm target) |
| Scaled · top 1 | Dense · 32 | 6/6 | -7.15% | -5.26% | -0.105 | missed (warm target) |
| Scaled · top 1 | CSR · 32 | 6/6 | -8.24% | -5.95% | -0.287 | missed (warm target) |
| Scaled · top 1 | Rows · 512 | 6/6 | -5.28% | -6.10% | +0.119 | missed (warm target) |
| Scaled · top 1 | Dense · 512 | 6/6 | -7.82% | -6.04% | -0.148 | missed (warm target) |
| Scaled · top 1 | CSR · 512 | 6/6 | -7.36% | -6.13% | +0.818 | missed (warm target) |

**Digits**

| Output | Input · batch | Warm wins ↑ | Warm Δ ↓ | p99 Δ ↓ | Peak Δ MiB ↓ | Speed rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Solo · top 3 | Direct · 1 | 6/6 | -8.04% | -7.72% | -0.125 | missed (warm target) |
| Solo · top 3 | Rows · 1 | 6/6 | -7.82% | -8.62% | -0.504 | missed (warm target) |
| Solo · top 3 | Dense · 1 | 6/6 | -6.85% | -7.30% | +0.189 | missed (warm target) |
| Solo · top 3 | CSR · 1 | 6/6 | -7.25% | -7.47% | +0.211 | missed (warm target) |
| Solo · top 3 | Rows · 32 | 6/6 | -1.43% | -1.43% | -0.057 | missed (warm target) |
| Solo · top 3 | Dense · 32 | 6/6 | -1.84% | -5.20% | -0.373 | missed (warm target) |
| Solo · top 3 | CSR · 32 | 6/6 | -1.26% | -2.51% | -0.354 | missed (warm target) |
| Solo · top 3 | Rows · 512 | 4/6 | -0.10% | -0.78% | +0.000 | missed (warm target) |
| Solo · top 3 | Dense · 512 | 4/6 | -0.61% | -0.82% | +0.645 | missed (warm target) |
| Solo · top 3 | CSR · 512 | 6/6 | -0.65% | -0.02% | +0.199 | missed (warm target) |
| Mean · top 3 | Direct · 1 | 6/6 | -3.58% | -2.72% | +0.082 | missed (warm target) |
| Mean · top 3 | Rows · 1 | 6/6 | -5.51% | -3.07% | +0.281 | missed (warm target) |
| Mean · top 3 | Dense · 1 | 6/6 | -7.47% | -6.06% | +0.021 | missed (warm target) |
| Mean · top 3 | CSR · 1 | 6/6 | -6.22% | -5.66% | -0.066 | missed (warm target) |
| Mean · top 3 | Rows · 32 | 0/6 | +1.08% | -6.10% | +0.111 | missed (warm target) |
| Mean · top 3 | Dense · 32 | 0/6 | +1.71% | +0.92% | +0.000 | missed (warm target) |
| Mean · top 3 | CSR · 32 | 2/6 | +1.18% | +2.93% | +0.080 | missed (warm target) |
| Mean · top 3 | Rows · 512 | 1/6 | +0.97% | +1.35% | +0.008 | missed (warm target) |
| Mean · top 3 | Dense · 512 | 1/6 | +1.31% | -0.01% | -0.037 | missed (warm target) |
| Mean · top 3 | CSR · 512 | 2/6 | +0.89% | +3.36% | +0.094 | missed (warm target) |
| Scaled · top 3 | Direct · 1 | 5/6 | -9.64% | -7.79% | +0.242 | missed (warm target) |
| Scaled · top 3 | Rows · 1 | 6/6 | -15.60% | -7.86% | -0.006 | met |
| Scaled · top 3 | Dense · 1 | 6/6 | -10.02% | -8.00% | +0.045 | met |
| Scaled · top 3 | CSR · 1 | 6/6 | -9.71% | -7.30% | +0.152 | missed (warm target) |
| Scaled · top 3 | Rows · 32 | 6/6 | -10.58% | -10.60% | +0.129 | met |
| Scaled · top 3 | Dense · 32 | 6/6 | -16.32% | -10.70% | +0.051 | met |
| Scaled · top 3 | CSR · 32 | 6/6 | -10.73% | -9.49% | -0.182 | met |
| Scaled · top 3 | Rows · 512 | 6/6 | -8.65% | -12.70% | -0.139 | missed (warm target) |
| Scaled · top 3 | Dense · 512 | 6/6 | -10.44% | -11.66% | +0.178 | met |
| Scaled · top 3 | CSR · 512 | 6/6 | -8.89% | -29.21% | -0.555 | missed (warm target) |
