**Airfoil**

| Output | Input · batch | Warm wins ↑ | Warm Δ ↓ | p99 Δ ↓ | Peak Δ MiB ↓ | Speed rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Value | Direct · 1 | 6/6 | -10.85% | -12.38% | -0.014 | met |
| Value | Rows · 1 | 6/6 | -9.76% | -10.03% | -0.242 | missed (warm target) |
| Value | Dense · 1 | 6/6 | -10.91% | -14.28% | +0.305 | met |
| Value | CSR · 1 | 6/6 | -9.85% | -12.33% | +0.012 | missed (warm target) |
| Value | Rows · 32 | 2/6 | +0.25% | -3.61% | +0.289 | missed (warm target) |
| Value | Dense · 32 | 5/6 | -0.15% | +1.72% | -0.076 | missed (warm target) |
| Value | CSR · 32 | 0/6 | +0.84% | -0.85% | -0.070 | missed (warm target) |

**Spambase**

| Output | Input · batch | Warm wins ↑ | Warm Δ ↓ | p99 Δ ↓ | Peak Δ MiB ↓ | Speed rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Raw · full | Direct · 1 | 6/6 | -10.84% | -10.49% | +0.002 | met |
| Raw · full | Rows · 1 | 6/6 | -10.77% | -9.48% | +0.193 | met |
| Raw · full | Dense · 1 | 6/6 | -9.60% | -8.13% | -0.148 | missed (warm target) |
| Raw · full | CSR · 1 | 6/6 | -7.67% | -5.96% | -0.002 | missed (warm target) |
| Raw · full | Rows · 32 | 0/6 | +0.74% | +0.63% | -0.270 | missed (warm target) |
| Raw · full | Dense · 32 | 0/6 | +3.16% | +3.64% | -0.070 | missed (warm target) |
| Raw · full | CSR · 32 | 0/6 | +3.60% | +4.10% | +0.049 | missed (warm target) |
| Raw · top 1 | Direct · 1 | 6/6 | -11.03% | -12.03% | +0.000 | met |
| Raw · top 1 | Rows · 1 | 6/6 | -11.08% | -10.81% | +0.160 | met |
| Raw · top 1 | CSR · 1 | 5/6 | -10.02% | -8.37% | +0.145 | met |
| Raw · top 1 | Rows · 32 | 0/6 | +1.32% | +6.20% | +0.148 | missed (warm target, p99) |
| Raw · top 1 | CSR · 32 | 0/6 | +1.88% | +0.91% | -0.012 | missed (warm target) |
| Scaled · full | Direct · 1 | 6/6 | -10.10% | -7.03% | +0.160 | met |
| Scaled · full | Rows · 1 | 6/6 | -9.07% | -10.38% | +0.104 | missed (warm target) |
| Scaled · full | Dense · 1 | 6/6 | -8.53% | -8.83% | -0.086 | missed (warm target) |
| Scaled · full | CSR · 1 | 6/6 | -8.13% | -6.91% | +0.064 | missed (warm target) |
| Scaled · full | Rows · 32 | 0/6 | +3.39% | +4.52% | +0.076 | missed (warm target) |
| Scaled · full | Dense · 32 | 1/6 | +2.22% | +4.15% | -0.098 | missed (warm target) |
| Scaled · full | CSR · 32 | 2/6 | +2.79% | +2.86% | +0.131 | missed (warm target) |
| Scaled · top 1 | Direct · 1 | 4/6 | -7.93% | -10.13% | -0.287 | missed (warm target) |
| Scaled · top 1 | Rows · 1 | 6/6 | -10.83% | -7.25% | +0.070 | met |
| Scaled · top 1 | CSR · 1 | 5/6 | -9.64% | -8.13% | -0.273 | missed (warm target) |
| Scaled · top 1 | Rows · 32 | 1/6 | +27.73% | +2.87% | -0.125 | missed (warm regression) |
| Scaled · top 1 | CSR · 32 | 0/6 | +2.68% | -1.60% | +0.256 | missed (warm target) |

**Digits**

| Output | Input · batch | Warm wins ↑ | Warm Δ ↓ | p99 Δ ↓ | Peak Δ MiB ↓ | Speed rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Raw · full | Direct · 1 | 6/6 | -6.40% | -5.11% | -0.117 | missed (warm target) |
| Raw · full | Rows · 1 | 6/6 | -6.60% | -4.79% | -0.078 | missed (warm target) |
| Raw · full | Dense · 1 | 6/6 | -5.44% | -4.14% | -0.066 | missed (warm target) |
| Raw · full | CSR · 1 | 6/6 | -5.52% | -3.24% | -0.088 | missed (warm target) |
| Raw · full | Rows · 32 | 6/6 | -3.69% | -7.29% | +0.121 | missed (warm target) |
| Raw · full | Dense · 32 | 6/6 | -3.69% | -4.93% | +0.008 | missed (warm target) |
| Raw · full | CSR · 32 | 6/6 | -3.35% | -3.43% | +0.041 | missed (warm target) |
| Raw · top 3 | Direct · 1 | 3/6 | +0.66% | -2.29% | +0.041 | missed (warm target) |
| Raw · top 3 | Rows · 1 | 5/6 | -1.22% | +5.20% | +0.336 | missed (warm target, p99) |
| Raw · top 3 | CSR · 1 | 3/6 | +0.20% | -2.87% | +0.033 | missed (warm target) |
| Raw · top 3 | Rows · 32 | 1/6 | +4.56% | +1.81% | -0.119 | missed (warm target) |
| Raw · top 3 | CSR · 32 | 3/6 | +0.62% | +1.87% | +0.043 | missed (warm target) |
| Scaled · full | Direct · 1 | 6/6 | -6.35% | -4.98% | -0.035 | missed (warm target) |
| Scaled · full | Rows · 1 | 6/6 | -5.12% | -4.55% | -0.055 | missed (warm target) |
| Scaled · full | Dense · 1 | 6/6 | -5.53% | -4.31% | -0.021 | missed (warm target) |
| Scaled · full | CSR · 1 | 6/6 | -5.57% | -4.50% | +0.020 | missed (warm target) |
| Scaled · full | Rows · 32 | 6/6 | -3.21% | -3.40% | +0.193 | missed (warm target) |
| Scaled · full | Dense · 32 | 6/6 | -3.45% | -5.29% | +0.014 | missed (warm target) |
| Scaled · full | CSR · 32 | 6/6 | -2.53% | -5.18% | -0.062 | missed (warm target) |
| Scaled · top 3 | Direct · 1 | 5/6 | -1.36% | -0.38% | -0.150 | missed (warm target) |
| Scaled · top 3 | Rows · 1 | 4/6 | -0.85% | +0.63% | +0.035 | missed (warm target) |
| Scaled · top 3 | CSR · 1 | 5/6 | -2.32% | -1.30% | -0.164 | missed (warm target) |
| Scaled · top 3 | Rows · 32 | 0/6 | +1.34% | +1.65% | -0.070 | missed (warm target) |
| Scaled · top 3 | CSR · 32 | 2/6 | +0.52% | +1.48% | +0.086 | missed (warm target) |
