**Session 1 · All six orders including the previous CLI**

| Test CSV | Probabilities | Output | Wall ms ↓ | Peak MiB ↓ | SVG bytes |
| --- | --- | --- | ---: | ---: | ---: |
| banknote | original | Previous JSON | 12.770 | 7.80 | — |
| banknote | original | JSON | 13.124 | 7.85 | — |
| banknote | original | JSON + SVG | 22.606 | 7.91 | 3258 |
| banknote | scaled | Previous JSON | 31.548 | 7.89 | — |
| banknote | scaled | JSON | 34.113 | 7.91 | — |
| banknote | scaled | JSON + SVG | 32.121 | 7.97 | 3290 |
| letters | original | Previous JSON | 27.183 | 8.28 | — |
| letters | original | JSON | 29.018 | 8.41 | — |
| letters | original | JSON + SVG | 36.847 | 8.44 | 9962 |
| letters | scaled | Previous JSON | 24.234 | 8.45 | — |
| letters | scaled | JSON | 26.947 | 8.45 | — |
| letters | scaled | JSON + SVG | 35.884 | 8.58 | 11065 |

**Session 2 · Three alternating pairs in each order**

| Test CSV | Probabilities | Output | Wall ms ↓ | Peak MiB ↓ | SVG bytes |
| --- | --- | --- | ---: | ---: | ---: |
| banknote | original | JSON | 8.346 | 7.84 | — |
| banknote | original | JSON + SVG | 16.912 | 7.90 | 3258 |
| banknote | scaled | JSON | 10.630 | 7.88 | — |
| banknote | scaled | JSON + SVG | 20.896 | 7.93 | 3290 |
| letters | original | JSON | 40.312 | 8.32 | — |
| letters | original | JSON + SVG | 46.375 | 8.41 | 9962 |
| letters | scaled | JSON | 72.551 | 8.49 | — |
| letters | scaled | JSON + SVG | 77.580 | 8.55 | 11065 |
