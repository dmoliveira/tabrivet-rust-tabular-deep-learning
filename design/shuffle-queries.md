**One thread**

| Data | Inputs tested | Row ms ↓ | Query ms ↓ | Paired Δ ms | Faster | Peak MiB ↓ · row → query |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cars | 6 singles | 5.665 | 5.505 | +0.004 | 3/6 | 8.00 → 8.09 |
| cars | 4 groups | 5.574 | 5.491 | +0.047 | 3/6 | 8.04 → 8.10 |
| cars | Context only | 3.640 | 3.539 | +0.177 | 3/6 | 7.98 → 7.95 |
| retail | 6 singles | 829.289 | 818.068 | -11.397 | 4/6 | 8.19 → 8.27 |
| retail | 3 groups | 602.884 | 602.621 | -0.715 | 3/6 | 8.20 → 8.25 |
| retail | Context only | 123.457 | 114.064 | -10.860 | 6/6 | 7.94 → 7.94 |
| msweb | 8 singles | 7649.128 | 7426.968 | -99.443 | 5/6 | 8.32 → 8.36 |
| msweb | 3 groups | 3824.804 | 4994.689 | +250.952 | 1/6 | 8.31 → 8.38 |
| msweb | Context only | 1468.157 | 1281.371 | -143.181 | 4/6 | 8.09 → 8.00 |
| wide | 4 singles | 276.075 | 197.205 | -76.280 | 6/6 | 8.88 → 8.91 |
| wide | 5 groups | 374.891 | 299.260 | -76.167 | 6/6 | 8.91 → 8.92 |
| wide | Context only | 97.604 | 27.210 | -70.280 | 6/6 | 8.77 → 8.72 |

**Four threads**

| Data | Inputs tested | Row ms ↓ | Query ms ↓ | Paired Δ ms | Faster | Peak MiB ↓ · row → query |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cars | 6 singles | 4.617 | 4.494 | -0.215 | 4/6 | 8.27 → 8.33 |
| cars | 4 groups | 4.634 | 4.601 | +0.037 | 3/6 | 8.27 → 8.31 |
| cars | Context only | 2.936 | 2.837 | -0.198 | 4/6 | 8.23 → 8.17 |
| retail | 6 singles | 935.398 | 949.369 | +25.967 | 3/6 | 8.66 → 8.73 |
| retail | 3 groups | 743.536 | 740.107 | -10.890 | 4/6 | 8.65 → 8.73 |
| retail | Context only | 152.055 | 133.853 | -17.842 | 6/6 | 8.21 → 8.22 |
| msweb | 8 singles | 9905.016 | 11147.317 | +1350.495 | 1/6 | 8.76 → 8.86 |
| msweb | 3 groups | 7773.455 | 4889.768 | -854.991 | 5/6 | 8.78 → 8.80 |
| msweb | Context only | 1491.233 | 1279.710 | -146.977 | 6/6 | 8.41 → 8.30 |
| wide | 4 singles | 851.068 | 651.621 | -218.209 | 5/6 | 9.16 → 9.16 |
| wide | 5 groups | 1312.458 | 1038.608 | -244.559 | 5/6 | 9.19 → 9.16 |
| wide | Context only | 292.497 | 92.161 | -201.579 | 6/6 | 9.03 → 8.93 |

**Four threads · Web repeat**

| Data | Inputs tested | Row ms ↓ | Query ms ↓ | Paired Δ ms | Faster | Peak MiB ↓ · row → query |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| msweb | 8 singles | 11983.746 | 12409.681 | -77.146 | 3/6 | 8.74 → 8.84 |
| msweb | 3 groups | 6108.830 | 5941.225 | -224.519 | 4/6 | 8.75 → 8.83 |
| msweb | Context only | 821.644 | 703.998 | -141.949 | 4/6 | 8.52 → 8.39 |

**One thread · Web repeat**

| Data | Inputs tested | Row ms ↓ | Query ms ↓ | Paired Δ ms | Faster | Peak MiB ↓ · row → query |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| msweb | 8 singles | 7425.363 | 7231.662 | -115.531 | 5/6 | 8.24 → 8.33 |
| msweb | 3 groups | 2908.264 | 2918.724 | +9.056 | 2/6 | 8.27 → 8.33 |
| msweb | Context only | 419.909 | 372.765 | -43.393 | 6/6 | 8.12 → 8.01 |
