# Seven splits · repeated serving flags

**0 of 14 flags reproduced on both pass builds.** Each comparison uses the same saved models and 64 probe rows. Model loading is outside the request clock. MovieLens keeps the sparse values, columns and offsets. The other inputs are dense.

| Split | Model | Rows | Median p95 µs · original → 002 → 003 | Both? |
|---|---|---:|---:|---|
| MovieLens 100K | XGBoost | 1 | 28.729 → 29.833 → 24.646 | No |
| MovieLens 100K | XGBoost | 64 | 378.187 → 383.688 → 362.813 | No |
| MovieLens 100K | Ridge | 1 | 21.041 → 22.458 → 21.688 | No |
| Housing | XGBoost | 1 | 22.041 → 20.188 → 22.750 | No |
| Housing | XGBoost | 64 | 232.458 → 230.438 → 231.750 | No |
| Housing | Ridge | 1 | 20.000 → 20.688 → 21.666 | No |
| Housing | Ridge | 64 | 20.375 → 17.125 → 22.396 | No |
| Concrete · grouped | Ridge | 1 | 20.834 → 19.646 → 19.355 | No |
| Energy · heating | Ridge | 1 | 20.188 → 43.750 → 21.730 | No |
| Energy · cooling | Ridge | 64 | 25.645 → 30.521 → 20.479 | No |
| Ames · log price | XGBoost | 64 | 379.771 → 364.416 → 359.062 | No |
| ECG5000 | XGBoost | 1 | 22.083 → 32.709 → 22.438 | No |
| ECG5000 | Ridge | 1 | 27.334 → 35.291 → 24.104 | No |
| ECG5000 | Ridge | 64 | 36.375 → 30.292 → 36.250 | No |

Each worker contributes a median over six process p95s per model. For XGBoost the table takes the median of those three seed results. Ridge has one model per split.

## Which comparisons crossed both limits?

Each cell shows **models** passing / **pairs with A first** passing / **pairs with B first** passing for worker A → B. Bold requires a strict majority in all three counts and a passing overall median. The [limits](recurring.md) are +25% and +1 µs per single or +10 µs per batch.

| Split | Model | Rows | Original → 002 | Original → 003 | 002 → 003 |
|---|---|---:|---:|---:|---:|
| MovieLens 100K | XGBoost | 1 | 0/3 · 2/9 · 2/9 | 0/3 · 3/9 · 1/9 | 0/3 · 2/9 · 2/9 |
| MovieLens 100K | XGBoost | 64 | 0/3 · 0/9 · 0/9 | 0/3 · 0/9 · 0/9 | 0/3 · 0/9 · 0/9 |
| MovieLens 100K | Ridge | 1 | 0/1 · 0/3 · 2/3 | 0/1 · 0/3 · 0/3 | 0/1 · 0/3 · 1/3 |
| Housing | XGBoost | 1 | 0/3 · 1/9 · 1/9 | 0/3 · 2/9 · 1/9 | 0/3 · 2/9 · 2/9 |
| Housing | XGBoost | 64 | 0/3 · 0/9 · 0/9 | 0/3 · 0/9 · 0/9 | 0/3 · 0/9 · 1/9 |
| Housing | Ridge | 1 | 0/1 · 1/3 · 1/3 | 0/1 · 1/3 · 1/3 | 0/1 · 1/3 · 1/3 |
| Housing | Ridge | 64 | 0/1 · 0/3 · 1/3 | 0/1 · 1/3 · 1/3 | 0/1 · 1/3 · 0/3 |
| Concrete · grouped | Ridge | 1 | 0/1 · 1/3 · 0/3 | 0/1 · 1/3 · 0/3 | 0/1 · 0/3 · 1/3 |
| Energy · heating | Ridge | 1 | **1/1 · 2/3 · 2/3** | 0/1 · 1/3 · 0/3 | 0/1 · 1/3 · 1/3 |
| Energy · cooling | Ridge | 64 | 0/1 · 0/3 · 2/3 | 0/1 · 0/3 · 1/3 | 0/1 · 0/3 · 1/3 |
| Ames · log price | XGBoost | 64 | 0/3 · 0/9 · 0/9 | 0/3 · 1/9 · 1/9 | 0/3 · 3/9 · 1/9 |
| ECG5000 | XGBoost | 1 | 2/3 · 3/9 · 2/9 | 0/3 · 2/9 · 2/9 | 0/3 · 1/9 · 2/9 |
| ECG5000 | Ridge | 1 | 1/1 · 2/3 · 1/3 | 0/1 · 0/3 · 0/3 | 0/1 · 0/3 · 0/3 |
| ECG5000 | Ridge | 64 | 0/1 · 0/3 · 1/3 | 0/1 · 0/3 · 0/3 | 0/1 · 1/3 · 1/3 |

The last column is descriptive. The two pass builds have identical Python scripts and the same tree serving source. All three contrasts share observations. A miss cannot establish equal speed or explain a slower pass.

## Process spread

Medians (ranges) over all six execution orders. The one-row and batch-64 clocks include Python calls or building a DMatrix. Peaks are worker high-water marks.

| Saved model | Worker | One p95 µs | Batch-64 p95 µs | Peak MiB |
|---|---|---|---|---|
| movies-tree-42 | original | 28.521 (19.917–35.917) | 378.187 (350.833–1770.583) | 7.883 (7.812–8.000) |
| movies-tree-42 | 002 | 28.729 (23.750–49.041) | 387.500 (344.083–654.875) | 7.938 (7.859–8.047) |
| movies-tree-42 | 003 | 23.666 (22.084–121.333) | 371.395 (334.042–678.625) | 7.953 (7.781–8.000) |
| movies-tree-7 | original | 39.438 (22.833–45.542) | 364.875 (350.500–4001.416) | 7.820 (7.812–7.922) |
| movies-tree-7 | 002 | 30.791 (24.833–163.459) | 379.958 (335.166–825.958) | 7.914 (7.875–7.953) |
| movies-tree-7 | 003 | 34.583 (22.041–71.083) | 362.813 (327.083–610.291) | 7.883 (7.812–7.984) |
| movies-tree-123 | original | 28.729 (26.000–69.708) | 380.479 (355.667–615.000) | 7.938 (7.891–7.969) |
| movies-tree-123 | 002 | 29.833 (25.250–56.167) | 383.688 (310.666–598.333) | 7.914 (7.875–8.000) |
| movies-tree-123 | 003 | 24.646 (21.958–51.750) | 353.500 (316.209–570.333) | 7.852 (7.828–7.953) |
| movies-linear | original | 21.041 (18.583–48.791) | 26.312 (16.667–74.958) | 146.023 (145.172–146.625) |
| movies-linear | 002 | 22.458 (15.875–83.292) | 25.209 (18.041–61.584) | 145.703 (145.141–146.188) |
| movies-linear | 003 | 21.688 (15.541–54.667) | 36.146 (17.292–80.666) | 145.852 (145.266–146.312) |
| housing-tree-42 | original | 25.376 (16.542–34.791) | 232.459 (207.875–240.333) | 9.539 (9.469–9.594) |
| housing-tree-42 | 002 | 20.771 (15.917–22.375) | 238.458 (218.667–271.625) | 9.523 (9.484–9.641) |
| housing-tree-42 | 003 | 22.749 (17.500–24.125) | 231.750 (217.125–268.041) | 9.539 (9.469–9.641) |
| housing-tree-7 | original | 18.916 (17.625–25.000) | 229.416 (192.375–267.833) | 9.516 (9.484–9.609) |
| housing-tree-7 | 002 | 19.708 (16.875–38.709) | 230.438 (211.083–245.458) | 9.500 (9.453–9.594) |
| housing-tree-7 | 003 | 20.730 (18.000–23.875) | 232.042 (189.291–257.000) | 9.508 (9.453–9.594) |
| housing-tree-123 | original | 22.041 (17.959–32.916) | 236.500 (185.375–270.917) | 9.453 (9.375–9.531) |
| housing-tree-123 | 002 | 20.188 (17.125–25.792) | 221.938 (182.250–233.167) | 9.516 (9.438–9.562) |
| housing-tree-123 | 003 | 24.355 (16.250–31.833) | 222.896 (213.125–246.375) | 9.578 (9.453–9.625) |
| housing-linear | original | 20.000 (16.583–27.125) | 20.375 (16.291–23.375) | 146.078 (144.984–146.688) |
| housing-linear | 002 | 20.688 (19.459–60.833) | 17.125 (16.042–67.458) | 145.445 (145.188–145.922) |
| housing-linear | 003 | 21.666 (16.791–32.542) | 22.396 (20.542–67.875) | 145.828 (145.672–146.422) |
| mixtures-linear | original | 20.834 (14.416–36.208) | 26.291 (16.417–59.250) | 145.570 (145.078–146.266) |
| mixtures-linear | 002 | 19.646 (17.291–28.875) | 18.417 (16.125–68.583) | 145.578 (144.656–146.562) |
| mixtures-linear | 003 | 19.355 (16.458–25.958) | 24.145 (16.042–66.667) | 145.781 (145.141–146.297) |
| energy_heat-linear | original | 20.188 (18.417–26.166) | 18.979 (18.334–22.958) | 146.141 (145.906–146.953) |
| energy_heat-linear | 002 | 43.750 (18.417–70.291) | 28.812 (18.417–75.333) | 145.758 (144.828–146.562) |
| energy_heat-linear | 003 | 21.730 (16.833–355.916) | 20.480 (17.042–125.542) | 146.273 (145.312–146.516) |
| energy_cool-linear | original | 23.146 (20.334–39.083) | 25.645 (19.167–78.792) | 145.977 (145.609–146.344) |
| energy_cool-linear | 002 | 33.230 (23.792–47.750) | 30.521 (14.666–70.375) | 145.664 (145.438–146.875) |
| energy_cool-linear | 003 | 22.709 (18.167–31.083) | 20.479 (17.875–169.625) | 146.141 (145.391–146.453) |
| ames-tree-42 | original | 22.834 (17.416–27.500) | 379.771 (329.208–449.625) | 8.469 (8.203–8.609) |
| ames-tree-42 | 002 | 24.875 (18.625–50.709) | 364.417 (323.167–379.208) | 8.547 (8.172–8.609) |
| ames-tree-42 | 003 | 20.812 (18.208–31.500) | 359.062 (335.209–445.000) | 8.234 (8.078–8.344) |
| ames-tree-7 | original | 19.479 (14.834–24.083) | 314.542 (302.000–344.292) | 7.844 (7.812–8.078) |
| ames-tree-7 | 002 | 17.396 (14.333–20.917) | 317.604 (274.916–331.042) | 8.031 (7.797–8.281) |
| ames-tree-7 | 003 | 16.729 (15.209–25.000) | 314.375 (272.250–329.250) | 7.836 (7.750–8.031) |
| ames-tree-123 | original | 23.959 (21.208–31.792) | 439.250 (372.959–481.625) | 8.977 (8.609–9.219) |
| ames-tree-123 | 002 | 23.521 (18.500–37.959) | 402.896 (332.667–501.125) | 8.969 (8.703–9.109) |
| ames-tree-123 | 003 | 28.688 (20.375–35.500) | 427.167 (393.958–1215.333) | 8.812 (8.578–9.156) |
| ecg-tree-42 | original | 25.249 (18.959–40.333) | 266.708 (241.459–368.375) | 7.711 (7.625–7.891) |
| ecg-tree-42 | 002 | 35.396 (20.417–48.917) | 303.604 (256.250–437.833) | 8.047 (7.719–8.156) |
| ecg-tree-42 | 003 | 22.438 (18.875–57.250) | 286.208 (266.125–486.208) | 7.914 (7.672–8.031) |
| ecg-tree-7 | original | 22.083 (19.416–48.083) | 279.958 (254.625–444.167) | 7.852 (7.719–8.000) |
| ecg-tree-7 | 002 | 32.709 (18.125–45.791) | 275.333 (266.500–340.834) | 7.961 (7.781–8.141) |
| ecg-tree-7 | 003 | 23.041 (19.541–28.208) | 276.646 (258.708–324.667) | 7.797 (7.750–8.016) |
| ecg-tree-123 | original | 20.437 (17.542–22.333) | 272.334 (255.542–310.833) | 7.664 (7.609–7.797) |
| ecg-tree-123 | 002 | 21.771 (17.250–31.958) | 268.875 (257.708–287.625) | 7.750 (7.609–8.016) |
| ecg-tree-123 | 003 | 20.750 (17.042–30.625) | 276.292 (259.000–342.625) | 7.766 (7.625–7.906) |
| ecg-linear | original | 27.334 (21.292–34.041) | 36.375 (29.833–79.167) | 145.297 (144.859–146.812) |
| ecg-linear | 002 | 35.291 (18.125–55.375) | 30.292 (25.750–63.000) | 145.461 (145.094–146.219) |
| ecg-linear | 003 | 24.104 (20.375–26.666) | 36.250 (30.833–45.458) | 145.797 (145.641–146.125) |

All 324 processes matched their 129 saved probe rows byte for byte, including all five class margins on ECG5000. All 207,360 timed requests count. The other three recurring p95 flags use the [Bike protocol](bike-serving.md).

[Protocol](recurring.md) · [Measurements](recurring.json) · [Reproduction](README.md)
