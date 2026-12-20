# Forest Cover · does batch size change the predicted class?

One-row and 64-row requests disagreed on **0 of 116,203 rows** with float32 and **0** after widening to float64. The model, inputs and row order were fixed. No retraining or latency comparison.

The original full export and all 129 saved probe outputs reproduced exactly. The tables compare each path against that float32 export. Outside means the absolute difference exceeded `1e-6 + 1e-5 × abs(reference)`. Scores are ridge margins, not probabilities. Argmax picks the first class in a tie.

| Path | Changed margins | Outside | Max abs Δ | Changed classes | Correct | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| export | 0 | 0 | 0 | 0 | 81,329 | 0.6998873 |
| single32 | 466,803 | 4,086 | 6.31809e-06 | 0 | 81,329 | 0.6998873 |
| batch32 | 0 | 0 | 0 | 0 | 81,329 | 0.6998873 |
| single64 | 813,421 | 34 | 1.8618e-06 | 0 | 81,329 | 0.6998873 |
| batch64 | 813,421 | 34 | 1.8618e-06 | 0 | 81,329 | 0.6998873 |

Each path scored 813,421 margins. Batch paths kept the final 43 rows. Comparing singles directly with batches, 4,086 float32 and 0 float64 margins were outside tolerance. The maximum differences were 6.31809e-06 and 1.96509e-14, respectively.

## First 64 rows · seven classes each

NumPy alone reproduced scikit-learn for every shape below. The last column compares the result with the exact sum of the saved intercept and 108 products, accumulated as fractions.

| Precision | Rows per call | Changed margins | Outside | Max abs Δ vs export | Max abs error vs exact |
|---|---:|---:|---:|---:|---:|
| float32 | 1 | 252 | 1 | 2.25008e-06 | 2.68815e-06 |
| float32 | 2 | 171 | 1 | 2.25008e-06 | 2.68815e-06 |
| float32 | 4 | 171 | 1 | 2.25008e-06 | 2.68815e-06 |
| float32 | 8 | 0 | 0 | 0 | 1.25391e-06 |
| float32 | 16 | 0 | 0 | 0 | 1.25391e-06 |
| float32 | 32 | 171 | 1 | 2.25008e-06 | 2.68815e-06 |
| float32 | 64 | 0 | 0 | 0 | 1.25391e-06 |
| float64 | 1 | 448 | 0 | 1.25391e-06 | 8.42338e-15 |
| float64 | 2 | 448 | 0 | 1.25391e-06 | 8.42338e-15 |
| float64 | 4 | 448 | 0 | 1.25391e-06 | 8.42338e-15 |
| float64 | 8 | 448 | 0 | 1.25391e-06 | 2.5392e-15 |
| float64 | 16 | 448 | 0 | 1.25391e-06 | 2.5392e-15 |
| float64 | 32 | 448 | 0 | 1.25391e-06 | 2.5392e-15 |
| float64 | 64 | 448 | 0 | 1.25391e-06 | 2.5392e-15 |

Python 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5, Darwin arm64. These results describe one host and one saved classifier. A successful 64-row decision check alone cannot establish full-test agreement.

[Protocol](margins.md) · [Measurements](margins.json) · [Reproduction](README.md)
