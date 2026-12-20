# Forest Cover · does request size change decisions on the full test set?

The original study and [pass 001](001.md) both recorded one out-of-tolerance
scikit-learn ridge margin and no changed probe decisions. The earlier
[repeated-row check](../margins.py) found a difference from eight rows
on this host. Extend that diagnostic to distinct requests, exact reference
scores and the entire holdout with **one saved model**.
Do not refit or change the [study tolerance](../../bench-atlas-protocol.md).

* Pin the published hashes for the 108-column encoded test matrix, labels,
  first 64 rows, seven-class float32 model and full-score export. Recreate
  `RidgeClassifier.decision_function` under the original Python, NumPy and
  scikit-learn versions, with one compute thread. Require exact reproduction
  of all exported scores and the original cold, single and batch probes.
* Split the same 64 rows into consecutive requests of 1, 2, 4, 8, 16, 32 and
  64 rows. Compare every margin to the full export. Also evaluate the linear
  expression with NumPy alone. Sum the products and intercept independently
  as exact fractions for all 448 probe margins. Check both float32 and the
  same inputs and parameters widened to float64 **without retraining**.
* Extend the one-row and 64-row paths to all 116,203 test rows, keeping the
  final short batch. Report changed margins, scores outside
  `1e-6 + 1e-5 × abs(reference)`, class decisions and accuracy. Compare
  float64 across shapes too. Exactly rescore every row with a decision
  disagreement, including ties, before interpreting its effect. Compare
  first-maximum class indices as in the supervised study.
* This is a numerical diagnostic, with no timing or model-selection claim.
  Keep only aggregate errors and counts. Agreement on these rows does not
  guarantee identical results on another numerical backend.
