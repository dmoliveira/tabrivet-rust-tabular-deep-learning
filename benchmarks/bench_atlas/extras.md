# Bench Atlas · raw supervised tasks

Call `prepare_extra(name, data, root / name)` for each name in `EXTRAS`.
Use a local Atlas data root and an existing scratch parent; each task directory
must be new. The adapter checks the receipt and archive against frozen byte
counts and SHA-256 pins. Outputs follow [the dense protocol](../bench-atlas-protocol.md):
CSV includes `target`; `.y` contains the same targets as headerless little-endian
float32. `split.json` hashes zero-based source ordinals (train then test for
two-file sources) as ordered little-endian int64.

| ID | Fit / validation / test | Primary | Split |
| --- | ---: | --- | --- |
| adult | 27,676 / 4,885 / 16,281 | ROC-AUC ↑ | UCI files; stratified validation |
| ecg | 425 / 75 / 4,500 | Macro-F1 ↑ | UCR TXT files; constrained stratification |
| energy_heat | 448 / 128 / 192 | RMSE ↓ | Geometry groups, heating Y1 |
| energy_cool | 448 / 128 / 192 | RMSE ↓ | Same groups, cooling Y2 |
| ames | 992 / 176 / 292 | RMSE ↓ | Local random holdout, natural log price |
| mol | 32,901 / 4,113 / 4,113 | ROC-AUC ↑ | Official OGB scaffold indices |

Use seed 42 for scikit-learn random splits and a fixed NumPy `RandomState(42)`
permutation of source-ordered fit rows. Preserve validation and test order.
Reserve 15% of outer training for selection except where OGB supplies validation.
Learn preprocessing on fit only. Overlap counts compare exact predictor rows
by pandas hash, test against fit plus validation and validation against fit.
Retain all rows: Adult has 26 and 5 matches respectively, MolHIV 77 and 67,
and the other tasks zero. Source ordinals are disjoint.

- **Adult:** Use all 14 inputs, including `fnlwgt` as a predictor, with
  unweighted scores. Strip file formatting, map `?` to missing and `>50K` to 1.
  Local `groups.csv` has header `sex,race` and one row per `test.csv` row in
  the same order, without index or labels. Report subgroup support, uncertainty,
  calibration and error rates; this benchmark does not justify individual decisions.
- **ECG5000:** Use 140 waveform values, labels 1–5 shifted to 0–4. Randomly
  assign one of the two rarest-class training beats to each side and stratify
  the other 498 with 74 for validation. Report recall for each class alongside
  five-class macro-F1. Beats from one recording cannot establish patient transfer.
- **Energy:** Read only populated Excel rows. Both tasks use X1–X8 alone.
  Atlas proposes five folds without fixed indices. Use the first unshuffled
  `GroupKFold(5)` split on lexicographically numbered X1–X5 geometries, then
  `GroupShuffleSplit` on training shapes (7/2/3 groups). This is one holdout,
  not a cross-validation mean or two independent datasets.
- **Ames:** Check IDs against the blind ID column only. Split labelled
  `train.csv` 80/20, then randomly split source-ordered training rows.
  Drop `Id`, treat `MSSubClass` as categorical and literal `NA` as missing;
  retain `None` categories. Score `ln(SalePrice)` directly, without adding one.
- **MolHIV:** Keep all three scaffold memberships; 1 means active. Count atoms,
  bonds, mean degree and fixed bins of OGB atom and bond attributes, counting
  each stored bond once. Distinct structures can share these 72 descriptors.
  This is a tabular baseline, not a fingerprint or message-passing model.

**Access and attribution.** Keep archives, derived rows, sidecars and predictions
local. Credit Becker & Kohavi (UCI Adult) and Tsanas & Xifara (UCI Energy
Efficiency), CC BY 4.0. Follow the UCR/UEA ECG5000 archive and OGB/MoleculeNet
HIV source terms and citations in Atlas metadata. Ames requires authorized
Kaggle House Prices competition access and remains subject to its rules.
