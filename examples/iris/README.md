# Iris classification

The three CSV files adapt R. A. Fisher's [Iris dataset](https://archive.ics.uci.edu/dataset/53/iris)
(1936), UCI Machine Learning Repository, [DOI 10.24432/C56C76](https://doi.org/10.24432/C56C76).
The source and these adapted CSV files are available under
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
No endorsement is implied.

We used `bezdekIris.data` from the [UCI archive](https://archive.ics.uci.edu/static/public/53/iris.zip).
Its SHA-256 is `0fed2a99db77ec533a62dc66894d3ec6df3b58b6a8f3cf4a6b47e4086b7f97dc`.
All 150 observations are preserved. Measurements are in centimetres.

We added a header, converted setosa, versicolor and virginica to species IDs
0, 1 and 2, and derived the binary indicator `virginica` from ID 2. Neither
label is a feature. For each species, sort source records by the SHA-256 of
the original nonempty line without a line terminator. Use the first 30 for
training, the following 10 for validation and the remaining 10 for test.
Sort each combined split by the same key. Duplicate records stay together.

Use the test split only after model selection. This small example checks the
workflow. Use the benchmark protocol in the manual for larger comparisons.
