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

## Inspect a shared ensemble

Run from the repository root with the native CPU build. This uses the
same training and validation rows as `multiclass.toml`. The new
[`shared.yaml`](shared.yaml) sets `model.shared_members: 3`.

```sh
cargo tabrivet train examples/iris/shared.yaml --run runs/petals
cargo tabrivet predict runs/petals/best.safetensors examples/iris/validation.csv -o runs/petals/mean.csv
cargo tabrivet predict runs/petals/best.safetensors examples/iris/validation.csv --member 0 -o runs/petals/first.csv
cargo tabrivet evaluate runs/petals/best.safetensors examples/iris/validation.csv --group-by petal_width --group-chart runs/petals/widths.svg
cargo run --locked --no-default-features --example shared -- runs/petals
```

The [Rust example](../shared.rs) checks all 90 validation probabilities
against the three members and compares both exports with the SDK. It
also checks the overall report and each of 12 petal widths using the
unrounded means. Open `widths.svg`: the model got two of three flowers
right at **1.5 cm**, and missed the only flower at **1.6 cm**. Try
[flower 13](../../docs/ensemble.md#train-three-members-together) to see
why averaging can still give the wrong answer. Run `cargo notebooks petals`
for a [side-by-side comparison](../../notebooks/petals.ipynb) with three
independent networks.
