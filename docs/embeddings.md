# Embeddings and importance

An embedding is a list of numbers that describes a row. TabRivet exports
the last hidden layer of a trained model, just before it makes a prediction.
`embed_batch` returns a dense matrix. You can [combine those rows with
sparse interactions](features.md#choose-a-matrix) to build profiles.

## Export row vectors

```sh
tabrivet train examples/wine/classifier.yaml --run runs/wine
tabrivet embed runs/wine/best.safetensors examples/wine/validation.csv \
  -o runs/wine/vectors.csv
```

Expect **35 rows × 16 columns**. `model.width` sets the number of columns.
`embedding_0` through `embedding_15` stay in input row order. Keep the
input IDs alongside the vectors. Labels are optional for `embed`.

Only compare vectors produced by the same fitted model. Rebuild a saved
index when you change the model. A model trained to classify wine can put
similar cultivars close together; that does not make it a general measure
of taste.

## Find similar rows

After [training the book model](ranking.md#recommend-books), look up the
two closest matches to Ada’s query. Only the catalog needs a title column.

```sh
tabrivet neighbors runs/books/best.safetensors examples/shelf/catalog.csv \
  --query examples/shelf/query.csv --item title --top-k 2
```

The query CSV must have one row. The command embeds it, scans the catalog
in batches and returns JSON. Expect *Tides* and *Flight*: both have the
same reader, topic and format as the query. They tie, so the earlier row
comes first. `index` counts from zero, excluding the header. Cosine measures
similarity to the query, while `recommend` orders by predicted preference.

## Reuse a catalog in Rust

```sh
cargo run --locked --release --example neighbors
```

The [source](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/neighbors.rs)
fits the shelf model and compares a query with three new books. For numeric
data use `model.embed(&row)`. For mixed rows use
`model.embed_mixed(&numeric, &categories)`. `ranking::neighbors` accepts
an iterator of finite nonzero vectors and returns `(index, cosine)` pairs.
The index is zero-based. It scans the catalog once and keeps at most k
results. A full scan is exact and costs time proportional to the catalog.

For many lookups on one catalog, keep the vectors and their lengths in
memory. `CosineIndex` takes ownership of an `embed_batch` result and can
reuse a private CPU pool:

```rust,ignore
use tabrivet::{Predictor, Row, ranking::CosineIndex};

fn closest(model: &Predictor, catalog: &[Row<'_>]) -> anyhow::Result<Vec<(usize, f64)>> {
    let index = CosineIndex::from_embeddings(model.embed_batch(catalog)?)?
        .with_threads(4)?;
    let query = model.embed_mixed(&[], &[Some("Ada"), Some("science"), Some("print")])?;
    index.search(&query, 2)
}
```

For multiple batches, `CosineIndex::new` accepts an iterator of vectors.
Each search scans contiguous ranges in parallel on catalogs with at least
256 items. Results keep the same tie order as a serial scan.

## Which inputs matter?

```sh
tabrivet importance runs/wine/best.safetensors examples/wine/validation.csv
```

Start with `baseline`. Each entry in `features` shows what happened when
one input was hidden across all rows. TabRivet replaces a number with its
observed training mean and clears its missing flag. It treats a category as
unseen. It keeps the model fixed.

**Positive `loss_increase` means the model did worse without that feature.**
The score is RMSE, mean Poisson deviance, log loss, pinball loss or `1 − NDCG@10`. A negative
change means the masked model did better on this split. Correlated features
can substitute for one another. This measures sensitivity, not causality
or a per-row attribution.

The command reads the CSV once. It performs one baseline forward pass and
one more per feature for every batch. Start with a representative validation
sample. For ranking, sample complete queries.

## Shuffle one feature at a time

Masking asks what happens if the input disappears. **Permutation importance**
asks what happens if each row receives another row’s value instead. The
model stays fixed. A shuffle moves a numeric value with its missing flag,
or a whole category with all its encoded columns.

```sh
tabrivet train examples/mpg/regression.yaml --run runs/fuel
tabrivet importance runs/fuel/best.safetensors examples/mpg/validation.csv \
  --permutations 10 --seed 42
```

In one Rust CPU run, the original RMSE was 4.17 mpg on 58 validation
cars. Here are the three largest increases:

| Shuffled input | Mean RMSE increase (mpg) | Standard deviation (mpg) |
| --- | ---: | ---: |
| Weight | 3.22 | 0.48 |
| Horsepower | 1.40 | 0.24 |
| Displacement | 0.37 | 0.11 |

`loss_increase` averages over 1–100 shuffles. `stddev` measures variation
between shuffles of the **same sample**. It is not a confidence interval.
Correlated inputs can hide each other’s importance, and shuffling can
create unlikely combinations. In the [training heatmap](analysis.md#read-the-heatmap),
weight and horsepower had a correlation of +0.86.

### Large tables and ranking

- For ordinary rows, `--sample-rows 2000` keeps up to 2,000 rows sampled
  uniformly across the entire file in one pass. The default cap is 65,536
  rows or 64 MiB of encoded values and labels, whichever is smaller.
  Compare `rows_seen` with `baseline.rows`. All shuffles use those same
  baseline rows, even if you change the scoring batch size.
- Ranking always uses complete queries. TabRivet shuffles **within each
  query** and applies the cap to one query at a time. Omit `--sample-rows`.
  A feature shared by all candidates in a query cannot change in this test.
  In [Car Evaluation](ranking.md), price, doors and boot size define the
  query. All three scored zero, while shuffling safety reduced mean
  NDCG@10 by 0.404 across ten shuffles with seed 42.

```rust,ignore
use tabrivet::{PermutationOptions, Predictor};

fn explain(model: &Predictor) -> anyhow::Result<()> {
    let options = PermutationOptions { repeats: 10, seed: 42, sample_rows: None };
    let path = "examples/mpg/validation.csv".as_ref();
    let report = model.permutation_importance(path, 256, options)?;
    for effect in report.features {
        println!("{}: {:+.3}", effect.feature, effect.loss_increase);
    }
    Ok(())
}
```
