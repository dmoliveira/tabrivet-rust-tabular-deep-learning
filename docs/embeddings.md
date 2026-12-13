# Embeddings and importance

An embedding is a list of numbers that describes a row. TabRivet exports
the last hidden layer of a trained model, just before it makes a prediction.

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
