# A movie review and two bowls of soup

Run from the checkout with new output paths. All 46 sentences here are
invented. **32** product and movie reviews teach each classifier; the
next **8** choose a checkpoint. The **6** restaurant sentences in
`new.csv` are examples to edit, not a benchmark.

```sh
cargo tabrivet text check examples/reviews/triples.yaml
cargo tabrivet text train examples/reviews/triples.yaml -o triples.safetensors
cargo tabrivet text inspect triples.safetensors
cargo tabrivet text evaluate triples.safetensors examples/reviews/validation.csv --reliability confidence.svg
cargo tabrivet text evaluate triples.safetensors examples/reviews/grouped.csv --group-by focus --group-chart focus.svg
cargo tabrivet text predict triples.safetensors examples/reviews/new.csv -o dishes.csv
cargo tabrivet text embed triples.safetensors examples/reviews/new.csv -o vectors.csv
cargo tabrivet text predict triples.safetensors examples/reviews/new.csv --with-embeddings -o both.csv
cargo run --locked --no-default-features --example load_text -- triples.safetensors "Delightful soup" "Disappointing soup" "Delightful soup"
```

The last command scores three messages in a [reusable Rust session](../../docs/messages.md).
The first and last predictions agree. The middle message gets its own score.

The first two rows are `Delightful soup` and `Disappointing soup`.
Look at `p_positive`: **94.01%** vs **3.14%**. Both adjectives are new,
but each shares three-character sequences with a familiar word.
Class probabilities follow the label order in `triples.yaml`.
[Check the model](../../docs/bundles.md) for 84 words, 349 triples and
868 parameters, then try `cargo run --locked --no-default-features --example load_text -- triples.safetensors "Delightful soup"`.
`vectors.csv`
contains the two raw class scores. Set `hidden: 32` to export 32
post-ReLU activations instead. `both.csv` contains the columns of
`dishes.csv` followed by those of `vectors.csv`, in one pass.

`text evaluate` scores exactly the probabilities you can export. Open
`confidence.svg` to see how often the most confident predictions were
right. Eight rows make a small demonstration; use a fresh labeled sample
to check a model you plan to deploy.

`grouped.csv` is the same six rows as `new.csv` with a `focus` column.
Open `focus.svg` to [compare the two topics](../../docs/groups.md#six-reviews).
The model got all four dish reviews right but missed one of the two that
also mention service.

## Find an earlier review

```sh
cargo tabrivet text train examples/reviews/hidden.yaml -o hidden.safetensors
cargo run --locked --no-default-features --example review_neighbors -- hidden.safetensors
```

The [example](../review_neighbors.rs) indexes training sentences
with `session.embed_one`. For each new message, it uses one call to
`session.predict_with_embedding` to get the probabilities and a vector
for a [cosine search](../../docs/text-pair.md#search-past-reviews).
The classifier learned to separate positive from negative sentences,
so a near neighbor may discuss a different subject.

## Which word changed the prediction?

```sh
cargo tabrivet text train examples/reviews/words.yaml -o words.safetensors
cargo tabrivet text explain words.safetensors examples/reviews/new.csv --class positive -o effects.csv
```

In row 5, removing `slow` raises the probability from **60.73% to
82.11%**. The effect of keeping it is **−21.38 percentage points**:
`100 × (baseline − masked)`. Each deletion starts from the complete
input. In the richer model, deleting a word column leaves its character
columns active. To change the text itself, edit a copy of `new.csv`
and predict again.

Neither soup has a known whole word. Both now get **50.37%** from the
biases alone. An empty `feature` field marks such a row in `effects.csv`.

## Bring your own CSV

Copy a recipe and edit `data.train` and `data.validation`. Relative
paths start beside the YAML or TOML file. Give each split a header and
one column of text and one of exact class labels. Put every class in
training. Keep related documents together when splitting: distinct files
can still contain the same sentence. The prediction CSV needs only text.

`text check` reports class counts, unmatched rows, matrix sizes and fit
buffers. `lookup_bytes` counts the extra table for finding terms: 672 bytes
for these 84 words or 3,464 bytes for 433 words and triples. The strings
and the matrix have separate costs.

`min_df` counts training documents, so repeating a word inside a
document cannot raise its frequency. Training saves the earliest pass with
the lowest validation log loss ↓. All commands report elapsed time and
peak process RAM where supported.
