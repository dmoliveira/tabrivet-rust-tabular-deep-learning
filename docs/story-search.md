# Find matching headlines

A reader searches for **Harbor lighthouse**. Should you show a long
headline with both words, or a short one with just *lighthouse*?
Two common ways to rank text give different answers.

<img class="tr-cover" src="assets/story-search.webp" width="1200" height="400" alt="An orange bird follows a thread from a lighthouse sketch to a second picture of the same lighthouse in a news archive.">

## Try three queries

Start with six invented titles. The only column you need is `title`.
The first data row has index **0**.

```csv
{{#include ../examples/harbor/catalog.csv}}
```

Run these commands from the repository root. Use a new path for each
output. If you followed the [quickstart](quickstart.md#which-headline-comes-first),
you already have `runs/harbor.csv`.

```sh
{{#include ../design/start.txt:story}}
cargo tabrivet text search examples/harbor/catalog.csv --query examples/harbor/queries.csv --text title --top-k 2 --method tfidf -o runs/cosine.csv
```

| Query | BM25, the default | TF-IDF cosine |
| --- | --- | --- |
| Harbor lighthouse | **0** (1.366916), 1 (1.264812) | **1** (0.540298), 0 (0.488611) |
| Ferry | **2** (1.112357), 4 (1.112357) | **2** (0.559022), 4 (0.535506) |
| Orchard | No match | No match |

**Read across the first row.** BM25 rewards the two matching words in
the repair story. Cosine gives *Lighthouse tours* the edge: much more
of that short title is about the query. Compare positions across methods,
not the size of the scores. Neither score is a probability.

The CSV columns are `query_index,rank,index,score`. Both indices start
at zero and rank starts at one. The two ferry stories tie under BM25,
so the earlier row comes first. No title mentions *Orchard*. There is
no placeholder in the CSV: the JSON report counts it in `empty_lists`.
Keep the original query order when joining results back to your data.
Indices count CSV records. Blank lines are skipped. In a single-column
file, write `""` to keep an empty title in its original position.

**Looking for related articles?** Omit `--query`. Each catalog row
becomes a query, and its own ID is excluded **before** selection.
Identical titles on other rows are still eligible. Passing the same
file explicitly as `--query` allows self-matches.

```sh
cargo tabrivet text search examples/harbor/catalog.csv --text title --top-k 2 -o runs/related-titles.csv
```

## Reuse the index in Rust

`cargo run --locked --no-default-features --example story_search`
runs [the full example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/story_search.rs)
offline. It tries default BM25 first, then reads the second method and
the shared limits from `examples/harbor/search.yaml`:

```yaml
{{#include ../examples/harbor/search.yaml}}
```

Build once per catalog and method. Share the index across threads
and give each caller its own session.

```rust,ignore
{{#include ../examples/story_search.rs:search}}
```

`session.search(text, k)?` returns borrowed `(u32, f32)` pairs, ordered
by decreasing score. Use `.to_vec()` to keep them across calls.
To hide articles the reader already opened, pass sorted, distinct IDs:

```rust,ignore
let next = session.search_excluding("Harbor lighthouse", &[0], 2)?;
// BM25 fills both places: Lighthouse tours, then Harbor ferry returns.
assert_eq!((next[0].0, next[1].0), (1, 2));
```

Use `SearchIndex::try_new` for a fallible iterator. For files,
`settings.search_csv(catalog, queries, text, output)` returns
counts, input SHA-256 fingerprints, settings and logical index size.
`queries` is `Some(path)` for a separate file or `None` to exclude
self-matches. The CLI and SDK publish a new CSV only after a complete scan.

## How the scores work

Split each title into Unicode letters and numbers, then lowercase
each run. Keep common words and accents. There is no stemming:
`tour` does not match `tours`. Only catalog words get columns.
Each column points to a list of the titles containing that word.

* **BM25** adds one contribution per distinct known query word.
  Rare words count more. Repetition in a title helps less and less.
  `--k1 1.2` controls that saturation; zero ignores repeats and length.
  `--b 0.75` adjusts for title length; zero disables the adjustment,
  one uses the full ratio to the mean. `k1` must be finite and
  nonnegative, `b` between zero and one.
* **TF-IDF** multiplies the number of occurrences by a rarity weight,
  then scales each nonempty vector to length one. It does this for
  both titles and queries, so repeating one of several query words
  can change their order. The dot product gives the cosine.

For a term found in `df` of `N` titles, `tf` times in a title of
length `dl`, the [exact formulas](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/6a337c0/benchmarks/story-search-protocol.md#two-scores)
use natural logarithms. Empty rows count toward `N` and the mean
length. The builder computes weights in `f64` and stores them as `f32`.
The search adds products in alphabetical column order in `f32`.
Only positive scores qualify. Ties prefer smaller catalog IDs.

## Bring your own weights

`index.terms()` and `index.postings()` expose the vocabulary and a
[sparse matrix](features.md#choose-a-matrix) with one row per term
and one column per title. A search reads only the posting lists of
the query words. It never builds a query × catalog score matrix.

```rust,ignore
let mut scores = index.postings().search_session();
let row = session.encode("Harbor lighthouse")?;
let hits = scores.search_excluding(row, &[0], 2)?;
```

Use `CsrMatrix::search_session()` on any feature × item matrix.
`matrix::SparseSearch` accepts a slice of `(u32, f32)` pairs with
increasing feature IDs and finite, nonzero weights. If you already
have item × feature rows, transpose once before serving queries.
The same [block selection](shelves.md#why-can-we-skip-a-shelf)
also powers [hybrid recommendations](indexing.md).

## Set a budget

| Limit | What it covers |
| --- | --- |
| `--top-k 10` | 1 to 65,536 matches per query. A short list stays short. |
| `--max-index-mib 64` | Logical vocabulary, offsets, posting pairs and any query IDF weights. |
| 100,000 words | Distinct catalog terms. At least one word is required. |
| 4,096 / 256 bytes | Raw UTF-8 bytes per text / bytes per lowercased word, even for unknown words. |

The 64-bit example uses **800 bytes** for BM25 and **928 bytes**
for TF-IDF. The extra 128 bytes are 16 query weights of eight bytes each.
`index.storage_bytes()` measures this logical size. **Peak process RAM**
also includes temporary counts, the dictionary under construction,
unused vector capacity and the session. A separate eight-byte-per-title
length array must fit the same budget on its own. Each session uses up
to 4 MiB of direct lookup slots, switching to a sparse map above
1,048,576 titles, plus buffers that grow with the matches.
