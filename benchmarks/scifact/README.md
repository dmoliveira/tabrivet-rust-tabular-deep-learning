# SciFact zero-shot retrieval · protocol v1

Frozen before scoring, TabRivet `7ed8b30`. One configuration, no tuning or
training. This measures BEIR SciFact only. From the repository root, with the
`scifact` example registered and BenchAtlas alongside this checkout:

```sh
cargo build --release --locked --offline -j2 --example scifact
python3 benchmarks/scifact/replay.py target/release/examples/scifact
```

The script verifies the pinned metadata and ZIP, reads them in place, and
writes only a verified aggregate to `runs/tr7ed8b30-beir/v1.json`. Compare
quality and ranking digest with `v1.json` here; costs will vary.

* Use all 5,183 documents (title, space, full abstract) and exactly the
  300 queries in test qrels, in ascending string ID order for each namespace.
  Check the 809 train IDs for split integrity only. Never filter documents by
  query ID, use labels in the worker, or truncate text.
* Split into Unicode alphanumeric runs and lowercase. No stop list or stemming.
  Eighteen documents exceed `SearchIndex`'s 4,096-byte cap. Bijectively
  rename corpus words with the shortest available lowercase base-36 strings
  (length then lexical order), prioritizing frequency in the two longest
  documents by token count, then lexical order. Preserve every occurrence;
  skip unknown query words. This keeps lengths, TF and DF intact. Only
  floating-point addition order depends on the spelling.
* Native sparse `SearchIndex`, BM25 k1=1.2, b=0.75, distinct query words,
  top 100 positive scores, ascending document ID on ties. Independently
  tokenize original strings in Python and score by summing
  `ln((N+1)/(df+0.5)) * 2.2*tf / (tf+0.3+0.9*dl/mean_dl)`.
  Use the codebook only for summation order; round each contribution and
  running sum to f32. Require exact ordered IDs and f32 scores for every
  returned list before reporting. Hash canonical JSON of query IDs and
  ranked (document ID, score bits) pairs.
* Macro-average binary NDCG@10 (primary, log2 discount, ideal capped at
  10), reciprocal rank@10 and recall@10/100 over all test queries. Unjudged
  documents and misses earn zero. Higher is better.
* One release worker, serial, one reusable session. Time document coding
  plus index construction separately from input parsing. Warm once over all
  queries, then three passes in fixed order; require identical results.
  Report pooled nearest-rank p50/p95/p99 over 900 individual raw-query
  calls including coding and search, excluding output copying and checking.
  Process peak RSS covers the Rust worker lifetime including input, mapping,
  construction, scratch and results, excluding Python preparation/oracle.
  Logical index bytes exclude mapping, scratch and allocator overhead.
  Descriptive sample under concurrent load; no speed comparisons.
