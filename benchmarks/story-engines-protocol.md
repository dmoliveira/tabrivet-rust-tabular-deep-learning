# Can three Rust BM25 engines find the same story?

17 December 2026 (Sydney). Freeze before writing or running the adapters.
Compare TabRivet with [Tantivy 0.27.0](https://docs.rs/tantivy/0.27.0/tantivy/)
and the newer [`bm25` 2.3.2](https://docs.rs/bm25/2.3.2/bm25/) on the same
title-only task. Both external crates are MIT licensed. This is an
offline retrieval comparison. It does not test query languages, updates,
distributed search or compatibility between index formats.

## Fixed documents and queries

Reuse the [same-story extraction](story-search-protocol.md#two-archives)
from Fabio Gasparetti’s [UCI News Aggregator](https://doi.org/10.24432/C5F61C),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Of 422,937
original headlines, the prepared windows here have 67,257 and 80,508.
Verify source file identities, title CSV hashes and original story
ordinals against [the published archive](results/native-story-search.json.gz)
(`31e16968931beea9c01a514ab150281e4e992b437be56eb927798fcd7ef9de65`).
Every fifth row is a query. The others, in file order, are the catalog.
The windows are independent catalogs; a title can be newer than its query.
These documents and TabRivet results have appeared before.

| 2014 window | Catalog titles | All queries for quality | Queries per timed process |
| --- | ---: | ---: | ---: |
| June · validation | 53,806 | 13,451 | 256 |
| July–August · test | 64,407 | 16,101 | 256 |

Prepare and finish June first. Run every engine on both windows without
tuning or selection. For timing, keep the entire catalog and take the
middle query of each of 256 equal-width intervals in file order: index
`floor((2j + 1) × queries / 512)` for `j = 0,…,255`. Use the same CSV
writer and `title` header. SHA-256 for these smaller inputs:

* June: `bcfce0afbcec2eeca2410f5473fc61490d499d297f64c710a02295a6842f25f9`
* July–August: `d49949e8a92da2ba8888be37e07bb14364f41ae233da400645f8495775af8235`

## Native scoring, common task

Use a separate locked Rust benchmark package, one release executable
with all three adapters, default features disabled on all engines, one
CPU caller and no parallel query loop. No external search dependency
in the SDK, CLI or offline replay. Use the same CSV parsing, ranked export
and checks in each adapter. No labels, topics, dates, URLs or precomputed
tokens in the worker.

Split on Unicode non-alphanumeric characters **before** lowercasing
each nonempty run. Keep every document, occurrence and stop word.
No stemming. Deduplicate query terms in lexical order. Use `k1 = 1.2`,
`b = 0.75`, disjunctive queries, no boosts or length cutoffs. Keep the
best ten positive finite scores, highest first, smaller original catalog
ID first on ties. Empty and unknown-only queries give empty lists.

* **TabRivet:** `SearchIndex::new` with default BM25, 64 MiB logical
  budget and one reusable `SearchSession`. Use the original f64 formula,
  f32 postings and lexical sums. Require all IDs and score bits to agree
  with the earlier complete BM25 export.
* **Tantivy:** one in-memory segment, insertion-order IDs, raw tokens
  supplied as separate values on one field with frequencies and field
  norms. No stored text, positions or background compression. Single
  segment writer with a 64 MiB sizing input, manual reload and a
  single-thread executor. Verify document, token and vocabulary counts.
  Record how many field lengths change when encoded. Use a Boolean union
  of term queries and native `TopDocs` by score. Check one segment, equal
  scores at the cutoff and insertion-order ties. Keep the engine's f32
  arithmetic, length encoding and scorer order.
* **`bm25`:** custom word tokenizer and native `u64` token embedder.
  Independently check the union of document and query words for hash
  collisions before timing; fail on a collision. Use the public embedder
  fitted to the catalog and `Scorer<u32, u64>`, including empty documents.
  Supply each query word index once with unit value. Use `matches` and
  resolve score ties by ID **before** truncation, including the entire
  tie at tenth place. Include this work in the clock. Keep the crate's
  f32 saturation, IDF, per-occurrence storage and candidate collection.

Use a small shared fixture with repeated words, case, Unicode punctuation,
an empty document, an unknown term and a tie spanning rank ten. Reject
dropped words or changed tie rules. Do not require matching f32 scores
between engines or assume identical rankings.

## Quality and agreement

Primary descriptive endpoint: mean per-query **NDCG@10 ↑** on the full
July–August query set, higher is better. Use the [original relevance
and denominator rules](story-search-protocol.md#quality-and-cost) and
report both MAP conventions. Report the other cutoffs 1, 3 and 5,
equal-story NDCG@10 and query wins, ties and losses against TabRivet.
For agreement, count exact ordered ID lists, equal first choices and
matching score bits at the same ranks and IDs over **all** queries.
Count queries with no relevant title separately. Retain every ID and
score bit, even when a query contributes no ranking metric. This is
descriptive; headlines in the same story are dependent. No superiority
claim from small differences in these previously studied archives.

## Matched costs

Time **building a complete index and answering 256 queries**, not a
steady-state service. Start the operation before reading the title CSVs,
include parsing, tokenization, fitting, index and caller construction,
query preparation, ranking, writing and flushing the same four-column
CSV (`query_index,rank,index,score`). Record build and query/export
intervals separately. Exclude the full quality run, collision and
field-length diagnostics and answer verification. Measure process wall
time and peak resident bytes through exit separately, including cleanup.
Use peak RSS in bytes and MiB for comparison; directory bytes, logical
payload and a writer sizing parameter are not interchangeable memory
limits. Keep missing counters null.

Use fresh processes serially, one discarded warm-up per engine then six
rounds per window. With A = TabRivet, B = Tantivy, C = `bm25`, use ABC for
warm-up, then ABC, BCA, CAB, ACB, CBA, BAC. Use the [build guard](story-filter-isolation.md)
around whole triples, checking before each triple and after each side.
Retry the same order if a competing build is detected. Keep the first
clear triple per slot and the first complete schedule. Verify every
export, including warm-ups, against the corresponding subset of that
engine's full answers. Fail on mismatch. Bind the plan, inputs, build,
answers, clocks and order for offline replay.

Report median operation, build, query/export and wall ms ↓, exit peak
RAM ↓, paired changes (TabRivet minus each external engine before taking
medians) and strict wins. Lower is better for all costs. Do not extrapolate
from the subset to the full workload, single-query latency or other hosts.
