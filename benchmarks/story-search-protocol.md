# Which titles describe the same story?

16 December 2026 (Sydney). Freeze before implementing lexical search.
Compare two native sparse retrieval methods on an **offline archive**.
Given a headline, return up to ten other titles. Is a high-scoring
title about the same event? This is a content recommendation task.
Story membership is a proxy for relevance, not a user rating.

## Two archives

Use the [News Aggregator preparation](news-protocol.md) from
Fabio Gasparetti, [UCI](https://doi.org/10.24432/C5F61C),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Verify the original CSV and first-seen story ordinal hashes. Keep
the chronological filtering, deduplication and document order.
Use June 2014 for validation, July–August for test. These windows
have already been used in the separate topic classification study.

| Window | Rows | Catalog | Queries |
| --- | ---: | ---: | ---: |
| June | 67,257 | 53,806 | 13,451 |
| July–August | 80,508 | 64,407 | 16,101 |

Within each window, withhold every fifth title (one-based rows
5, 10, …) as a query. All other titles form the static catalog.
Titles may predate or postdate the query. This is **not** a forecast.
Fit anew on that window's catalog only. No tuning, labels, topic,
publisher, timestamp, URL, classifier or March–May data in the index.
Keep all queries. Complete and record validation before reading the
test documents. Run both methods on test regardless of validation.

## Two scores

Use the same tokenization as `features::Tfidf`: split on Unicode
non-alphanumeric characters, lowercase each nonempty run. No stop words,
stemming, normalization or minimum frequency. Ignore words absent from
the catalog. `N` includes empty documents. `df` counts documents with
the term, `tf` counts occurrences, `dl` counts all document tokens.

1. **TF-IDF**: add `1 + ln((N + 1)/(df + 1))` per occurrence.
   L2-normalize both document and query over the known words. Check
   against the original sparse `Tfidf` and `mul_sparse_top_k` path.
2. **BM25**: use each distinct query term once. Its document weight is
   `ln(1 + (N - df + 0.5)/(df + 0.5)) × tf × (k1 + 1) / (tf + k1 ×
   (1 - b + b × dl / mean_dl))`. Fix `k1 = 1.2`, `b = 0.75`. Use
   actual lengths, not encoded length buckets.

Form weights in `f64`, then store them as `f32`. Sum products in
`f32` in ascending lexical column order. Return positive scores only,
best first, smaller zero-based catalog ID on ties. Unknown-only or
empty query: empty list. No query belongs to the catalog.

## Quality and cost

**Primary: mean per-query NDCG@10 ↑.** Prefer the larger unrounded
validation score, TF-IDF first on an exact tie. Score binary relevance
by equality of original story IDs. Ideal gain, recall and MAP use
**all** positives in the catalog. Skip only queries with no relevant
catalog row, reporting how many; an empty list for an eligible query
scores zero. Report hit rate, precision (returned length), recall,
MRR, MAP and NDCG ↑ at 1, 3, 5 and 10, plus equal-story mean NDCG@10
and counts of queries improved, tied and worse. These are descriptive
results for two fixed archives; headlines within a story are dependent.

Time the complete single-threaded `text search` CLI, native release
`--no-default-features`, with a 64 MiB logical index budget. Use one
fresh process per method and round. Discard one warm-up per method,
then keep six paired rounds per window, alternating order, TF-IDF
first in round one. Run serially without competing builds or benchmarks.
Keep the first valid collection. Include reading both title CSVs,
building the index, searching and writing the matches. Report median
operation and process wall ms ↓, peak RSS through exit in bytes and
MiB ↓, and paired median differences (BM25 minus TF-IDF). Preserve
unavailable counters as null. Preparation and verification are outside
the clock. No conclusion about warm single-query latency.

Verify every export, including warm-ups, against the corresponding
first output. Archive the plan, binary and file digests, schedules,
logical sizes and measurements, anonymized story ordinals and every
ranked catalog ID and score. Replay all metrics from the lists and
ordinals without access to titles. Keep raw text and story IDs local.
