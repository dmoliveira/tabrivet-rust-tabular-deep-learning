# Which titles can I show this reader?

16 December 2026 (Sydney). Freeze before implementing candidate-only
search. A service has an unchanged index and a sorted list of titles
available to a reader. Can it retrieve ten eligible matches without
handling the much longer list of unavailable titles? How many good
matches would be lost by filtering only the original top ten?

## Data and decisions

Use the two [same-story archives](story-search-protocol.md) in order.
Source: Fabio Gasparetti, [UCI News Aggregator](https://doi.org/10.24432/C5F61C),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use the
original title CSV hashes, every fifth title withheld, no labels in
retrieval. Load the [saved BM25 index](story-index-protocol.md) for
each complete catalog, verifying its content digest. Keep the previous
validation choice (`k1 = 1.2`, `b = 0.75`), tokenizer, corpus statistics,
positive scores, lexical `f32` accumulation and earlier-row tie break.
Do not refit on eligible titles.

Use these two fixed **synthetic** availability rules per window in the
listed order. A zero-based catalog ID is available if divisible by the
stride. This gives nested subsets independent of the labels. It does
not model actual reader preferences, access controls or stock changes.

| Archive | Queries | All titles | Stride 256 | Stride 16 |
| --- | ---: | ---: | ---: | ---: |
| June | 13,451 | 53,806 | 211 | 3,363 |
| July–August | 16,101 | 64,407 | 252 | 4,026 |

**Primary: warm ns/query ↓ on July–August, stride 256.** Report all
four cases, including any losses. This is a serving comparison with
fixed answers, not model selection.

## Exact matches and the shortcut

1. **Exclude:** use `search_excluding` with the sorted complement.
2. **Within:** use `search_within` with the sorted eligible IDs.

Return up to ten positive matches. Both must reproduce the same ordered
IDs and `f32` bits for every query, including empty lists. Verify using
a separate direct product of the encoded query and the eligible columns
of the original postings. Retain all exact lists for offline replay.
Hash each list as one length byte followed by little-endian `u32` pairs
of ID and score bits, in query order. Hash each ID list separately
as little-endian `u32` values.

Compare quality with a **shortcut**: remove unavailable titles from the
original unfiltered top ten and close gaps, without fetching replacements.
The shortcut must be a prefix of the exact answer. Report returned
matches, full and empty lists across all queries. Report hit rate,
recall and NDCG@10 ↑ on queries with at least one available same-story
catalog title. All available positives count, even when neither method
retrieves them. Include empty answers as zero. Report the number of
skipped queries and the queries with better, equal or worse NDCG.
Do not time the shortcut as an equivalent operation.

## Clocks and memory

Use one native Rust `--release --no-default-features` worker, one CPU
caller and one reusable session per fresh process. Precompute **only**
that side's sorted ID list. Report its logical bytes separately from
the index, retained session buffers and process peak RSS. Include
tokenization, per-call ID validation, scoring, selection and consuming
the borrowed slice with `black_box`. Exclude input parsing, index load,
list creation, setup, first call and the full answer fingerprint pass
from the warm clock. Time one full pass of the original queries in order.

Use the [two call clocks](text-calls-protocol.md#process-and-timing-boundaries):
throughput first, then integer nanosecond histograms for nearest-rank
p50, p95 and p99 ↓ in separate processes. For each clock, warm each
side once in its own process, then run six fresh pairs, Exclude first
in round one, alternating order. Preserve zero ticks. Use the throughput
processes for wall ms ↓ and peak RSS through exit in bytes and MiB ↓.
Report missing counters as null. Retain warm-ups but exclude them from
medians. Take signed within-round differences (Within minus Exclude)
before the median and count strict wins. Run serially without competing
builds or benchmarks. Keep the first complete eligible collection.

Recommend Within for speed on a case with at least five strict warm
wins, a median paired saving ≥10% of the Exclude median, paired p99
increase ≤5% of its Exclude median and paired peak increase ≤1 MiB
with all peaks available. No extrapolation to other subset sizes.
