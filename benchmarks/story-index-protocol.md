# When should I save a search index?

16 December 2026 (Sydney). Freeze before implementing index files.
The [same-story comparison](story-search-protocol.md) already measured
search quality. This study asks how much work it takes to repeat a
small export in a **fresh CLI process** with the same catalog. It must
return exactly the same results, including tie order and score bits.

## Inputs

Use the June and July–August 2014 archives from that comparison, in
that order. Source: Fabio Gasparetti, [UCI News Aggregator](https://doi.org/10.24432/C5F61C),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Verify the
published title-only catalog and query CSV hashes. Use TF-IDF then BM25
in each archive. Keep the original tokenizer, scoring parameters,
64 MiB logical budget, `title` column and ten-result limit.

The request is the **first 64 queries** in original file order. Use
complete CSV records, including the header. Compare each export byte
for byte with those queries' results reconstructed from the original
study. Separately run the full query file through the saved index once
per case. Require the original CSV hash and counts for the entire file.
Keep original titles, vocabulary, files of postings and exports local.

## Three jobs

1. **Save**: read the catalog, build the index, write and atomically
   publish a new SafeTensors file. Record file length, content SHA-256,
   source identity, settings and layout. Verify content identity across
   saves even if metadata key order differs.
2. **Rebuild**: the one-shot `text search` CSV command. Read the catalog,
   build the index, read the 64 queries and publish their results.
3. **Reopen**: verify and load the index from the warm-up save, read
   the same 64 queries and publish their results. No catalog CSV input.

Use one release CLI built with `--no-default-features`, one thread per
job, serial execution, no competing builds or benchmarks. No cache flush.
One fresh process per job, including warm-ups. Warm each job once in
the listed order, excluding those three observations from medians.
Use the six [three-job permutations](../xtask/src/compare.rs) in order:
123, 213, 312, 132, 231, 321. Keep the first complete eligible collection.
Do the untimed full-file verification after the six rounds in each case.

## Interpretation

**Primary: process wall time ↓, July–August BM25**, the larger catalog
and the previous validation choice. Report all cases. Report median
operation and wall milliseconds ↓ and peak resident bytes and MiB ↓
through process exit for all three jobs. Preserve unavailable peaks as
null. For reopen minus rebuild, take differences within rounds before
the median. Count strict wins. Keep the schedules, raw costs and hashes
for offline replay. Distinguish logical index bytes, disk size and RSS.

Estimate the first number of such requests where saving once **plus**
reopening each time takes strictly less wall time than rebuilding every
time. Use `floor(median(save) / median(rebuild − reopen)) + 1`; report
no crossover if the paired saving is nonpositive. This is an estimate
from one host. It excludes catalog changes, network transfers and server
queueing. It does not measure latency in a long-lived Rust session.
