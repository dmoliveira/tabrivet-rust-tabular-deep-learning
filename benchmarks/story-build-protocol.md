# Can one posting stay in the dictionary?

17 December 2026 (Sydney). Freeze before changing the lexical builder.
The question is whether we can make fewer heap requests while building
a search index, without slowing down the CLI or raising peak RAM materially.
This is an engineering comparison on previously inspected inputs.

## One change

Compare A, the `Vec` builder at `83e777d05898e102220f97b3f82253611d9ae4e9`
(`src/text/search/build.rs` SHA-256
`3414a3b188033bb7dbfc03e0b2582ada89f33bebf654ff748aaf3677bb6a99f2`),
against B, which holds the first `(document, count)` inline in the
ordered dictionary. Repeated occurrences in that document only update
the count. Allocate a list on the second distinct document. Preserve
lexical order, arithmetic, errors, logical charges and the checked CSR
builder. Use the same allocator probe source for both builds.

## Catalogs in order

1. **June**, then **July–August** 2014. Reuse the exact [same-story
   extraction](story-search-protocol.md) of Fabio Gasparetti’s
   [UCI News Aggregator](https://doi.org/10.24432/C5F61C)
   ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
   Withhold every fifth cleaned title. The 53,806 and 64,407 catalog
   rows give 20,732 and 23,411 terms. We counted 7,564 and 8,553 terms
   with document frequency one before designing this change.
2. **Shared**: 32,768 synthetic titles, 76 terms, none confined to one
   document. For `i = 0..32767` inclusive, emit
   `Desk{i%64} ferry FERRY port{i%8} bay tide tide schedule`.
3. **Unique**: same row count, 49,409 terms, 32,768 confined to one
   document and 16,384 appearing in exactly two. Emit
   `Code{i} code{i} pier{i/2} ferry port{i%256}` with integer division.

Use plain decimal numbers, `title` header, UTF-8 and LF after every line.
Synthetic CSV SHA-256 in order:
`f2dae6c48af20b9612d18a4a57324d6ca365ea1b59a3373fb6957417182e6626`,
`581f5e69c0476b661416578f277238a3801f89291762afa5fed0b59007601760`.
The synthetic cases probe opposite vocabulary shapes. Neither estimates
the distribution of real workloads.

For each catalog finish **TF-IDF**, then **BM25** (`k1=1.2`, `b=0.75`).
Use `title`, 64 MiB logical budget, one caller and the locked inference
release profile (`--release --no-default-features`), same host and compiler.

## Equivalence before costs

Verify every saved length, method, source, logical size, term and posting
count and `content_sha256`. Check actual saved files by loading them.
Use the [saved-index archive](results/native-story-index.json.gz) for news
and these pre-change content digests for the two controls:

| Catalog | Method | Content SHA-256 |
| --- | --- | --- |
| Shared | TF-IDF | `4dd26210e11bed11a3baf9c695a4101a05cc0a3f62bb0514037584bed6fbe0c7` |
| Shared | BM25 | `e9ec8bae0fac54523c4fa2c4c95cfc580a00bacd72f6ecff1fe9755f3956c81c` |
| Unique | TF-IDF | `2bce786bbb581cfee7549c02f9125cac89486793597bc7959887b8d1caf1c86e` |
| Unique | BM25 | `f0ae4911e10885a7dcd01b8546649fba7e23b2e8ba871d18ba6cf617d1d30ebe` |

Separately query each build’s warm-up index on **every** news query with
`k=10`. Require exact CSV matches against the original [search
archive](results/native-story-search.json.gz), including IDs and score bits.
Never time these checks. Test repeated counts, promotions, Unicode,
empty documents, exact budgets and first failing row.

## Matched observations

* Count `SearchIndex::from_csv` alone with `stats_alloc` 0.1.10 in
  separate processes, in order ABBA per case. Check quiet traversal
  and positive allocator controls. Snapshot with the index still live,
  before saving or dropping it. Require repeatable event vectors per
  side. Report allocations, reallocations, frees, allocated and freed
  bytes. **Heap requests ↓** means allocations plus reallocations;
  byte counters include growth or shrinkage, not copies or RSS.
* Time the ordinary uninstrumented `tabrivet text index` CLI. A new
  process and new output per observation. Keep a warm-up AB pair for
  verification only, then AB, BA, AB, BA, AB, BA. Apply the [build
  guard](story-filter-isolation.md) to every timing pair with up to one
  hour to start a clear attempt. Keep the first clear pair regardless
  of performance and the first complete valid schedule. Record attempts
  locally. Fail on worker, output or verification errors.
* Operation ms ↓ includes reading, building and publishing the file.
  Wall ms ↓ includes process startup through exit. Use fresh supervisor
  exit peak RSS ↓ in bytes and MiB (1 MiB = 1,048,576 bytes). Preserve
  unavailable counters as null and suppress incomplete peak comparisons.
  Report side medians, median paired B − A, median paired percentage
  `100 × (B − A) / A` for time, and strict wins out of six.

## Decision

Adopt for fewer heap requests only if every equivalence check passes,
**July–August BM25** uses at least **10% fewer requests**, both methods
on both news catalogs and Unique use fewer requests, and neither Shared
case uses more. In every case require paired median peak growth at most
1 MiB with complete counters. Reject a timing regression on either clock
in any case: median paired increase above 5% **and** slower in at least
five of six pairs. Show all changes, including smaller regressions. Call
a case faster only for a median paired operation reduction of at least
5% with five or more strict wins. These thresholds guide this change;
they do not give statistical confidence or predict query latency.
