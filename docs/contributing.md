# Contribute and test

Start with one small change that improves a user workflow. Include a
reproduction, expected behavior and a regression test. Keep commits focused
on a single change. A reader should be able to review or revert a change
without touching unrelated parts of the library.

## Work locally

```sh
cargo fetch --locked
cargo xtask check
cargo xtask guide
cargo notebooks --check
cargo playbook
cargo xtask docs
```

Use `cargo fmt --all` to format Rust. `cargo xtask check` runs formatting
checks, Clippy, unit tests, properties and process-level CLI tests.
`cargo xtask guide` runs the CLI commands shared by the translated quickstarts.
It compares [owned and streamed purchase counts](retail.md#look-up-one-shopper)
with the bundled events, including the duplicate shopper and empty row.
It also tries an events-only directory and a width that excludes a sold product.
It checks [eight receipts](purchase-csv.md#try-eight-receipts) at every
short input limit and checks that record 79,150 fits the bundled file exactly.
It replays [live shopper lists](live-profiles.md#move-the-date)
at five cutoffs with Float32 and Int8. Both layouts must return the same
CSV at their exact budgets, including empty profiles and empty candidate lists.
The [positive-only example](live-profiles.md#stop-at-the-last-positive-score)
must return exactly the first 36 scores for shopper 9, then distinguish
`no_positive` from `no_profile` for the next two requests.
For [tiled search](inverted-cosine.md#reuse-32-product-sums) the guide
checks one-sum, 32-sum and oversized tiles at exact and one-byte-short
budgets and compares the ranked CSV with product rows.
It reconstructs [shopper 9’s posting lists](inverted-cosine.md#follow-one-word)
from the original names and events, then checks the 101 visits, all 50
places at each precision and the first zero score at rank 37.
It also checks [zero-score counts at five depths](inverted-cosine.md#count-zero-scores-across-the-shop)
from the words in the original names, independently of the cosine scores.
It checks CSV exports, the Auto MPG heatmap and paired shuffles,
the Bike Sharing category chart, the first restaurant preference and all
26 top-k results before and after scaling on Letters. It also checks the
[three group charts](groups.md), both [Iris mistakes](groups.md#two-missed-flowers)
and the 18 Bank review budgets behind the viewer.
On Restaurants it checks six fits against two stopping rules, a
[four-trial dry run](tuning.md#put-a-budget-on-a-search) and the
[same plan in two sessions](tuning.md#finish-a-search-in-stages).
The first session must stop without a winner. The second must reuse
the first six fits and pick trial 6 from all twelve.
The guide then [adds two trials](tuning.md#grow-a-completed-search)
and checks the twelve copied models, original fit times and new winner.
`cargo notebooks --check` compares
the `.ipynb` files with the Rust lessons in `notebooks/src/` and runs
each lesson. It also compares the Bookshelf lesson’s `formats.csv` with
`design/shelf-formats.csv` and every restaurant update with the
[pair viewer](rank-pairs.md#follow-one-update). Use `cargo notebooks --write` after editing the Rust sources.
After fetching dependencies, `cargo test --locked --offline --workspace` works offline.
The `check`, `test-torch`, `guide` and `demo` tasks take turns using the
CLI executable. Run direct `cargo test` commands with different features
sequentially or use separate `CARGO_TARGET_DIR` paths. Otherwise Cargo
can replace the CLI while an integration test is still running.

For a single component:

| Component | Command |
| --- | --- |
| Inference-only CPU | `cargo test --locked --no-default-features` |
| Comparison calculations | `cargo test --locked -p xtask compare::` |
| [Three Rust BM25 engines](story-engines.md#replay-the-news-comparison) · offline | `cargo xtask story-engines --archive` |
| [Lexical index memory and build time](story-build.md#replay-the-builds) · offline | `cargo xtask story-build --archive` |
| BM25 adapter and numerical checks · separate workspace | `cargo test --manifest-path benchmarks/engines/Cargo.toml --locked --release --all-targets` |
| [Full and sampled restaurant searches](tuning.md#what-did-four-trials-miss) | `cargo xtask search-budget --archive` |
| [Resume or restart a search](tuning.md#finish-a-search-in-stages) | `cargo xtask search-recovery --archive` |
| [Extend a completed search](tuning.md#is-it-faster-to-extend-the-search) | `cargo xtask search-extension --archive` |
| [Detailed and grouped reports](groups.md#what-does-grouping-cost) | `cargo xtask group-costs --archive` |
| [Purchase history and paired buyer scores](decay.md) | `cargo xtask decay --archive` |
| [Candidates, ranking prefixes and timing](dense-filter.md#replay-offline) | `cargo xtask dense-filter --archive` |
| [Dense and CSR cosine arithmetic](csr-cosine.md#why-can-we-omit-zeros) | `cargo test --locked --no-default-features --lib ranking::sparse_cosine` |
| [Identical ranked lists, timing and allocations](csr-cosine.md) | `cargo xtask csr-cosine --archive` |
| [Product rows and posting lists](inverted-cosine.md#replay-offline) | `cargo xtask inverted-cosine --archive` |
| [Ordered histories, timing and allocations](retail.md#one-request-or-every-shopper) | `cargo xtask selected-history --archive` |
| [Build from events alone](retail.md#how-much-memory-does-the-index-keep) · bundled | `RAYON_NUM_THREADS=1 cargo run --locked --release --no-default-features --example event_history` |
| [Include purchase CSV decoding](purchase-csv.md#what-does-one-import-allocate) · bundled | `RAYON_NUM_THREADS=1 cargo run --locked --release --no-default-features --example event_history -- --csv` |
| [Extract IDs, counts and later labels](retail.md#how-much-does-a-window-allocate) · bundled | `RAYON_NUM_THREADS=1 cargo run --locked --release --no-default-features --example event_history -- --window` |
| [One shopper ID to a ranked list](live-profiles.md#replay-offline) | `cargo xtask live-profiles --archive` |
| Optional LibTorch | `cargo xtask install-torch` then `cargo xtask test-torch` |
| Apple MPS | `cargo test --locked --features torch --test cli mps_restart -- --ignored` |
| CUDA | `cargo test --locked --features torch --test cli cuda_restart -- --ignored` |

Use the last two commands on matching hardware. Do not count skipped device
tests as passes.

[Reproduce the Retail measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/retail-runner.md)
locally or on a fresh GitHub-hosted runner. To check only the rankings
and buyer intervals, use `cargo xtask dense-filter --archive --quality-only`.

| Test | Failure it should catch |
| --- | --- |
| CSV and schema fixtures | Target leakage, malformed inputs, unexpected column order, NaN or infinity |
| Generated batch cases | Duplicate or omitted rows, wrong shuffled order after seek, dropped tails |
| PyTorch reference | AdamW update or moment drift |
| Artifact mutation | Unexpected shapes, damaged bytes, truncated files or a partial write |
| Separate CLI processes | Divergent state after 7 + 13 updates, forced termination, corrupt log tails, incompatible data or competing writers |
| Fine-tuning | Accidentally replacing fitted statistics or inheriting training history |
| Classifier reports | Label order, missing classes, tied scores and differences between sorted files and in-memory results |
| Ranking and recommendations | Split queries, lost rows at group boundaries, unstable ties or changing books after reload |
| Rust trainer | Incorrect residual gradients, shard scaling or AdamW moments |
| Independent inference fixture | A different transform, layer order, score or checksum check across builds |
| Scale and timing runs | Memory that grows with row count or expensive replay |

For a new model or metric, compare a simple reference and include a numerical
tolerance with a reason. Use regression or classification holdouts only after
model selection. Keep large benchmark data, user data and checkpoints out of
pull requests.

For a model or inference comparison, always include XGBoost decision trees
on identical inputs. Start with `cargo xtask compare --xgboost PATH` for
single rows. See the [full comparison](latency.md#run-a-local-comparison).
Report p50, p95, p99, throughput, memory and quality together. For
performance changes, compare with a saved earlier worker as described
in `benchmarks/README.md`. Include slowdowns and run-to-run variation.

## Check the benchmark evidence offline

Run `cargo xtask charts` to recompute the figures and tables from saved
measurements. For a smaller check, try `cargo xtask history-speed --archive`.
It verifies two comparisons of [shopper histories](decay.md) without
training a model.

How much time did file reads take? On an Apple M5 Pro, we compared passing
each JSON file directly to the parser with reading it through a small
buffer. Both release builds checked the same 214 figures. Every measured
pair was faster with buffering. The [hash-bucket check](hash-buckets.md)
still has to score the saved predictions. It gained the least and used
slightly more memory.

{{#include ../design/archive-reads.md}}

**Lower is better ↓.** Each arrow compares medians over six fresh
processes per build, after one warm-up. Each Δ is the median of six
within-pair changes. Peak RAM covers the whole process through exit.
The times include startup and verification, with compilation excluded.
All 42 processes, including warm-ups, printed matching results for their
command. [Reproduce the comparison](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/benchmarks/README.md#reading-the-evidence).

## What Lean checks

For the optional proof check, install [Lean](https://lean-lang.org/install/)
with the version from `proofs/lean-toolchain` or run `cargo xtask install-lean`
on Apple Silicon or x86-64 Linux. The latter downloads a verified toolchain
into `.deps/lean`. Allow about 4 GB of free space during installation.
Run `cargo xtask proof`. No mathlib download is needed.
`proofs/Batch.lean` states five theorems about natural-number indices.

1. A positive batch advances within a nonempty remainder.
2. A short tail contributes exactly the remaining number of rows.
3. The next range and its remainder partition the unconsumed interval.
4. Taking two consecutive budgets selects the same boundary as their sum.
5. Resetting the local offset at a block boundary preserves the global count.

The test executes the Lean specification and compares 2,256 cases with the
production Rust cursor, including starting positions above 2³².
`proofs/Workers.lean` proves ordered boundaries, balance, full coverage and
non-overlap for worker ranges. Another test compares 3,717 ranges with Rust,
including empty shards and a 65,536-row batch. The [hybrid index](features.md#7-reuse-the-catalog-across-batches)
uses the same partition. Lean bounds its staging area to 64 lists and
`max(k, 8192)` result pairs per worker. Rust checks 9,576 cases, including
partial blocks and `k = 65,536`.

`proofs/FoldBalance.lean` checks the rule for assigning a whole group to
the lightest validation fold. It preserves the total row count and the
number of folds. After at least one group per fold, no fold is empty.
The gap between any two folds cannot exceed the largest group seen so far.
Rust compares all placements and final loads on 323 small cases with Lean.
Separate CSV tests check ID identity, disjointness and row order.

`proofs/Ensemble.lean` checks the relation between [three predictions
and their mean](ensemble.md#try-one-reading) in exact arithmetic. It proves
the squared error identity and conservation of probability mass, and
gives a case where one prediction beats the mean. Rust checks the three
worked examples with the same accumulator used at inference.

`proofs/Tile.lean` proves that each of eight parallel dot products
accumulates its terms in the same order as a single query. It needs no
associativity assumption. Rust checks 192 integer results across six
widths and compares [batched cosine search](embeddings.md#find-neighbors-for-many-rows)
with the single-query scores bit for bit on floating-point inputs.

`proofs/Quantized.lean` checks integer arithmetic in
[int8 cosine search](embeddings.md#pack-a-smaller-index). For up to 65,536
coordinates in −127…127, products, squared lengths and intermediate dot
products fit in a signed 32-bit accumulator, including regrouped sums.
One ±127 code guarantees a positive squared length. Omitting product
codes that rounded to zero preserves the integer dot and squared length.
Rust checks 55 pairs of vectors against Lean. The proof assumes the packed codes; it does not
establish floating-point rounding or preservation of the original ranking.

`proofs/ZeroSign.lean` checks a detail of [sparse Float32 cosine](embeddings.md#keep-sparse-product-vectors-sparse).
When the two rows have no nonzero columns in common, every product is
a signed zero. Lean proves that two counts and the signs in the product
row determine whether **all** terms are negative zeros. For the
[inverted layout](csr-cosine.md#follow-the-words), the stored values
in both vectors must all be negative and the two supports together
must cover every column. Rust compares dense, CSR and inverted scores
with 464 four-column cases, including 14 negative zeros.
The proof models signs for disjoint rows, not floating-point operations.

`proofs/Smoothing.lean` checks [next-event smoothing](features.md#use-more-than-one-click)
over exact integer counts and rational probabilities. An update preserves
total probability, assigns positive mass given a positive prior, and keeps
the shorter prediction when a suffix has no observations. Equal counts
preserve the prior order. Rust checks six examples, including the empty
case. The proof covers the arithmetic, not floating-point rounding or
which events the caller includes.

`proofs/Shoppers.lean` proves that integer cross-products order
[similar shoppers](shoppers.md) by squared cosine, with ties resolved by
row ID. The order is transitive and the products fit in `u64` for
4,096 items. After partitioning, a rejected match already has at least
`k` better matches, even if the retained buffer is unsorted. This assumes
unique positive matches and the partition contract. Rust checks six
comparisons in both directions and two arrival orders against a full
Lean sort. The proof stops before the floating-point weights are summed.

`proofs/Hybrid.lean` proves that a [discarded block](shelves.md#why-can-we-skip-a-shelf)
cannot contribute a top-k item when k distinct blocks each supply a
better item, including the smaller-ID tie rule. It also covers scores
strictly below the cutoff. Four full-sort fixtures check Rust selection
against Lean. The specification starts with ordered nonnegative score
keys, after accumulation and masking.

`proofs/Within.lean` proves that filtering the first *k* results gives
a prefix of the [first *k* available results](story-search.md#search-only-available-titles).
It assumes a fixed order, including ties. A display that fits in both
lists shows identical items. At any depth, filling the extra places
cannot reduce the number of hits. Rust checks eight positive-only full sorts
and 512 [cosine searches](embeddings.md#search-only-eligible-products)
per precision and storage format: all 128 subsets of seven products at four cutoffs, with
positive, zero, negative and tied scores. The proof starts after scoring.

`proofs/Pairs.lean` proves
that a valid pair offset selects one higher and one lower grade in the
sorted query, and that distinct offsets cannot select the same pair.
Rust checks 675 examples, including the first and last pairs in a
65,536-row query. `proofs/Swap.lean` proves that the absolute change
in discounted gain from exchanging two positions is the gain gap times
the absolute discount gap. Two equal discounts give zero change. Rust
checks [RankNet's factorization](ranking.md#weight-the-first-ten-results)
against 756 integer swaps, including grade 31. The proof covers the
algebra, not floating-point logarithms or model accuracy.

`proofs/Calibration.lean` proves that the corrected
split-conformal rank rounds up minimally and either gives an in-bounds
index or rejects an impossible finite cutoff. Rust checks 10,395 inputs
through `u64::MAX`. `proofs/Bands.lean` checks that sorting crossed quantiles
preserves the score and that the expanded interval contains the label
exactly when its score is at most the cutoff. Rust checks 729 fixed-point
cases. `proofs/Curve.lean` proves the binary ROC tie credit
and that the accumulated numerator fits in `u128` for up to `u64::MAX`
rows. Rust compares 512 groups, including counts above 2³².
`proofs/GroupedCurve.lean` checks the [binary ranking keys](groups.md#when-does-a-report-need-disk).
A grouped `f32` score or ungrouped `f64` probability fits with its label
in 64 bits. A grouped `f64` probability uses a 128-bit key. The proofs
check decoding, score order before group and how splitting a tied score
by group can change ROC credit. Rust compares 192 packed keys, including
both signs of zero, adjacent probabilities and the largest finite `f32` values.

`proofs/Review.lean` checks rounding a [review budget](classification.md#how-many-rows-can-you-review)
down. Across `g` nonempty lists, [rounding separately](ensemble-review.md#where-did-20-places-go)
cannot add places and costs at most `g − 1`. It also proves which hit
counts a tied score permits and why both extremes are attainable.
Given equal representation of positives at each tied position,
it bounds the expected count and checks the widened products. Rust checks
ten fixtures through `u64::MAX` and compares all 100 percentages with
exhaustive subsets of a tie split across temporary files.

`proofs/Huber.lean` proves that the clipped residual is bounded, odd,
monotone and agrees with the residual at both joins. The native regression
test checks loss and gradient against 972 fixed-point cases, including
both tails and a denominator larger than the local shard.

`proofs/WeightLaws.lean` checks [row weighting](row-weights.md) for fixed
losses in exact rational arithmetic. Positive rescaling preserves the
objective. An all-zero batch leaves the optimizer alone, and updates plus
skips count every batch. Rust compares 216 triples of weights at three
scales, including zero loss with positive weight. Separate backend tests
check the losses and AdamW moments. The proof does not model floating-point
rounding, shuffle order or preprocessing.

`proofs/EqualGroups.lean` proves that assigning each observation the
reciprocal of its group’s size gives every nonempty group one vote.
For a correctness indicator grouped by true label, weighted accuracy
equals mean recall over observed labels. Rust checks the exact fractions
for 729 pairs of class sizes and hit counts.

`proofs/FoldScores.lean` explains why [three RMSEs can differ](cross-validation.md#nine-trips-two-stops).
With one group per fold, the equal-group mean squared error minus the
square of the mean fold RMSE equals the sum of squared pairwise RMSE
gaps divided by the number of folds squared. It also gives the difference
between row and group weighting for two groups. Rust checks 5,184
two-group examples against exact fractions, including the bus stops.

`proofs/Stopping.lean` compares [early stopping](training.md#how-much-improvement-counts)
on identical sequences of losses in exact units. Every replacement
with a positive margin is a new strict minimum. The selected checkpoint
is at least as old as the zero-margin checkpoint, so the same patience
cannot expire later. Rust checks 12,288 five-epoch histories, margins
and patience settings in exact eighths. Recovery tests cover a one-ULP
change at the floating-point boundary.

`proofs/Quartiles.lean` proves that the two interpolation indices of
each training quartile stay in bounds for every nonempty sample, and
that the lower index and remainder recover the requested position.
Rust compares 783 cases through `u64::MAX`. Separate tests compare
in-memory and spilled selection with a full sort of the labels.

`proofs/Shortlist.lean` proves that counting the labels ahead of a class
gives an in-bounds rank, that better scores come first and that distinct
IDs break ties. Multiplying scores by a positive rational preserves the
order and every rank. Rust compares the report rank, probabilities and
every shortlist length on 2,500 cases at three inverse temperatures,
including ties and scores whose probabilities round to zero.

`proofs/Blend.lean` proves that [mixing network probabilities and neighbor
votes](classification.md#ask-three-neighbors-for-a-second-opinion) preserves
nonnegative probabilities summing to one in exact rational arithmetic.
Rust checks the float64 result against 30 examples, including tied votes,
thirds, and weights zero and one.

`proofs/Recall.lean` proves that the match count in a ranked prefix
never exceeds the number returned or the number of positives. It cannot
decrease with a longer list and reaches every positive when the list
includes all candidates. Matches after reranking plus the omitted
positives cannot exceed the positives in the full catalog. Each hit adds
at most one unit of precision, so [AP@k](rank-map.md) is at most one
even with incomplete retrieval. Rust checks exact AP fractions and counts in
1,530 cases twice, once with all candidates and once with an incomplete
or empty pool, including tied scores and requests longer than the list.
`proofs/Exposure.lean` proves that an item's best position is inside a
cutoff exactly when at least one list showed it there, and that extending
the cutoff preserves visibility. Rust checks 500 cases, including products
absent from all three lists. Randomized tests compare coverage against
unions of prefixes and fused scores against pairwise rank counts.
`proofs/Discovery.lean` proves that repeat and first-time matches add
up to all hits at every cutoff. A relevant item counts once even if
its grade exceeds one. Rust checks 960 prefixes across all histories
and nonempty sets of relevant items in a four-product catalog.
`proofs/Interleave.lean` proves that reserved slots never duplicate an
ID. When each source has unique IDs, its first *k* choices suffice to
fill up to *k* slots with exactly the same order as the full lists.
Rust compares 3,840 interleavings with Lean, including empty sources,
overlap, fallback and all valid slot intervals through five.
`proofs/Diversify.lean` proves that a unique input list can be cut to
`k + max(0, penalty − 1)` items before [diversity reranking](ranking.md#spread-similar-items-apart).
The proof uses bounded fixed-point similarities and favors the earlier
rank on ties. Rust checks 3,136 examples against Lean and compares
floating-point dense, sparse and cached results with full-list search.
`proofs/Dropout.lean` proves that activation offsets from different layers
cannot collide, that resuming at a shard boundary preserves the offset and
that the addresses fit in the generator's word range. Rust compares 90
addresses. `proofs/Threshold.lean` proves the alert sweep keeps the lowest
cost, retains the earlier candidate on ties and fits total error cost in
`u128`. Rust compares costs and boundaries in 2,025 two-score cases.
`proofs/Latency.lean` proves that the nearest-rank percentile selects the
first index reaching the requested fraction, and that skipping complete
histogram buckets preserves the offset within a bucket or the remaining
tail. Rust checks 5,100 cases through `u64::MAX`.
`proofs/Shift.lean` proves that the sum of share increases equals half the
absolute change summed across levels, pooling cannot increase it, grouping
unseen levels is exact and the numerator fits in `u128`. Rust checks raw
and pooled [total variation](analysis.md#plot-category-shift) on 1,600
histograms, including missing and previously unseen values.
`proofs/Sparse.lean` shows that skipping zero factors preserves an
integer dot product and that each CSR row fits exactly when its pairs
plus all previous pairs and offsets fit. Rust checks the product and
streaming builder on 625 signed inputs at the exact byte budget and one
byte below. Separate randomized tests
compare all three float32 retrieval paths with direct dot products.

`proofs/Ablation.lean` shows that disabling a column preserves sparse
row order. It proves the work bound for all single-column deletions
and the update that moves from one mask to the next. Rust compares
both logistic and ReLU probabilities with explicitly masked rows.
Replaying each row matters: subtracting a feature from a rounded
sum can give a different result.

`proofs/OneHot.lean` proves that directly emitting the active positions
of categorical blocks gives the same columns as scanning the dense
expansion. Positions increase and stay in bounds, including after an
unseen level. Rust checks 1,875 cases with two fitted vocabularies,
three prefix offsets and all missing, rare, retained and unseen choices.
`proofs/ShuffleRow.lean` proves that storing 16-bit positions, then
expanding them after reordering and skipping a prefix, preserves the
dense row bit for bit. It takes normalized numbers and missing flags
as given. Rust checks 104 rows and 12 gathers with identity scales,
including negative zero, repeated row IDs and empty tails. A separate
test compares frozen preprocessing and every valid restart of a
variable-length ranking example with ordinary dense CSV batches.
`proofs/Exclusion.lean` proves that zeroing excluded columns before
positive selection preserves the remaining candidates and that no
excluded ID reaches the shortlist. Rust checks dense and sparse products
against 1,536 signed-score, mask and cutoff combinations.
`proofs/Sampling.lean` proves that mapping sorted sample positions back
to item IDs preserves strict order, stays in bounds and skips every
blocked ID. Rust checks all 1,024 exclusion masks over ten items and
compares random samples with an explicitly filtered catalog. The proof
covers the position mapping, not the random number generator.
`proofs/Presence.lean` bounds the number of shared rows by both column
supports. For every retained edge it proves a positive denominator and
a squared cosine at most one before rounding. It also proves that packed
association rows cannot overlap or exceed the buffer. Rust checks 256
binary column pairs, five minimum support levels and 81 packed positions
at widths up to 2³¹ − 1.
`proofs/Votes.lean` models [peer votes](features.md#split-one-vote-among-other-items)
on three items. For histories of any length it proves that singletons
and baskets without the source have no effect. An active row sums to
one in exact rational arithmetic before truncation. Rust checks 4,608
rows: all 512 ordered three-basket histories, three sources and three
cutoffs. Larger catalogs also have randomized comparisons to direct sums.
`proofs/Prefix.lean` shows that selecting the best *k* from the best
*m* preserves the same entries when *k ≤ m*. It also proves that a row
prefix can be reduced before adding the next block. Rust checks 5,120
direct and 15,360 two-stage selections on five-column rows, including
ties, negatives and empty rows.
`proofs/Shuffle.lean` proves that scoring only changed rows and restoring
their positions yields the full score list in order, provided the scorer
depends only on the row. A second proof covers any donor map when the
selected channels are constant within a query. Rust checks constancy
against 2,187 cyclic swaps and checks 13,122 triples of numeric and
categorical inputs, donor orders and column choices at three batch sizes.
The [native ranker](embeddings.md#reusing-unchanged-scores) uses this
shortcut. LibTorch keeps the original batch shape to avoid changing
floating-point rounding near ties.

These proofs cover a mathematical model. CSV parsing, operating
system I/O, native tensor kernels and optimizer behavior have separate tests.
Do not describe the whole program as formally verified.

## Dependency and release checks

- Keep the application lockfile. Install cargo-audit locally with
  `cargo install --locked --root .deps cargo-audit`, then run `cargo xtask audit`
  to check [RustSec](https://rustsec.org/). Audit the native runtime and its
  notices separately. Review third-party workflow changes at pinned commits.
- Before adding binary downloads, record the official source, architecture
  and SHA-256. Test a fresh installation without a Python environment.
- Publish supported-platform badges only after a real passing run. Include
  known failures, benchmark scripts, CPU or GPU model, memory, batch size
  and all seeds. Keep release artifacts and experimental files distinct.
- [Report security issues privately](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/security/advisories/new).
  Avoid posting user data, credentials or raw training logs.

## Build the manual

`cargo xtask docs` builds HTML in `book/` and checks
local assets, page links and fragments. The Rust command fetches a pinned
[mdBook](https://rust-lang.github.io/mdBook/) executable and verifies its
digest on supported systems. To use a local version, set `MDBOOK` to the
binary path. Open `book/index.html` or serve the folder with a local static
server. When adding a chapter, list it in `docs/SUMMARY.md` and give it
a distinct title and plain-text description in `design/metadata.tsv`.
Use one tab between fields.

The build packs repeated search-index content without removing pages or
changing search results. It retains the original index when packing would
not reduce both decoded and gzip size, or when the source exceeds 64 MiB.
The search scripts are checked against the pinned mdBook output; review
the packing and script checks when updating mdBook.

The Pages workflow runs manually. It requires an explicitly published
repository and Pages configured for GitHub Actions. The build receives
`PAGES_BASE_URL` from GitHub. It then generates a sitemap, canonical
links and social preview tags. Local builds omit deployment URLs.
After publishing, run `cargo xtask docs --verify-published` from that
revision to compare each chapter, design file, illustration and sitemap
with the public site. For a fork, set `PAGES_BASE_URL` to its HTTPS URL.
