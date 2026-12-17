# Reproduce the Retail comparisons

The comparisons draw on two catalog extracts from D. Chen,
[UCI Online Retail](https://doi.org/10.24432/C5BW33),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
[extraction](../xtask/src/datasets/retail.rs) fixes descriptions before
1 April 2011. Row IDs belong to one extract. The 128-product catalog
is bundled; the 2,877-product catalog comes from the pinned UCI archive.

## Check the rankings offline

```sh
cargo xtask dense-filter --archive --quality-only
cargo xtask dense-filter --archive
```

The first command uses the two compressed ranking traces. It checks product IDs,
score bits, histories and eligibility, then recomputes the buyer metrics
and paired intervals. It needs neither new clocks nor the original
workbook. The second command also checks the recorded attempts and
reports warm time, p99 and peak memory. Add `--json` to inspect the
scores at every display depth or the individual timing pairs.

On day 304, restricting the search to active, unseen products raised
Float32 recall@50 ↑ from **4.04% to 6.62%**. Only four extra hits
were visible in the first ten places. Mean precision@50 ↑ fell from
**3.82% to 2.96%**. The original Apple M5 Pro collection completed
both precisions under the [continuation rule](dense-filter-continuation.md).
We kept 48 measured processes and eight warm-ups. The guard discarded
38 recorded processes from 28 attempts with build overlap.

## Check the two hosted comparisons

```sh
cargo xtask selected-history --archive
cargo xtask csr-cosine --archive
```

These replay the **first complete schedules** from
[run 49993122915, attempt 1](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/49993122915),
revision [`9cf2d08`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/commit/9cf2d0826024cd9eab46455a13fdf1fc34dc8996).
One Ubuntu 24.04 VM (image `20261129.29.1`, Linux `7.0.0-1020-azure`,
AMD EPYC 9V74, 4 logical CPUs, 16,367,500 KiB RAM) ran Rust 1.100.1
and Cargo 1.100.1. The clocks used one caller and `RAYON_NUM_THREADS=1`.
The hosted VM may share physical resources.

| Study in launch order | Clear pairs | Warm-up processes | Measured processes | Rejected attempts / waits |
| --- | ---: | ---: | ---: | ---: |
| [Selected history](README.md#look-up-selected-shoppers) | 84 | 24 | 144 | 0 / 0 |
| [CSR cosine](README.md#keep-cosine-rankings-in-csr) | 56 | 16 | 96 | 0 / 0 |

Both local `--json` replays matched the runner reports byte for byte.
Every measured process returned a peak reading. The separate allocation
checks used 24 history probes and four CSR probes. Compare sides within
the same row: these clocks use different work and hardware from the
earlier [dense filtering study](README.md#fill-a-recommendation-list).

<details>
<summary>SHA-256 checks for the hosted data and release workers</summary>

The workflow hashed the actual executables. Each archive records both
worker digests in its header. The four CSVs match the
[independent history reference](selected-history-anchors.json).

```text
0b31fcada22e1ef1bb7563bb9b03eb6e7ff142bd51b037beb3ec3cbdc169fb25  Cargo.lock
699131756276171255f3109a0a28469b84baec32f8acc3b5e3b2bd3a0d8e04b7  target/debug/xtask
3f3292a757f4084ec58c2c011cd7cc334c7d53547c95ec452887554cb19b9aea  selected_history
f5d17e4868eecb634601828ba274b9cece551a28983eb935d532518c7ca9557f  selected_history_alloc
7b531872c8fcbdd92db7e4b270f252e4f9fc72f9cfb41533afeff4e0d53d52e0  selected-history.json.gz
7af657382608910fec60c1404ccd1d6babf9e6c998f8caabd7f43d2b29a71873  selected-history --archive --json
cfb0f65fdbde9dd9ae87ba0710dc1ce15e1aba599e7e0ce536874d2e82486a47  csr_cosine
5a4cbde79fdb6e53da18ce34507102087ece9218e9de66db9b004cc2b1d74f33  csr_cosine_alloc
55581b4355910776aeac553d687c7458c869c8630b50999d5dcc3856874ab224  csr-cosine.json.gz
a2f9f7bf6160dcefdc711acc8b952b8682cf558e02eb8fb2b970c8444d3c4195  csr-cosine --archive --json
```

</details>

## Check the live profile comparison

```sh
cargo xtask live-profiles --archive
cargo xtask live-profiles --archive --json > live-profiles.json
```

This [study](README.md#build-a-profile-on-request) starts with one
shopper ID and includes building the query. The first complete
schedule came from [run 49996693768, attempt 1](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/49996693768),
revision [`ceb5f07`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/commit/ceb5f07df7e09e921466e4fe0083ab21214ce172).
Only `live` was selected. The Ubuntu 24.04 VM (image `20261129.29.1`,
Linux `7.0.0-1018-aws`, Intel Xeon 6975P-C, 4 logical CPUs,
16,078,396 KiB RAM) ran Rust and Cargo 1.100.1, one caller and
`RAYON_NUM_THREADS=1`. Use the two sides **within** each workload:
the precomputed-profile comparison ran on a different processor.

All 56 pairs were clear: 16 warm-up and 96 measured processes, no
rejected attempts or waits. All peaks were present. Eight separate
allocation probes matched the local macOS probes, including the five
heap counters. Offline replay reproduced the 2,104,563-byte report
byte for byte. A separate Python calculation checked the original CSVs,
fingerprints, probes, ledgers, histograms, paired changes and decisions.

<details>
<summary>SHA-256 checks for the live study</summary>

The CSVs match the [four input hashes](selected-history-anchors.json).
The workflow hashed the actual supervisor and both release executables.

```text
0b31fcada22e1ef1bb7563bb9b03eb6e7ff142bd51b037beb3ec3cbdc169fb25  Cargo.lock
23990bd6c1f268e1d0e8dd00314c6831440f7d91ad1df8b16caee1810886800b  target/debug/xtask
7269ad2ef19875789af7a1efa2d219cf521f2066f2f7196c01af6b0709abbd61  live_profiles
ce0502fb9585f062751a7f4dbaee02f0ec66fa3a02f40af178c9df9f905404d3  live_profiles_alloc
16f1c097f07a717b30f81ea96d40f80e80fa6ec2dec330d529350424359e1ed0  live-profiles.json.gz
f5367f88504e4e310d0a378cea5c47a8af1aee92f8a781607e6d37a49e13c602  live-profiles --archive --json
```

</details>

## Check the inverted cosine comparison

```sh
cargo xtask inverted-cosine --archive
cargo xtask inverted-cosine --archive --json > inverted-cosine.json
```

The first complete [Rows and Postings comparison](README.md#search-by-product-or-by-word)
was [run 50004282506, attempt 1](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/50004282506),
revision [`a8eab24`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/commit/a8eab243e7bc15a68cf6845189d36031f6d80f73).
Only `postings` was selected. Both layouts used one CPU caller and
`RAYON_NUM_THREADS=1` on Ubuntu 24.04 (image `20261129.29.1`, Linux
`7.0.0-1020-azure`, AMD EPYC 9V45, 4 logical CPUs, 16,367,500 KiB RAM),
Rust and Cargo 1.100.1. Compare methods within each pair: the
earlier Dense and CSR measurements used a different machine.

All 56 pairs passed the guard on their first attempt: **16 warm-up
and 96 measured processes**, no deferrals or discards. All peaks were
present. The eight allocation and overlap records matched the macOS
probes. Local replay reproduced the 638,478-byte report byte for byte.
An independent Python audit checked the inputs, answer fingerprints,
probe and clock bindings, raw attempt logs, histograms, measurements
and decisions. Separate checks rejected 127 altered records and
confirmed the decision fails with a missing primary peak.

<details>
<summary>SHA-256 checks for the inverted study</summary>

The [four CSV digests](selected-history-anchors.json) matched locally
and on the host. The host hashed each executable separately.

```text
0b31fcada22e1ef1bb7563bb9b03eb6e7ff142bd51b037beb3ec3cbdc169fb25  Cargo.lock
a3c05d59e30685cee2f06a7cbe19a2e84c6e4145b0d482b8d1293fa34f43993c  target/debug/xtask
e6c02a68370be7f157c0885445b6f6cdb8f7011a0112afd830c035c3076c6c79  inverted_cosine
62fd1f3e49c1daaf0aaf66cc5fbb5067612b478ff538f1e70748d0f6666f7928  inverted_cosine_alloc
d0759eb89e0ca47cbf1e4d1ac4acf4506fd8d720eb72f3ed04fd7d8fbe7b3331  inverted-cosine.json.gz
ea0b810e3aa3e0a6391bd27dbe73577b1662673ca37d0b7601c16822c7eb5673  inverted-cosine --archive --json
```

</details>

## Check positive cosine lists

[Plan](positive-cosine-protocol.md) · [Results](README.md#stop-at-positive-cosine)
· [Worker](native/positive_cosine.rs) · [Archive](results/positive-cosine.jsonl)

Prepare the full extract with `cargo xtask retail --all-items`.
From the repository root in a POSIX shell, run the eight cases in
archive order. Each prints one JSON object. Compare the output with
`benchmarks/results/positive-cosine.jsonl`.

```sh
cargo build --locked --release --no-default-features --example live_shoppers --example positive_cosine
for data in examples/retail data/shopping/retail-full; do
  for precision in f32 int8; do
    for layout in rows postings; do
      RAYON_NUM_THREADS=1 target/release/examples/positive_cosine "$data" "$precision" "$layout" \
        --live target/release/examples/live_shoppers
    done
  done
done
```

The worker checks both input CSVs and the original ordered rankings.
For every request it compares the new list to the original’s strictly
positive prefix. It checks again after the two passes under `stats_alloc`.
Both passes include preparing the eligible IDs from the same history.
Separate passes count eligible positive scores at full depth and measure
the two CSVs in fresh `live_shoppers` processes. Those exports include
descriptions, header and status lines. They are outside the heap counters.

Independent check: use `live_shoppers` from `46a5e0b` for all earlier
shoppers at day 304 in ascending ID order, `--top-k 50`. Parse each
record, retaining its exact bytes only for a positive cosine. When a
list becomes empty, emit `row,shopper,no_positive,,,,` with the original
row number and shopper ID. Compare those bytes and both ordered
[ranking digests](native/retail_rank.rs) at each precision.

First collection: [`7f16cf7`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/commit/7f16cf7eb4ab80f1f94aa3ae3159519c6bfe619d),
Apple M5 Pro, 64 GiB, macOS 26.4.1, Rust 1.100.1. `cargo xtask charts`
checks the archive against the earlier overlap counts, answers, index
and caller bytes. SHA-256:

```text
7af4d25e82f5a9b6ea7ec79868eb629dff1c9fe093643b820c111c2e5adb2be7  positive-cosine-protocol.md
72e5f376b04d07680cc36d298548b8d6fcef2d9ec3642cd91f87e25c357f91ca  positive_cosine
5a47f5dc0847b4c9c149e7a086c8f2e713d35eb97a325a7ea097443253cd8047  live_shoppers
2f5fde725a4896d31f4b16f254b740c5c4da8e06b67fa84585a736b1a748ec37  positive-cosine.jsonl
```

## Check tiled cosine workspaces

[Plan](tiled-cosine-protocol.md) · [Results](README.md#reuse-product-sums-across-tiles)
· [Worker](native/tiled_cosine.rs) · [Archive](results/tiled-cosine.jsonl)

`cargo xtask charts` checks the archive offline against the earlier
inverted and positive results, the independent work counts and the
caller budget. To reproduce the four records on a 64-bit machine,
prepare the full extract with `cargo xtask retail --all-items`. Run
from the repository root in a POSIX shell:

```sh
cargo build --locked --release --no-default-features --example live_shoppers --example tiled_cosine
for data in examples/retail data/shopping/retail-full; do
  for precision in f32 int8; do
    RAYON_NUM_THREADS=1 target/release/examples/tiled_cosine "$data" "$precision" \
      --live target/release/examples/live_shoppers
  done
done
```

Each process checks the two CSV hashes and runs Whole then Tiled on
one index. Compare the four output lines with `benchmarks/results/tiled-cosine.jsonl`.
For both workspaces `setup` and `drop` cover the eligible-ID vector
and the three session buffers. `search` includes preparing the IDs and
ranking the full lists once. The worker checks ranked product IDs
and score bits before and after that pass, including the positive
prefixes. It checks the two tiled live CSVs against the [previous live
digests](results/positive-cosine.jsonl) outside the counters.

To check `work` independently, count the encoded query words in each
product using the [overlap reconstruction](#check-which-products-share-a-word).
Split the sorted eligible IDs at the [fixed widths](tiled-cosine-protocol.md#fixed-input-and-search-rule).
For each tile, sum those counts from its first through last ID, including
the gaps, to recover `visits`. Summing only at eligible IDs gives
`eligible`. `lists` counts each encoded query word once per tile, even
when its list skips that tile.

First collection: [`afffdc0`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/commit/afffdc00986e5d0ba3b8496993f3ad3362a9eeda),
Apple M5 Pro, 64 GiB, macOS 26.4.1, Rust 1.100.1. SHA-256:

```text
145b196475f651da6616472c2129abbe807c6fa58e6f0d1f29405e7bdeadb567  tiled-cosine-protocol.md
c4118fd07ea79ff1b6b4e4b147d26efe20e3bb651dd9da67af0e090c7d042e5b  tiled_cosine
dc2626921d518de384b11c15be73ea9ea79c457fce036216480038f5a71dc992  live_shoppers
25ebcbf355d3ececb0cc01dd4a104c88a7c5546b7da2a9e4eaa10afb04d316a4  tiled-cosine.jsonl
```

## Measure on a quiet machine

Use Rust 1.100.1 on 64-bit Linux or macOS, with `ps` available. Run
the preparation once. Each comparison then builds its release workers
with the locked dependencies and `--no-default-features`. Choose one
comparison after preparing the data.

```sh
cargo xtask retail --all-items
cargo xtask selected-history --full data/shopping/retail-full
cargo xtask csr-cosine --full data/shopping/retail-full
cargo xtask inverted-cosine --full data/shopping/retail-full
cargo xtask live-profiles --full data/shopping/retail-full
cargo xtask prefix-reports --full data/shopping/retail-full
cargo xtask dense-filter --full data/shopping/retail-full
```

| Command | Unit of work | Frozen design | Retained processes |
| --- | --- | --- | ---: |
| `selected-history` | One complete list of shopper IDs | [Snapshot or Direct](selected-history-protocol.md) | 24 warm-ups + 144 measured |
| `csr-cosine` | One shopper, identical ranked products and cosine bits | [Dense or CSR](csr-cosine-protocol.md) | 16 warm-ups + 96 measured |
| `inverted-cosine` | One precomputed sparse shopper profile, identical scores including zeros | [Rows or Postings](inverted-cosine-protocol.md) | 16 warm-ups + 96 measured |
| `live-profiles` | One ID through history lookup, projection and sparse search | [Owned or Borrowed](live-profiles-protocol.md) | 16 warm-ups + 96 measured |
| `prefix-reports` | One ranking or discovery report for every shopper, four cutoffs | [Lists or CSR](prefix-reports-protocol.md) | 32 warm-ups + 192 measured |
| `dense-filter` | One shopper, two different selection policies | [After or Within](dense-filter-protocol.md) | 8 warm-ups + 48 measured |

To generate just the rankings from the CSVs, add `--quality-only`
to the last command. Use the same option when replaying that directory.

The [build guard](story-filter-isolation.md) checks before every pair and
after each process. It discards the whole pair on overlap and keeps the
first clear pair in each slot. **The guard allows one hour to start a
pair that passes the checks.** Keep incomplete logs for diagnosis.
Never combine rounds from different machines or fill missing rounds
with a faster run.

### Check allocations for one shopper at a time

The [history session probe](history-session-protocol.md) checks each
ID as a separate request. It compares one owned matrix per ID with a
borrowed row. It needs no timing schedule. The first command uses
bundled files; the second uses the full extraction from above.

```sh
cargo run --quiet --locked --release --no-default-features --example history_session
cargo run --quiet --locked --release --no-default-features --example history_session -- \
  --data data/shopping/retail-full
```

Each command prints six JSON records under `probes`. Compare `owned`
and `borrowed`. `buffer_bytes` is the retained workspace, separate
from allocations during the requests.

| Catalog | Lookups | Heap requests ↓, owned → borrowed | Allocated bytes ↓, owned → borrowed | Session bytes |
| --- | ---: | ---: | ---: | ---: |
| [128 products](results/history-session-128.json) | 5,347 | 23,208 → 0 | 3,464,880 → 0 | 1,536 |
| [2,877 products](results/history-session-2877.json) | 5,752 | 34,899 → 0 | 69,074,912 → 0 | 34,524 |

All 12 row digests matched before and after counting. The probes ran
on macOS 26.4.1, Apple M5 Pro, Rust 1.100.1. Heap requests include
reallocations, and allocated bytes include positive growth. These
totals measure traffic across many calls, not peak process memory.

### Measure history index construction

The [constructor probe](native/event_history.rs) uses one process per
catalog, with all events in file order. The first command works offline
after fetching dependencies. For the second, prepare the full extract
with `cargo xtask retail --all-items`.

```sh
RAYON_NUM_THREADS=1 cargo run --quiet --locked --release --no-default-features --example event_history
RAYON_NUM_THREADS=1 cargo run --quiet --locked --release --no-default-features --example event_history -- \
  --data data/shopping/retail-full
```

Read `probes` in order: Fit, Clone, Events. The worker checks the
[four CSV hashes](selected-history-anchors.json), prepares the original
matrix and runs a quiet control and an allocating control before counting.
`build.allocated_bytes` includes positive growth. Subtract
`build.freed_bytes` to get the bytes still held. A separate counter
around destruction must release exactly this amount. The answer checks
between construction and destruction are outside both counters.

On day 121, 120 and 1,548 products sold in the preceding week; on
day 304, 126 and 1,551. Each `windows` digest covers the sorted,
distinct product IDs as little-endian `u32` values. `counts_sha256`
follows the [history reference order](selected-history-protocol.md#freeze-the-rows).
`cargo xtask charts` checks both saved records and regenerates the
[comparison](README.md#index-purchases-without-product-vectors) in memory.

Kept the first valid [128-product](results/event-history-128.json) and
[2,877-product](results/event-history-2877.json) records. Apple M5 Pro,
macOS 26.4.1, Rust 1.100.1, `stats_alloc` 0.1.10. The first build factored
the event CSV reader out of the shared input loader. Restoring the
earlier study’s pinned loader, outside the measured constructors,
reproduced both records byte for byte.

```text
b1e306ebd3ee1db0feccfd0951b137f08cb9a86bc55b59fad240105d03d1e49e  event-history-protocol.md
8673041f876484d5560df9a6e95d2897835849fb7c79258cee0ab97f8055e63d  event_history (collection)
f698bad74118d44600a46093fde66e470941bcaa7c86bee54ab93ea71781ce0c  event_history (verification)
d8d1aada98d438509dfe629d9fd41ea03d4b4d16d9f14bd1dc3a21484d0fcf45  event-history-128.json
6c0357bc5eac1aded36b42b13803cc14045b70fbda2be178888198a3f59319ef  event-history-2877.json
```

### Measure a complete purchase import

Both commands use the [same allocation worker](native/event_history.rs)
with `--csv`. This time it opens `events.csv` **inside** each counter.
Use the bundled extract first, then prepare the larger file with
`cargo xtask retail --all-items` if needed.

```sh
RAYON_NUM_THREADS=1 cargo run --quiet --locked --release --no-default-features --example event_history -- --csv
RAYON_NUM_THREADS=1 cargo run --quiet --locked --release --no-default-features --example event_history -- \
  --csv --data data/shopping/retail-full
```

The worker checks the input hashes, derives the request lists and runs
both allocator controls before measuring Collect and then Stream. Keep
the two `build` counts separate from the two `drop` counts. In each
case `allocated_bytes − freed_bytes` during construction must equal
the bytes released at drop. The caller, raw reference and checks are
outside the counters. [Protocol](history-csv-protocol.md) ·
[Results](README.md#read-purchases-in-one-pass)

Kept the first valid [889,451-byte input](results/history-csv-128.json)
and [3,857,600-byte input](results/history-csv-2877.json) records. The
worker source is in [`086c0ab`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/commit/086c0ab51b36dab95dae5093738f1c69b546d86d).
Apple M5 Pro, 64 GiB, macOS 26.4.1, Rust 1.100.1, `stats_alloc` 0.1.10.
`cargo xtask charts` verifies the two records, answers, input sizes,
allocation balances and decision before checking the table and SVGs.

```text
80f84112bd2492d45ffbb987c026eeeeb67b1544556a0084e955f30434e490d9  history-csv-protocol.md
28e667fb54afca61e5a50bf7b8efcb18df30d6b8c95e87b5b4abe656ab2d071b  event_history
56e3eafe7dfdba67558ea62bb230539169cb34be5032f27c18909c6b09b01018  history-csv-128.json
1a32b63534f8d3cc4fbb05b379b537dc3e67f09846c330f7cd100d87224909ff  history-csv-2877.json
```

### Measure an owned purchase window

Run the [allocation worker](native/event_history/window.rs) on the
bundled catalog first. Prepare the second extract with
`cargo xtask retail --all-items` if needed.

```sh
RAYON_NUM_THREADS=1 cargo run --quiet --locked --release --no-default-features --example event_history -- --window
RAYON_NUM_THREADS=1 cargo run --quiet --locked --release --no-default-features --example event_history -- \
  --window --data data/shopping/retail-full
cargo xtask charts
```

`--window` starts **after** loading, indexing and attaching the same
product vectors. For each cutoff compare Snapshot then Events, first
for counts, then for counts and labels together. Each probe records
construction and drop separately. Check `ids_counts_sha256` between
the two outputs and `window_sha256` against the corresponding **All**
report from [the buyer study](buyer-bm25-protocol.md). The four
matrix pairs also matched an independent reconstruction: group by
shopper and item, count the set of earlier dates and take the set
of products inside the label interval, keeping only earlier buyers.

The final command works offline. It checks the first valid records for
[128](results/purchase-window-128.json) and [2,877](results/purchase-window-2877.json)
products, buyer references, logical sizes, allocator balances and
the [predeclared comparison](purchase-window-protocol.md). The original
64-bit host was an Apple M5 Pro, 64 GiB, macOS 26.4.1, Rust 1.100.1,
`stats_alloc` 0.1.10. [Read the measurements](README.md#extract-a-purchase-window).

```text
fdf6ee5304d1a1c3ec6357bc887594b804c74439951cf0e54ab5f7c380ceab4f  purchase-window-protocol.md
96e247314e7e23ce67b61b2d70887f1a5211adaf48f64703658fe2890f8baa63  event_history (collection)
749b348f50652856fbe71ee1ad53b68b2b8b8b266eca03cd0d2243949f30d941  purchase-window-128.json
946c617e17e3b49a9ccaaba62410173631b092c482d1eac190e40436f190cef9  purchase-window-2877.json
```

### Measure sparse reports

For an offline check, run `cargo xtask charts`. The [verifier](../xtask/src/compare/charts/event_history/reports.rs)
checks the two [recorded](results/sparse-reports-128.json)
[catalogs](results/sparse-reports-2877.json), reference digests, cutoff
results, visitor hashes, allocator balances, qualification thresholds,
table, viewer data and charts. To reconstruct the scores as well, prepare
the second catalog with `cargo xtask retail --all-items` if needed.

```sh
python3 -B benchmarks/sparse-reports.py
```

The [independent reference](sparse-reports.py) uses Python 3.11+ and
the standard library (verified here with 3.15.3). It rebuilds four
windows from events, eight graphs and eight pools. It rounds each
count × weight and each running sum to float32, checks the ranked IDs,
then computes the six ranking metrics, exposure and discovery at each
requested length. No Rust binary or measured heap counts enter this
calculation. For each labeled row and requested cutoff, hash these
six little-endian `u64` fields in order:

```text
zero-based row, k, repeat_hits, new_hits, groups_with_repeat_hit, groups_with_new_hit
```

The combined SHA-256 covers the 16 **binary** digests in [protocol order](sparse-reports-protocol.md).
To collect your own counters, run the [worker](native/event_history/reports.rs)
in separate processes, small catalog first. Keep the two outputs separate
from the checked-in records.

```sh
cargo build --locked --release --no-default-features --example event_history
RAYON_NUM_THREADS=1 target/release/examples/event_history --reports > reports-128.json
RAYON_NUM_THREADS=1 target/release/examples/event_history --reports --data data/shopping/retail-full > reports-2877.json
```

We kept the first collection with no failures or discarded processes.
The launcher checked the same executable hash before and after each
process. Apple M5 Pro, 64 GiB, macOS 26.4.1, Rust 1.100.1, 64-bit,
`stats_alloc` 0.1.10. Both processes passed quiet and allocating controls.
Each window uses distinct purchase days before day 243 or 304 and binary
labels for the next 61 days. The graph keeps ten neighbors per product.
The scored pool holds up to 50 products per shopper. Each sparse output
has a separate 64 MiB limit. Window and graph construction, retrieval,
visitor storage, checks and JSON encoding are outside the measured call.

Read `cases[].graphs[].pairs[]` in each JSON. **Study** uses `[10, 50]`;
**Sweep** uses `1..=50`. The `probes` run Lists then CSR. Compare
`answers`, then `build.allocated_bytes` and `build.allocations +
build.reallocations`. The report stays live until the separate `drop`
counter; its freed bytes equal `retained_bytes`. [Read the results](README.md#evaluate-a-sparse-score-matrix).

```text
857996636cf44e344753554d95bbd1e20150ba58cfd910d457dcf86143cafe7c  sparse-reports-protocol.md
fa46934da6a06d60fe06ca536932991e2a308f3d2265fc7dc2ccbab4f0a483e7  event_history (collection)
9578984d5a93f093029d6770afdb895e6be5e5717b0a9b5c2adb08faa70af65d  sparse-reports-128.json
25d80d91767dda74b0687fb455d0e8763700fc797090497036dcec32d5562f50  sparse-reports-2877.json
2ad922c5d44c2ddc0402058a403d49d8119c64a3616970442a457c8b9d52dd7a  combined visitor digest
```

### Check the top ten on long rows

Replay the [first collection](results/prefix-reports.json.gz) offline:

```sh
cargo xtask prefix-reports --archive
cargo xtask prefix-reports --archive --json > prefix-reports.json
```

[Run 50093221547, attempt 1](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/actions/runs/50093221547)
used only `prefixes` at [`8fe1cad`](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/commit/8fe1cadd338c26f7757cdfc5edad75d499b23c6e).
Ubuntu 24.04 image `20261129.29.1`, Linux `7.0.0-1018-aws`, Intel Xeon
6975P-C, 4 logical CPUs, 16,078,396 KiB RAM, Rust and Cargo 1.100.1.
One CPU caller, `RAYON_NUM_THREADS=1`, locked inference-only release.
Use the two methods on this host for the [timing comparison](README.md#time-a-top-ten-report).

All 16 heap probes ran before the two clocks. Each workload had
a throughput schedule, then a separate latency schedule. Each began
with an excluded warm-up pair followed by six measured pairs, Lists
first in odd rounds. All 112 pairs passed on the first attempt:
**32 warm-up and 192 measured processes**, no deferrals, discarded
attempts or missing peaks. The latency processes retained 19,200
measured call durations as exact frequency bins.

An independent Python audit reconstructed the probe and clock bindings,
checked all eight original logs against the archive and recomputed
the paired measurements and decisions. The local Rust replay matched
all 391,284 bytes of the hosted report. Tests on disposable copies
rejected 185 mutations, including 171 with newly computed bindings.
One missing primary peak or an increase in any one of the three heap
measures blocked the recommendation.

<details>
<summary>SHA-256 checks for the top-ten study</summary>

The four CSVs matched the [Retail input manifest](selected-history-anchors.json).
The workflow hashed the supervisor and both executables on the runner.

```text
0b31fcada22e1ef1bb7563bb9b03eb6e7ff142bd51b037beb3ec3cbdc169fb25  Cargo.lock
a2d7cd4033126acb08007043e70c2787fe0221298e5dfb1dca77933b0d108030  target/debug/xtask
4712f697edca59aa7d3dee247151389bf60d3c1314cde2fb5802930b4e6082e5  prefix_reports
73d39df1c4d044d5279bc2932a66ec2202495e2a7e2b8c23e35928bd027f1626  prefix_reports_alloc
1183473ee18f76db56ae9b097bbc1303182afcf4cac5c80b22f392df1170b036  prefix-reports.json.gz
82e9e8ebadae4cc70745bf474a2b1183aa4413df9c53e3979a681576f74886bf  prefix-reports --archive --json
```

</details>

After `cargo xtask retail --all-items`, [rebuild the answers](sparse-reports.py)
from the CSVs with the Python standard library. To check individual
reports on the bundled catalog, run the two allocation probes below.

```sh
python3 -B benchmarks/sparse-reports.py --prefixes
cargo build --locked --release --no-default-features --example prefix_reports_alloc
RAYON_NUM_THREADS=1 target/release/examples/prefix_reports_alloc examples/retail full discovery lists
RAYON_NUM_THREADS=1 target/release/examples/prefix_reports_alloc examples/retail full discovery csr
```

Substitute `ten` for `full` to store only ten scores per shopper,
or `ranking` for `discovery` to skip exposure and the breakdown by
purchase history. Compare `heap.answers.report`, `audit.ranked_sha256`
and `audit.visits_sha256`. The [probe](native/prefix_reports_alloc.rs)
checks every streamed `(ID, score)` against a full sort and compares
both per-query visitors **outside** the allocation counters. In Python,
each row contributes its top-ten length then its ordered IDs, all
little-endian `u32`, to the ranked digest. The discovery digest uses
the [same six fields](#measure-sparse-reports) at 1, 3, 5 and 10.

The [supervisor](../xtask/src/compare/prefix_reports.rs) checks both
CSV pairs, [score digests and row lengths](prefix-reports-anchors.json),
and all fields against the four corresponding rows of the October
BM25 Sweep. Only `ranking.rows` changes with the stored matrix.
The [timer](native/prefix_reports.rs) checks the first result against
the probe via the supervisor. It uses `black_box` and consumes the
score count on every call. Construction and drop are timed; validation
against the reference and JSON encoding are outside the report clocks.
The [collection command](#measure-on-a-quiet-machine) prints a directory
under `runs/`. For a local replay pass that path to `--archive`; keep
the eight `*-builds.jsonl` files next to `prefix-reports.json.gz`.

### Include the cost of building a profile

Test the live path on the bundled catalog without collecting clocks:

```sh
cargo run --quiet --locked --release --no-default-features --example live_profiles_alloc -- examples/retail f32 owned
cargo run --quiet --locked --release --no-default-features --example live_profiles_alloc -- examples/retail f32 borrowed
```

Both commands visit 3,351 shopper IDs. Compare `history_sha256`,
`profiles_sha256`, `eligible_sha256` and `answers_sha256` inside `output`.
The four strings must match across methods. `events` counts one full
pass after setup. `buffer_bytes` counts the caller’s retained capacity.
Try `int8` in place of `f32` or use `data/shopping/retail-full` after
extraction. The [live protocol](live-profiles-protocol.md) specifies all
eight probes and the separate two-clock comparison.

### Check which products share a word

```sh
cargo run --quiet --locked --release --no-default-features --example inverted_cosine_alloc -- examples/retail f32 rows
cargo run --quiet --locked --release --no-default-features --example inverted_cosine_alloc -- examples/retail f32 postings
```

Compare `output.answers_sha256` for the top 50 and `overlap.sha256`
for **all** eligible products with positive cosine. The latter check
runs outside the allocation counters. Both calls find 161,244 overlaps
and 33,975 zero scores in the shortlists. `overlap.work` counts nonzero
query features and visits to the full posting lists for Postings only.
Try `int8` on `data/shopping/retail-full` to see query features
[disappear after rounding](inverted-cosine-protocol.md#fix-the-requests-and-the-work-counts).

## Use a fresh GitHub-hosted runner

Under **Actions → Measure Retail recommendations → Run workflow**,
choose `main` and select each outstanding study. All boxes start
unchecked. For `inverted-cosine` alone, select **Sparse cosine by product
row or feature posting list**. For `prefix-reports` alone, select
**Top-ten reports from short and uncapped sparse scores**.
The [manual workflow](../.github/workflows/retail.yml)
uses one Ubuntu 24.04 runner. It rebuilds the full extract, runs the
chosen studies one at a time and checks the digests of the inputs,
supervisor and workers. Each timing uses one CPU caller. A hosted VM
may share hardware; compare the paired methods within each workload.

Download `retail-RUN_ID-ATTEMPT` from the workflow summary. After
unpacking, look for `host.txt` (revision, toolchain, OS, CPU and memory)
and `inputs.sha256`. Each completed study has:

* `*.json.gz` — the raw measurements and, for dense filtering, the
  ranking traces;
* `*-builds.jsonl` — the accepted and rejected attempts in launch order;
* `workers.sha256` — hashes computed from the actual binaries;
* `report.json` — the full replay, including paired measurements.

An interrupted job may leave just a subset of these files. Replay
requires the complete study and its logs. The workflow keeps the
artifact separate from the published results in the repository.

See the [collection rule](retail-collection.md) for the first valid
schedule, the interrupted macOS job and handling partial results.

## Replay a local or downloaded study

Replace the example directory with the one printed by the command
or unpacked from the workflow artifact. Use the same source revision
as the collector.

```sh
cargo xtask selected-history --archive runs/selected-history.YOUR_ID
cargo xtask selected-history --archive runs/selected-history.YOUR_ID --json > replay.json
```

Substitute `csr-cosine`, `inverted-cosine`, `live-profiles`, `prefix-reports` or
`dense-filter` in both the command and the directory name for the
other studies. Keep the files together. The
replay checks the logs against the compressed attempts and the frozen
inputs and answers. Each side reports the **median of six processes**.
Paired Δ is the median of six differences, candidate minus control.
Higher throughput ↑ is better. Lower warm time, p99, process wall time
and peak RAM ↓ are better. The latency clock runs in its own
processes. A missing peak stays unavailable.
