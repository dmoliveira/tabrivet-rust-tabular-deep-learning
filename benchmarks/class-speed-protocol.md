# What does it cost to serve a borrowed shortlist?

17 December 2026 UTC, at `458a91f676ca5aef281d79c05a1adcbf209c6540`,
before implementing the timing worker. The [allocation comparison](README.md#class-shortlist-sessions)
found fewer heap requests across 80 passes. Here the question is time
and peak RAM on a **different host**. A caller consumes every ranked
list immediately. Compare **Owned** with **Session** in one executable.
Primary: **MSNBC Mean · Direct 1 · three suggestions**. Report every
batch and input, including slower results. Keep the owning API for
callers that retain all lists.

## Freeze the library and data

Use one fresh GitHub-hosted Ubuntu 24.04 x86-64 runner, Rust 1.100.1,
default release settings, native Rust CPU backend, one inference thread
and `RAYON_NUM_THREADS=1` for prediction. No custom target CPU flags.
Require Git tree `374036a6ceee737f7c40d4f1463bec2ead43b0f6` for `src/`.
Build one `cargo build --locked --release --no-default-features
--example class_calls` worker without allocator instrumentation, and
a separate locked release training CLI. Keep the runner and compiler
details, collector revision, worker sources and executable SHA-256s.
Take the executable hashes independently before collection and check
again after it. The following SHA-256s must match:

```text
5a57e44e6854c54458f972f622cb338181afb8f8e4e1bb5d8c2821417736c472  Cargo.toml
0b31fcada22e1ef1bb7563bb9b03eb6e7ff142bd51b037beb3ec3cbdc169fb25  Cargo.lock
c1ea60c1626cbf7b48aba9023b256acf037f896d4812f4ad730ceb6e80e40fda  benchmarks/native/call_clock.rs
753d4e989d51e04b9d161ba7654ac4c5bdb4accd5fed68d08c9d3a02349c9abe  benchmarks/class-session-protocol.md
128ed1b1bafb9d63d8b5a7542ac9b51d92d5b9fd359ae3d072a155f8197b6249  benchmarks/shared-scratch-protocol.md
fd0fc07009140b7ed9f6171cbddc86512160b99df3591b342be5ea83752548a3  examples/ensemble.yaml
bd93e0c0f4cec99d8854c29bb56e000fe9820669ff9bad1bbd4f23a716e5d34a  examples/spam/classifier.yaml
975dd85b5958d8ad7b0c97fc23dacad0cbd00a24bb438096b218d0ebb7b598c7  examples/digits/classifier.yaml
fb5ad6854bd5ec3c25b563b62bffb30137569d12a42f39ac925a7c35c7a5f3d9  examples/msnbc/next.yaml
da11857a9cf4f6a89df4ab24a34cea4338cabf637566428438e06a6701c8e391  examples/spam/train.csv
2b0a5e862ea25ad9fa071e2b1e73517ab92769a974d8f510d9b608b5c3c7593f  examples/digits/train.csv
c6657d6683e6666340d51d831ffe5d69d502edba2495e75e74f3b21e429866a4  examples/msnbc/train.csv
61c1d48afa43f41ec87b09bbace4c573be8b7dde59efbbe174c99e6bd57f9d8c  examples/spam/validation.csv
9abffb4f7141ede8ce3b15653fcd424f59025f773d9db3d20b799d56bfde709e  examples/digits/validation.csv
ddf133d0005cba8e2d682938ded8e0ff28c300ea8a549863c7f7472370033489  examples/msnbc/validation.csv
```

Fit the [eight fixtures](class-session-protocol.md#eight-fixtures)
once on this runner. Use `tune` with `examples/ensemble.yaml` for
Spambase, Digits and MSNBC in order, one fixed recipe each, seeds
42, 7, 123. Train with the recipe threads: one for Spambase and MSNBC,
two for Digits. Solo uses seed 42. Mean loads the three resident models
in that order. Then run `cargo xtask shared-fixtures runs/classes/scaled`
once for Scaled Spambase and Scaled Digits (seed 42, skip Airfoil).
Use the same [training, selection and calibration roles](shared-temperature-protocol.md#four-disjoint-roles)
as before. Keep the original validation file for each Solo and Mean
pair, the fixed selection file for each Scaled pair and the input
hashes from the two allocation protocols. No test exports or new
selection rule. Keep the selected epochs, model content
digests, temperatures and input hashes. Host arithmetic can change
fits: require identical saved models **within** a workload.

## Verify before timing

Export a full and a ranked CSV per fixture with the training CLI,
`predict` or resident `ensemble`, CPU, one thread, batch 512, including
the temperature on both Scaled exports. Keep all 16 files. Before any
timing, run Owned then Session in separate untimed verification processes
on each workload in the order below. Check full distributions and
reconstruct both CSV hashes. Solo ranks logits; require no probability
ties on these files so the reference can recover that order. Mean
ranks ordered `f64` mean probabilities. Scaled ranks the Raw shared
mean and returns calibrated probabilities. Smaller class IDs win
exact ranking ties. Compare every ID, `f64` probability bit, row
index and list length with the reference. Preserve the whole-distribution
probabilities. Any verification failure invalidates the collection.

Bind the schedule to that verification, source and binary identities,
model content in order, sidecar, CSV digests and fitted matrix hash.
Hash the fitted input in row-major little-endian `f32` order with both
zeros encoded as positive zero. Verify Dense and CSR against the raw
encoding. Keep the original input order and final partial batch. In
every timed process check the first call and a complete untimed pass
on its own API, including the exact round-trip ranked CSV digest.
Avoid constructing a full-file probability matrix in a timed process:
the independent full-reference check belongs in verification.

## 80 matched requests

Follow the [allocation order](class-session-protocol.md#80-matched-comparisons):
Spambase Solo and Mean, Digits Solo and Mean, MSNBC Solo and Mean,
then Scaled Spambase and Scaled Digits. For each, run Direct 1,
then Rows, Dense and CSR at each batch cap 1, 32 and 512, in that
order. Direct takes a raw `Row`; Rows takes a slice. Use one fixed
`k` and one session per Session process. A pass visits the entire file.
Each cell gives **passes × calls per pass** for one process.

| Dataset and model | Rows | k | One row | Up to 32 | Up to 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spambase Solo, Mean | 875 | 1 | 32 × 875 | 64 × 28 | 256 × 2 |
| Digits Solo, Mean | 769 | 3 | 32 × 769 | 64 × 25 | 256 × 2 |
| MSNBC Solo, Mean | 37,053 | 3 | 1 × 37,053 | 2 × 1,158 | 8 × 73 |
| Spambase Scaled | 425 | 1 | 32 × 425 | 64 × 14 | 512 × 1 |
| Digits Scaled | 364 | 3 | 32 × 364 | 64 × 12 | 512 × 1 |

For each workload run the [outer clock, then the individual clock](native/call_clock.rs).
For **each clock** run one excluded warm-up pair, Owned then Session.
Next run six measured pairs, Owned first on odd rounds and Session
first on even rounds. Always launch fresh processes sequentially.
Finish all compilation and fitting before starting. Apply the
[build guard](story-filter-isolation.md) to every pair, including
warm-ups. Record every attempt. Retain the first clear pair per slot.
Expect **160 verification processes**, **1,120 accepted timing pairs**
(320 warm-up and 1,920 measured processes), **10,442,880 measured
calls** and **90,735,984 measured rows per clock** across both APIs.

Separate load and input preparation, session setup, and the first call
through delivery into preallocated caller storage. Keep the first
answer to check later. Report session buffer capacity separately.
Warm calls include input checks, encoding on Direct and Rows, scoring,
calibration where applicable, selection, `black_box` consumption of
each list by slice and dropping owned outputs. Dense and CSR use
prepared matrices. Exclude setup, reference checks, hashing, I/O and
timing-sample sorting from both warm clocks.

## Decision

Use outer-clock processes for warm time per call ↓, calls/s ↑, rows/s ↑,
load and preparation ↓, session setup ↓, first call ↓, process wall
time ↓ and peak RSS through exit ↓. The latter two include verification.
Keep missing peaks null. Compute nearest-rank p50, p95 and p99 ↓ per
call **in each individual-clock process** before pairing, retaining
zero ticks. Use one-based ranks `ceil(p × calls / 100)`. Archive exact
nanosecond histograms, pair order, rejected
attempts, all process readings and verification identities for replay.
At 512 calls, p99 is observation 507: interpret
tails as measurements on this runner. Show both medians and medians
of paired Session minus Owned differences. Use the Owned median as
the denominator for paired percentages; return null if it is zero.

Apply the [same speed thresholds](shared-speed-protocol.md#decision)
independently to each workload. Require matching answers, **at least
five of six** strictly faster warm pairs, paired warm reduction
**at least 10%**, paired p99 increase **at most 5%**, and paired peak
increase **at most 1 MiB** with all 12 outer peaks present. Decide with
signed integer middle sums. Flag warm or p99 increases over 5%, peak
increases over 1 MiB and unavailable peaks. Report every miss and the
primary result. Keep the first complete valid hosted collection and
document failures before retrying. Local and synthetic checks cannot
replace or extend it.
