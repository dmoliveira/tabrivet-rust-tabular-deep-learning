# Should a 48-wide residual block use fixed accumulators?

20 December 2026 UTC. Frozen before implementing or timing the change.
The earlier [scratch comparison](../docs/shared-speed.md) found a 27.73%
warm increase for **Scaled Spambase, top 1, Rows up to 32**. Use that
request as the primary here. It includes raw encoding, three shared
members, temperature scaling and one owned choice per message. The old
timings are motivation only. Neither old executable is a baseline here.

## One change

Start both sides at `3c555fa61e269db79ebb6587a279885c1e3da2ef`,
`src/` tree `d3b8d316c70d830cf90f249e35e1fa16a4b49651`. **Generic**
uses the original code. **Fixed** changes only `RowNetwork::residual`
in `src/model/row.rs`. When the output width is 48, call the existing
`Layer::dense_fixed::<48>` with an empty categorical suffix instead of
`linear`. Keep every other projection and dispatch rule. Record the
patch, both file hashes and both trees before any clocks. Use isolated
checkouts; leave Generic in production until the decision.

The hypothesis is that holding 48 independent sums locally reduces
loads and stores in each 48 × 48 projection. It may also increase
register pressure or affect code layout elsewhere. Keep float32 bias
first, ascending columns, skip both signed zeros, round each product
before adding, then apply the same SiLU and residual addition. Keep
the member order, averaging, class ranking and thread boundaries.

Use a fresh GitHub-hosted Ubuntu 24.04 x86-64 runner, Rust 1.100.1,
clean target directories, `cargo build --locked --release
--no-default-features --example shared_calls --example shared_alloc`,
one CPU inference thread and `RAYON_NUM_THREADS=1`. Record host,
compiler, code and executable identities. Check independent executable
hashes before and after collection. Both builds must share these files:

```text
5a57e44e6854c54458f972f622cb338181afb8f8e4e1bb5d8c2821417736c472  Cargo.toml
0b31fcada22e1ef1bb7563bb9b03eb6e7ff142bd51b037beb3ec3cbdc169fb25  Cargo.lock
291887a09c40530b73eacd3703739e9011bd421e57dabb5fa80a2d16b3c4d88c  build.rs
93569a2f12b7978da0c5cfb333391df9eeec322713f24343f56f943dc4855a05  examples/shared_calls.rs
c1ea60c1626cbf7b48aba9023b256acf037f896d4812f4ad730ceb6e80e40fda  benchmarks/native/call_clock.rs
1941bd4256a9e5a530ead08311ff724956dc014110d9a404c83e5fcccacbec7d  benchmarks/native/shared_alloc.rs
1bf9801e983170749fe6e23c1f67e5354809d7f2bf4313a95298546edb6da801  benchmarks/native/allocations.rs
27f9e11db40ad2d102d12eed8d81ac8f5a7d070e5ed3cb0568f729a5aec0c71f  benchmarks/native/shared/inputs.rs
fcb6748169d316a77aa6896545ec3c317ffd7e841573db6a373c155d445d93da  benchmarks/native/shared/answers.rs
128ed1b1bafb9d63d8b5a7542ac9b51d92d5b9fd359ae3d072a155f8197b6249  benchmarks/shared-scratch-protocol.md
```

## Before timing

1. Check residuals and final outputs bit for bit against scalar,
   output-major arithmetic at widths 47, 48 and 49, including cancellation,
   signed zeros and repeated blocks. Exercise mixed features, empty CSR,
   raw and scaled ranks, borrowed sessions, individual heads and 63/64/65
   rows with and without a two-thread pool. Make all builds before timing.
2. Fit once with `cargo xtask shared-fixtures` on the runner. Use the
   [same seed 42, three UCI recipes and nine CLI references](shared-speed-protocol.md#same-fitted-inputs-and-answers).
   Airfoil has 887 train / 307 selection rows, Spambase 2,871 / 425
   plus 450 for calibration, Digits 3,054 / 364 plus 405 for calibration.
   Use the training profiles and freeze these models and temperatures.
   No test inputs. Require all 55 verification pairs in the original
   order, Generic then Fixed, with matching content, sidecar, source,
   fitted matrix and answer digests. Check every class ID and probability
   bit, and the regression bits. Any mismatch stops the experiment.
3. Separately run `shared_alloc` in six fresh processes, the three
   datasets in order for Generic then Fixed, with the same fits and
   [55 warmed passes per side](shared-scratch-protocol.md#count-heap-work-separately-from-time).
   Check exact CSV digests against the nine references, allocator controls,
   balanced releases, and the 64-bit owned-answer layout. Expect no scratch
   allocations. Reject any increase in allocations, resizes, allocated
   bytes or largest retained answer. Record these process peaks separately.
   No counting allocator in the timed workers.

## Schedule

Time exactly **26** cases in this order. Indices below are zero-based
positions in the [55-case declaration](shared-scratch-protocol.md#55-matched-passes).

| File and width | Cases | Indices | Role |
| --- | --- | --- | --- |
| Airfoil · 32 | Raw, full, Dense 1 | 2 | Control |
| Spambase · 48 | All 14 single-row and 10 batched requests | 7–30 | Affected |
| Digits · 96 | Scaled, top 3, Rows 32 | 53 | Control |

Primary: index **29** there, **23** in the timed subset. Preserve all
rows and file order, including the last 9 messages or 12 digits. Use
the [two clocks and pair guard](shared-speed-protocol.md#separate-throughput-and-latency)
unchanged. For each request run the outer clock, then individual-call
histograms. For each clock use one excluded Generic/Fixed pair, then
six measured pairs alternating first side, Generic first on odd rounds.
Use fresh sequential processes. Keep every attempt and the first clear
pair per slot. Use 64 passes for one row and 128 for batches up to 32.
That is **364 accepted pairs**, 104 warm-up and 624 measured processes,
**5,038,848 calls and 11,892,480 rows per clock** across both sides.

Report warm time/call ↓, calls/s ↑, actual rows/s ↑, p50/p95/p99 ↓,
load and setup ↓, first call ↓, wall time ↓ and peak RSS through exit ↓.
Use nearest-rank histograms including zero ticks. Show the six pairs,
side medians and median of paired Fixed minus Generic differences. Divide
changes by the Generic median. Keep unavailable peak counters null.

## Decision

Require exact answers and heap checks everywhere. A timing case qualifies
with at least **5/6** strictly faster warm pairs, **≥10%** lower paired
warm time, paired p99 increase **≤5%**, paired peak increase **≤1 MiB**
and all twelve outer peak readings. Use signed integer middle sums.

Adopt Fixed only if the **primary qualifies**, at least **12 of 24**
affected cases qualify, and **none of the 26** has a warm or p99
increase over 5%, a peak increase over 1 MiB or missing peaks. Report
both controls separately; they cannot add to the 12. Publish misses
and the first complete valid hosted schedule even on rejection. Record
failures before retrying. Local verification and synthetic clocks are
checks only. Do not extrapolate to other widths, hosts or training.
