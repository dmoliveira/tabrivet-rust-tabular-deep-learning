# Can the default 32-wide network score faster?

16 December 2026 (Sydney), before changing `src/model/row.rs` at
`7205bac`. The [width-16 study](rank-projection-protocol.md) tested
ranking. Test a separate 32-output path on regression and binary
classification with the default hidden width. Primary: **warm ns per
single encoded Abalone Scalar row ↓**, dense input.

## Inputs and endpoints

Use the six **TabRivet, seed 42** Scalar and Ramp 9 checkpoints from
the [numeric comparison](results/native-piecewise.json). Reuse the
complete validation matrices, in file order. Require matching model
content, fitted float32 bytes and validation prediction CSV digests.
No refitting, model selection or test rows during the comparison.

| Order | Validation rows | Inputs · Scalar / Ramp 9 | Blocks | Passes per process |
| --- | ---: | ---: | ---: | ---: |
| Airfoil | 307 | 10 / 18 | 2 | 512 |
| Abalone | 453 | 19 / 27 | 1 | 384 |
| Bank | 8,238 | 60 / 68 | 1 | 20 |

For each dataset, use Scalar then Ramp 9. For each model, run **one**
row per request and then **up to 64**, keeping the last short batch
on each pass. In both cases measure:

1. `predict_transformed` on the fitted dense rows.
2. `predict_sparse` on the same nonzero values, in column order (CSR).
3. `predict_embeddings` on the saved model's last hidden vectors.
   This is a control: only the original output head and decoding run
   inside the clock. Preparing the vectors still contributes to wall
   time and process peak.

Each request includes returning, consuming and dropping the predictions.
Exclude loading, preparing inputs, the first request and one verification
pass. Check every prediction against the original export. Check the
float32 bits of every hidden value between builds and input formats
and both batch sizes. In separate instrumented workers require identical
warmed allocation counts and byte totals per pass for each build pair.

## Candidate and comparison

Generalize the fixed-size local sums in the native CPU kernel to widths
16 and 32, preserving the dynamic fallback. Introduce no new heap storage
or copies of packed weights. Keep bias first, ascending input order,
separate float32 multiply/add, zero skipping, scalar head and SiLU.
Check cancellation, signed zeros, overflow and neighboring widths.
Run native release tests, inference-only, native training and CPU
LibTorch checks. Check width 16 against the old build too.

Use identical Rust worker sources, release `--no-default-features`, one
CPU caller and no training or other benchmark jobs running alongside.
Record binary digests. As in the [ranking comparison](rank-projection-protocol.md),
use one process clocking the whole loop, then a separate process clocking
individual requests. For each clock and workload run one excluded process
per build, then **six pairs**, previous first on odd rounds, candidate
first on even rounds. Include all 1,008 timing processes and 72 allocation
probes. Report the first complete valid experiment; document invalid
runs before replacement.

Report median warm ns/request ↓, calls/s ↑, whole-process wall time ↓,
peak resident bytes through exit ↓ and MiB ↓ from outer-clock processes.
Leave unavailable peaks null. For the latency processes use median
nearest-rank p50, p95 and p99 ↓, counting observations below one clock
tick as zero. Take differences inside pairs, then their median. Divide
the paired change by the previous median for percentages. Use signed
integer middle sums to decide inclusive thresholds.

## Adoption

Require correctness and all of the following:

- Primary warm time down at least 5%, at least five of six pairs faster
  and paired p99 increase at most 5%.
- At least 20 of 24 dense and CSR workloads have at least five faster
  pairs and a warm time reduction of at least 5%. None has a paired
  median warm time increase above 2%.
- All 24 have a measured paired peak RSS increase at most 1 MiB.

Show any p99 increase over 5% and all twelve cached-vector controls.
Do not use those controls to select the candidate. If it misses, keep
the existing kernel and report the result. This experiment does not
measure preprocessing, training speed or accelerator inference.
