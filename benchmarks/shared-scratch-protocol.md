# Can shared predictions reuse one row of scratch?

17 December 2026 UTC. Freeze the comparison at
`d8a7f8f309f57526a09eede7cc3fb11d4921c6e7`, before changing the native
kernel. A three-member serial call currently builds three logits buffers
and three pairs of hidden and residual buffers. The public API returns
owned answers. Can we avoid most temporary heap requests while keeping
those answers, including the last bit of every probability?

## Same models, same inputs

Use the retained native Apple M5 Pro fits below, seed 42, three shared
members, original recipe threads (1, 1, 2). For [UCI Airfoil](../examples/README.md#airfoil-self-noise)
use the [shared ensemble](shared-ensemble-protocol.md#fixed-design)
validation file. For [UCI Spambase](../examples/README.md#spambase) and
[UCI Digits](../examples/README.md#handwritten-digits) use the
[selection files](shared-temperature-protocol.md#four-disjoint-roles)
and fitted temperatures from the local calibration rehearsal. All three
datasets are CC BY 4.0. No new selection, held-out scores or retraining
for the comparison. A fresh reproduction may train once and supply the
same resulting files to both builds. Compare only within a machine.

| In order | Train | Selection | Fit T | Channels | Width × blocks | Selected epoch | T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Airfoil | 887 | 307 | — | 10 | 32 × 2 | 147 | — |
| Spambase | 2,871 | 425 | 450 | 114 | 48 × 1 | 17 | 1.13991230314942 |
| Digits | 3,054 | 364 | 405 | 128 | 96 × 2 | 18 | 0.9602207766381418 |

SHA-256: use **content** digests for models, exact file bytes for CSVs
and temperature JSON. The first three Raw exports are the existing
selection answers. The two Scaled references use the original CLI
with `predict --temperature`, batch 512 and one thread. Construct
shortlist references directly from the decimal columns in those files.

```text
7a0d912da01eb6c950f136b73759c51196581e451d4ce093a47a3f4d84530f82  airfoil/model
331c6f002cfcf28f261584e34ba87600ff4182535d7aea41aec5e1308a1dda3b  spam/model
502e3e2a6ccbf6dcc1a53c8ef6cb876a727f9e45e2ab85736beb6d4edcf10314  digits/model
62d4c3fac493c13b49cd1b61e8f95978114ae0fc86fd7aa7186717039d4fcfff  airfoil/validation.csv
f966d02558af411ddddd60d7dc84a03f45881b9f993096c2a678777fbb5ba888  spam/validation.csv
485fe6841e65f783dfe100c00b6dedf81c80c56e5837f350939e14a09b854553  digits/validation.csv
5967e8519c942fa49bc2dd1d6fcc450e31d207cb76273b2893866dbaef85fb03  spam/temperature.json
f025f8615791118657dc1f4e184b5edcf7ee48177f28321300f15a5150d8900e  digits/temperature.json
71cadd609dffcbe667da7766758c5d52682a4cb525699b2da20a9728b70526bb  airfoil/raw.csv
fed34dcf0d6caebb9d35db2c45acb78024fc37b8eb81971bc27036a300e248f0  spam/raw.csv
7fcfecf94a20c48268dbf79c056519682c2dc5aa1b9c375962c61b4e7dc1c3a3  spam/scaled.csv
fb25f4d33bf379f4016ac6f7149b33ec0b50c9681816bf707cdf5fbcb2090c01  digits/raw.csv
672b0416107f703fa9cc7c5f9e82c0acd0579a27ebace01265f9fc09f2f378bc  digits/scaled.csv
f4d8bc7acddfb48ee0e0146d6f08f5ac755d7f567466ce4cbf3ae00ac7dea540  spam/raw-top.csv
dae82e5200d24882afb82045b56594143d2bfd2c8d9fe96882cae71cade5bef1  spam/scaled-top.csv
e9906f6944c3c187407dd9ed5de7ff89ab6f941b9266168a5b50038713a50492  digits/raw-top.csv
ce966647ccdb7204578692eedcf7a67c2ec3d23cc9e794214b6831bc52054446  digits/scaled-top.csv
```

## 55 matched passes

Use one inference thread. For each dataset, run **Raw**, then **Scaled**
for classifiers only. Within each mode, first score full predictions,
then shortlists for classifiers (top 1 for Spam, top 3 for Digits).

| Output | Direct row | Batch 1, then batch 32 | Comparisons |
| --- | --- | --- | ---: |
| Full | `predict_mixed` or scaled `predict` | Rows, Dense, CSR | 5 × 7 |
| Shortlist | `top_classes` | Rows, CSR | 4 × 5 |

Rows passes borrowed `Row` values to the batch API. Prepare Dense with
`transform_batch` and CSR with `transform_sparse`. Keep file order
and the last short batch. Include raw encoding in Rows and direct calls.
Exclude file I/O, model loading, creating the calibrated view, request
preparation, verification and formatting. Each fresh process handles
one dataset. Keep one copy of the predictor in that process.

Check every answer against a full reference sweep. Rebuild the CLI CSV
including headers, original class order, shortest round-trip decimals
and LF endings. For shortlists, order by the **unscaled** probability,
then smaller class ID. Use the returned probability from the full
distribution, without renormalizing. Check IDs and `f64` bits, including
signed zeros. Compare all CSV hashes with the pins above for publication.
Also test single members, empty CSR rows, exceptional inputs, tied and
underflowing scores, mixed features, larger models, and both sides of
the 64-row parallel boundary outside these probes.

## Count heap work separately from time

Use the same allocation worker source in two locked `--release
--no-default-features` builds with Rust 1.100.1, 64-bit, `stats_alloc`
0.1.10 and `RAYON_NUM_THREADS=1`. Record both worker SHA-256 values.
Run the [quiet and growing-allocation controls](native/allocations.rs).
For each case, verify an uncounted pass, then count one full warmed
pass. Include every scratch buffer and the owned output. Keep each
answer alive until inspected, then drop it before the next call.
Stop the counters during verification. Check that allocation and free
counts and bytes balance per call and that dropping never allocates.
Keep the first complete valid runs and disclose failed collections.

Report **cumulative allocated bytes ↓** (including positive realloc
growth), **heap requests ↓** (allocations plus reallocations), and
**largest retained answer ↓** (heap bytes released by dropping one
returned answer). Also record process peak RSS where available, including
setup, verification and all cases for that dataset. The last two are
different measures; the counters do not measure stack use or latency.

**Primary:** Scaled Spambase, full prediction, Dense batch 1. The
[prior serving study](README.md#calibrate-the-shared-mean) flagged p99
for a single encoded message. Require identical answers everywhere,
at least **75% fewer bytes and requests** in the primary pass, and
no increase in bytes, requests or largest retained answer in any of the
55 comparisons. Keep all results regardless of this decision. A claim
about speed needs a separate paired timing study.
