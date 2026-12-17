# Can we serve class shortlists without allocating per request?

17 December 2026 UTC. Freeze before adding the session, at
`3a5d89b2e165237506c5f9c4e2720e05e390c0a8`. Compare two public CPU
interfaces in **one build**. Owned returns a vector per row. Session
borrows one list at a time, suitable for a caller that can consume each
result immediately. Both must return the same class IDs and `f64` bits,
even on the last partial batch. Keep Owned for callers that need to
retain their results. Success here concerns allocator work, not speed.

## Eight fixtures

Use the original Apple M5 Pro fits. The first two datasets come from
the [independent comparison](shared-ensemble-protocol.md); the last
from the [visitor study](README.md#next-section-prediction), full
[recipe](../examples/msnbc/next.yaml). All are UCI CC BY 4.0.

| Dataset and extraction | Train | Validation | Channels | Width × blocks | Classes | k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Spambase](../examples/README.md#spambase) | 2,871 | 875 | 114 | 48 × 1 | 2 | 1 |
| [Digits](../examples/README.md#handwritten-digits) | 3,054 | 769 | 128 | 96 × 2 | 10 | 3 |
| [MSNBC](../examples/README.md#predict-the-next-news-section) | 172,530 | 37,053 | 103 | 32 × 1 | 17 | 3 |

In table order, run Solo (`Predictor`, seed 42), then Mean (resident
`Ensemble`, seeds 42, 7, 123 in order) for each dataset. Finish with
Scaled Spambase, then Scaled Digits, using the [pinned shared fits,
temperatures, selection inputs and top CSVs](shared-scratch-protocol.md#same-models-same-inputs).
These two use **425 and 364** rows respectively, the same `k` as above,
and `TemperatureScaled` over three jointly trained members. Compare
within a fixture only. No new selection, refitting or test data.

SHA-256 below: content digests in model order, then exact file bytes.
The Solo and Mean reference files came from the inference-only CLI
(`31f7f8f90f8661bdeb7c8494d2322062ac46fd5b90074c402048f1f964aba20b`)
before implementation, `predict` and `ensemble`, batch 512, one thread,
with `--top-k K` for the ranked output. Full uses class order. All
include headers, round-trip decimals and LF endings.

```text
cbafc940b2b175d715e171129634aa1f99d0a188c9bfc5bf3abff845d464d4aa  spam/42
55570fbcd3db2535a745829c9018f154e4f9279e9c34f4e21e0f7c17c566b1e9  spam/7
c3fc52d8b15ba25366cd37ac684f2435b3dfc7e7df0008cf27bc2a54f3cc5f56  spam/123
6faac1aeb3bc72829f680eebe2f224f61e642c562997a3386dd1b3363489e3bd  digits/42
710655e84889855cc940cff567454a2b6b4561c876ef8cbc738eb4a85c441f3f  digits/7
c9e9494b9b389d993b3275dfe6a771af10454f3c1bf458bc454188933bc8b9ec  digits/123
712379f39999b588a5dbb69e4a7f712e3dc38be6530b9dcd2f9f18e0827b9081  msnbc/42
37485c88c97685686e1d6c33a0a59397b790c6af9546217acfc3e4ee9efbbae0  msnbc/7
bc475bdc76ebaabdf42e40eb2e04522c670ce30ff5e587b82ff12fcb50efbdef  msnbc/123
61c1d48afa43f41ec87b09bbace4c573be8b7dde59efbbe174c99e6bd57f9d8c  spam/validation.csv
9abffb4f7141ede8ce3b15653fcd424f59025f773d9db3d20b799d56bfde709e  digits/validation.csv
ddf133d0005cba8e2d682938ded8e0ff28c300ea8a549863c7f7472370033489  msnbc/validation.csv
3fa024e326e424cb00574813b794e33f3a8e90128006aed5c55ea494b30ac83a  spam/solo.csv
13e52bbfb7fe7bbcb7ff0c044b37e443dfa92fc81752ddf3aee0cd98a618be87  spam/solo-top.csv
873e08ca3420e42f06cc7860483774fb054b2e62e1945c77410c6773701d0c38  spam/mean.csv
3a4474cd9fb37941c28c80577831627ad13420f299edc27043e8de5f78a08f51  spam/mean-top.csv
4cf5d2bd919a736811511495b22ac46464816708f78e09537671f3cb8980484c  digits/solo.csv
467ee5342bfd1984d451b37a9e2c6f806ccf4d6be65e80786c07f2bb1d398a5f  digits/solo-top.csv
2927d80f3afa32ca4a75c770a4342fd734649c7ba5ff9d69c4600124fbf39ab8  digits/mean.csv
9fc1179d4ffd1723d61d4645194b20be955292db3c934c80c1ca92f03283da5a  digits/mean-top.csv
c3fabf4c5ee0aef707f7872e7d367a8a054d467a8e26df28b1e330b6a0db4f91  msnbc/solo.csv
43240c53c7a9338bbff712bec25cf2b62fd3b44978ee03c2434cf806c0f7a9a3  msnbc/solo-top.csv
0aa25a292f29d1b1ce9d983343e47742aec9b370a20b865a6270a163a40a5703  msnbc/mean.csv
532b5d9b61cce9d89fb23d9c540158d6797f6dde56f5b83b552bf3dda78d1802  msnbc/mean-top.csv
```

## 80 matched comparisons

Run one fresh process per fixture, one copy of each model. Use the same
locked `--release --no-default-features` executable, Rust 1.100.1,
64-bit, `RAYON_NUM_THREADS=1`, `stats_alloc` 0.1.10. Record its digest.
Prepare borrowed rows in file order. Check every output against the full
probability reference and the pins. Sort unscaled means descending,
smaller class ID first on ties. Solo has no ties on these files; test
ordering on original logits including rounded ties separately. Keep the
full distribution's probabilities. No filtering or renormalization.

First use the direct row API. Then at batch sizes 1, 32 and 512 each,
run Rows, Dense and CSR, in that order. Rows and direct calls include
numeric and categorical encoding. Dense and CSR use `transform_batch`
and `transform_sparse` outside counters. Do not count input preparation,
loading models, calibration setup, reference construction or formatting.

Run [allocator controls](native/allocations.rs). For each comparison,
count construction of one fresh session separately. For Owned then
Session, check one cold traversal and one warmed traversal of the whole
file. Count each separately. Include producing and consuming each list
and dropping owned outputs. Check list length, order, class IDs, exact
probability bits, callback indices and total deliveries with a consumer
that does not allocate. Confirm all heap requests balance with frees,
including the final session drop. Keep the first complete valid
collection and disclose any failed attempts.

Report cumulative allocated bytes ↓ (including positive reallocation
growth), heap requests ↓ (allocations plus reallocations), session
buffer capacity in bytes, inline session size and process peak RSS
where available. The peak covers **both** routes and all setup for the
fixture. Do not attribute it to either API. Keep missing peaks null.

**Primary:** MSNBC Mean, direct row, three suggestions. Require exact
answers everywhere and zero Session heap requests after construction in
both traversals of all 80 comparisons. Charge construction once against
one complete warmed pass: require at least **95% fewer bytes and
requests** in the primary and no increase in either count anywhere.
Report all outcomes. A speed claim requires a separate timing study.

## What does averaging change for a reader?

Separately replay the [archived validation scores](results/suffix.jsonl.gz)
from the [network and XGBoost 3.4.1 study](results/native-suffix.json).
Use all 37,053 visitors once. Compare Solo with equal-weight Mean
in `f64`, then the seed-42 tree reference (the three tree streams were
identical). Count first-choice and top-three hits ↑, fixes and losses
against Solo, log loss ↓ and multiclass Brier ↓, overall and separately
for stays and switches. These groups require the actual sixth request.
Use the original scoring arithmetic. Also count how often a class in
the Mean top three is missing from **all three** member top threes.
Show the first such visitor if any and the first top-three fix and
loss in input order. These are validation examples, not a test or a
new model selection rule. No additional XGBoost fitting or timing.
