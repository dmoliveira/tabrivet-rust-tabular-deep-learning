# How much RAM does a sparse model file need?

15 December 2026 (Sydney). Plan recorded after a baseline smoke test,
before changing the storage code. The primary comparison is **peak RSS ↓**
for saving and loading the largest file. Record operation time ↓ and
wall time ↓ at every size, including any regressions for small files.

Use the same [native worker](native/bundle.rs) in two Rust release builds
with `--no-default-features`. Generate four synthetic classifiers:

| Terms | Classifier | What it exercises |
| ---: | --- | --- |
| 84 | Logistic | Small-file overhead |
| 23,104 | Logistic | A large dictionary with few weights per word |
| 23,104 | ReLU, width 64 | More weights for the same dictionary |
| 100,000 | ReLU, width 256 | Maximum default word count, near 100 MiB of weights |

All use four ordered labels `a` to `d`, words `t00000` upwards and
float32 parameter `((i mod 257) − 128) / 1024` at zero-based index `i`.
These are I/O stress cases, not fitted models or quality measurements.

1. Time `Classifier::save` including atomic publication, excluding fixture
   construction. Read each file with the other build outside the timer.
   Require one content digest, size and set of probe probabilities per case.
2. Keep one baseline file per size. On those same bytes, measure
   `text::Predictor::load` on both builds. Also measure the new CLI
   `text inspect` separately: it must verify the file without retaining
   weights. Loading checks every name and parameter after its timer and
   predicts on the first and last word together. Inspection must match the
   model identity, shape, labels and dictionary counts.
3. Use a fresh process per operation. Warm each once. Run six measured
   rounds in alternating order for the two writers and all six orders
   for the three readers. Keep warm-ups for verification only. Report
   medians and paired changes. Wall time and exit peak include the whole
   worker, including fixture generation or post-load checks. No cache flush.
