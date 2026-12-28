# What did I just load?

Two files can both be called `best.safetensors` and need different
loaders. Start with the command that trained the model. You can inspect
either file without the original CSVs.

<img class="tr-cover" src="assets/bundles.webp" width="1200" height="400" alt="A strip of data passes from a reel under a magnifying glass and into a file box.">

| Trained with | Check the file | Load it in Rust |
| --- | --- | --- |
| `train` or `tune` | `inspect` | `tabrivet::Predictor` |
| `text train` | `text inspect` | `tabrivet::text::Predictor` |
| A custom sparse matrix | `Classifier::inspect` in Rust | `matrix::classifier::Classifier::load` |

## Check the class order

Which probability means “positive”? Try the [invented reviews](reviews.md).
Use the `runs` directory from the [quickstart](quickstart.md). If you
already have `soup.safetensors`, just run the middle command.

```sh
{{#include ../design/start.txt:bundle}}
```

Find `labels` in the JSON: **`["negative", "positive"]`**. Read the
second probability in each row of `runs/soup.csv`. The first two rows
give **94.01%** for “Delightful soup” and **3.14%** for “Disappointing soup”.

| What `text inspect` found | How to read it |
| --- | --- |
| `words: 84`, `trigrams: 349` | Each of the 433 retained features gets one input column. |
| `architecture.kind: logistic` | Each input has a weight for each of the two labels. |
| `parameters: 868` | 433 × 2 weights + 2 biases. At 4 bytes each, that is **3,472 bytes**. |
| `artifact_bytes: 7792` | The whole file also stores the ordered terms, labels, dimensions and checksum. |
| `embedding_width: 2` | `text embed` exports two raw scores. A ReLU model exports its hidden activations instead. |

`features` describes the encoder **as loaded**. If no triples survive
the training frequency filter, it uses words alone. `term_bytes` counts
the UTF-8 bytes of the retained terms, including the `~` markers on triples.
Neither count measures the memory of a running program.

## Load once in Rust

Run this [example](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/blob/main/examples/load_text.rs)
with the [inference-only build](install.md#standalone-cpu-prediction):

```sh
cargo run --locked --no-default-features --example load_text -- \
  runs/soup.safetensors "Delightful soup" "Disappointing soup"
```

Add `--expected` followed by the `content_sha256` you recorded at
training time to require that exact model. Check the ID on the predictor
itself: a path could point to a different file after a separate inspection.

```rust,ignore
use anyhow::{Result, ensure};
use std::path::Path;
use tabrivet::text::Predictor;

{{#include ../examples/load_text.rs:predict}}
```

Each call borrows the session’s probability buffer. To keep a result,
copy it with `scores.to_vec()`. [Try three messages](messages.md#try-three-messages)
and see how much memory one caller retains.

If you just need a report, call `tabrivet::text::inspect(path)?`.
It reads and verifies every weight, then discards it. For a custom
[sparse classifier](features.md#train-directly-on-sparse-rows),
`Classifier::inspect(path, max_bytes)?` returns the ordered feature names
and labels. Supply your own transformation from inputs to columns.
The text loader requires a canonical word and character dictionary.

## Best model or checkpoint?

Compare two files from the [flower run](quickstart.md):

```sh
cargo tabrivet inspect runs/flowers/best.safetensors
cargo tabrivet inspect runs/flowers/latest.safetensors
```

- **Predict:** `best.safetensors` contains the weights selected on
  validation and the fitted preprocessing. Its `progress` is `null`.
- **Check the last update:** `latest.safetensors` also records the
  optimizer, input fingerprints, training position and best result.
  Loading it for prediction uses the **current** weights. In our run the
  best epoch was **21**, but training stopped after **29**.
- **Continue training:** `cargo tabrivet resume runs/flowers` needs the
  run directory and the training build. If the latest checkpoint cannot
  be loaded, the trainer tries `previous.safetensors`. It checks the
  configuration and CSV fingerprints before continuing. For changed
  data, see [fine-tuning](training.md#choose-the-right-operation).

In Rust, `artifact::inspect(path)?.header.progress` distinguishes these
files. For scoring, `Predictor::load(path, Backend::Cpu)?` verifies the
tabular file and restores the profile. Use the [saved feature order](predict.md#use-the-rust-api)
when passing positional inputs.

For [jointly trained members](ensemble.md#train-three-members-together),
look for `profile.model.shared_members` in the header. One file contains
the common input and residual layers, a `head.j.weight` and `head.j.bias`
for each zero-based member `j`, and `input_factors` with shape
`[members, encoded channels]`. The checkpoint repeats that layout for the
optimizer moments and any selected snapshot. A single network keeps its
`output` layer and omits `shared_members`. To warm-start, match the member
count and fitted profile.

## Which files work?

The alpha reads **version 1** of each TabRivet format. A tabular file
can contain up to **40 MiB**, a sparse file up to **128 MiB**. Both
limit the header to **2 MiB**. Text files contain an inference model
only. To retrain one, keep its recipe and source data.

| Message or symptom | What to check |
| --- | --- |
| `expected a tabular model` | For a review or headline model, run `text inspect`. |
| `expected a sparse classifier` | For a table or training checkpoint, run `inspect`. |
| `unsupported classifier version` or `unsupported model format` | Check the producing revision. A version 2 header, for example, is rejected. Restore the matching reader. |
| Checksum mismatch | Compare against a trusted copy. Restore the complete file or use [checkpoint recovery](training.md#checkpoint-files-and-recovery). |

The `.safetensors` extension describes a container. Other libraries can
store different tensor names, shapes and metadata inside it. Keep the
writer revision, a few example inputs and their expected outputs when
upgrading. The [upgrade check](#test-an-older-writer) covers two v1
models. There is no general cross-release compatibility guarantee yet.

**Which hash?** `content_sha256` covers the inner model description and
the weights. It includes the ordered mappings for sparse files and
training state for checkpoints. Outer metadata keys can change order, so
whole-file hashes can differ for the same content. Check an independently
trusted file hash when you need byte-for-byte identity. A checksum inside
the file detects damage but cannot establish who made it.

## Test an older writer

Can the current inference-only CLI still score a model saved by
[v0.1.0-alpha.2](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/commit/e292d73bce64352b92e3075601353f9adc6ab9a8)?
Run this check from the repository root with Python 3.10 or newer:

```sh
# Only needed if the clone lacks the alpha.2 commit:
git fetch --no-tags --depth=1 origin refs/tags/v0.1.0-alpha.2
python3 -B scripts/check_model_upgrade.py -v
```

The test builds the writer from the pinned commit `e292d73` and the
reader from your checkout with `--no-default-features`. The old CLI fits
both models, saves them and makes the reference predictions. The new
CLI reads those same files. Linux CI runs both comparisons on each PR.

| Saved by alpha.2 | Four inputs for the current reader |
| --- | --- |
| Tabular v1 · Maintenance | A known machine type, a missing air temperature, an unseen type `Z` and a high-wear machine |
| Sparse v1 · Reviews | Two familiar phrases, an unknown word alone and the same word added to a familiar phrase |

The log records the revisions, input rows and reference predictions.
CSV columns, row counts and predicted labels must match exactly. Each
probability may differ by at most **0.000001** in absolute value.
The reader must also reject a copy of each file marked version 2 with
the corresponding error above and leave no predictions behind.
The test removes its temporary builds and models when it finishes.
It checks inference only. See [checkpoint recovery](training.md#checkpoint-files-and-recovery)
for continuing training.

## Measure save and load

Can you check a model with **97.66 MiB of weights** using less RAM
than that? Yes: `text inspect` peaked at **11.01 MiB** on the largest
example. Loading it for predictions took **107.45 MiB** because the
predictor keeps the weights.

<div class="tr-figures">
<img src="assets/benchmark-bundles-ram.svg" alt="Peak process RAM ↓: save 302.20 to 105.86 MiB, load 205.83 to 107.45 MiB, inspect 11.01 MiB.">
<img src="assets/benchmark-bundles-time.svg" alt="Operation time ↓: save 125.52 to 109.23 ms, load 63.89 to 56.95 ms, inspect 48.85 ms.">
</div>

**Before**, saving kept two additional copies of the weights: the
encoded tensor and the complete file. **After**, one buffer holds at
most **64 KiB** of weights at a time. The writer visits the weights
twice, first to calculate the checksum and then to write the file.
The loader decodes into the final vector. Headers, names and other
program data use additional memory.

### Try the same dictionary at two widths

Choose **23,104 terms · Logistic**, then **23,104 terms · ReLU 64**.
The dictionary stays the same. How much does peak RAM change for
inspection? What about loading for prediction?

<div class="tr-response" data-bundles hidden role="region" aria-label="Compare saving, loading and inspecting four sparse models over six rounds">
<template><!--
{{#include ../design/bundles-view.json}}
--></template>
</div>

Inspection stayed at **5.19 MiB** for both. The new loader went from
**3.97 to 9.61 MiB**. For both logistic models the CLI inspector
used *more* memory than the smaller Rust program that loaded the model.

### Six runs per operation

Read **before → after**. **Time ↓** covers saving through publication
or loading a ready-to-use predictor. **Wall ↓** also includes startup,
creating the example or checking the loaded model, and exit. **Peak
RAM ↓** is the highest resident memory of the entire process. Lower
is better for all three.

{{#include ../design/bundles-io.md}}

**Small models can cost more.** With 84 terms both process peaks rose.
At 23,104 terms the logistic model used less RAM but took longer to save
and load. The largest ReLU model improved on all three measures in all
six pairs.

`text inspect` runs in its own CLI process. Its timer covers verification
and collecting the report. It has no earlier equivalent.

{{#include ../design/bundles-inspect.md}}

<details>
<summary>Why can the median time rise when five of six saves got faster?</summary>

With 84 terms, the two median save times were **7.492 → 7.558 ms**.
Those middle observations can come from different rounds. Subtract
before from after **in each round first**, then take the median. The
paired change was **−0.0665 ms**. Negative means less time or RAM.

{{#include ../design/bundles-pairs.md}}

</details>

We generated four synthetic classifiers with four labels each. Both
builds read files from the other build and agreed on all names, weights
and probe probabilities. No training or prediction quality is measured
here. Each operation ran in a fresh process on an Apple M5 Pro, macOS
26.4.1, Rust 1.100.1. We excluded one warm-up and left the file cache
in place. The two writers alternated; the three readers tried all six
orders.

Replay offline with `cargo xtask bundles --archive`.
[Protocol, commands and raw measurements](https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning/tree/main/benchmarks#sparse-model-files)
· [Time a complete text CSV export](latency.md#how-much-does-word-lookup-cost).
