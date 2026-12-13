# Prediction and evaluation

Use the inference bundle for applications. It includes float32 weights, model
shape, feature order and fitted normalization. The original training CSV and
optimizer are unnecessary for prediction.

```sh
tabrivet inspect runs/flowers/best.safetensors
tabrivet evaluate runs/flowers/best.safetensors examples/iris/test.csv
tabrivet predict runs/flowers/best.safetensors incoming.csv \
  --batch-size 256 --device cpu --output predictions.csv
```

An input CSV can omit the target for prediction. Names matter, column order
does not. The result contains one row per input row. The writer commits a
new output only after the entire file succeeds. Existing files are never
overwritten by `predict`.

The full CLI uses one LibTorch CPU thread for `predict` and `evaluate`.
Pass `--threads N` (1–256) to change this. To reproduce validation scores,
match the training device, thread count and batch size. Parallel float32
reductions can change the last digits. The standalone predictor is
single-threaded. The Rust library leaves the host thread settings intact.

## Interpret the scores

- **Regression** reports root mean squared error, mean absolute error and
  R². Constant targets produce a null R². The model returns continuous
  predictions without clipping or rounding.
- **Binary classification** reports log loss, accuracy and macro F1. The
  columns `probability_0` and `probability_1` follow the class IDs. The
  larger probability determines the predicted class. Ties select class zero.
- **Multiclass classification** uses softmax and the same classification
  metrics. Equal maxima select the lowest ID. Macro F1 averages the F1 for
  all configured classes, assigning zero to classes with no observations
  and no predicted positives.

Validation chooses the lowest RMSE or log loss. Each metric accumulates
over records, including short final batches. Score only independent data
when comparing models for release.

## Use the Rust API

Load a predictor once and reuse it. Supply features in the saved order. Use
`None` for a missing measurement. Inside another Cargo package, add
`anyhow = "1"` and `tabrivet = { path = "../tabrivet" }` to
`[dependencies]`, adapting the source path to your checkout.

For [standalone CPU deployment](install.md#standalone-cpu-prediction),
add `default-features = false` to the TabRivet dependency. The example
below uses the same API in either build. Only the full build needs the
following library paths.

Set `LIBTORCH` to the absolute directory that contains `include/` and
`lib/` **before** building the application. A dependency's Cargo config
does not configure the parent project. A development example on macOS
can use the following commands from the parent application.

```sh
export LIBTORCH="$(cd ../tabrivet/.deps/libtorch && pwd)"
cargo build
DYLD_LIBRARY_PATH="$LIBTORCH/lib" target/debug/my-app
```

Substitute the name of your binary for `my-app` and point the code below
at a model you have trained. On Linux use `LD_LIBRARY_PATH`, on Windows
include the runtime DLL directory in `PATH`. Keep runtime paths scoped to
the application and use a trusted library directory.

```rust,ignore
use std::path::Path;
use tabrivet::{Predictor, device::Backend};

fn main() -> anyhow::Result<()> {
    let file = Path::new("runs/flowers/best.safetensors");
    let predictor = Predictor::load(file, Backend::Cpu)?;
    let rows = [
        [Some(5.1), Some(3.5), Some(1.4), Some(0.2)],
        [Some(6.6), None, Some(4.6), Some(1.3)],
    ];
    println!("{:?}", predictor.predict(&rows[0])?);
    println!("{:?}", predictor.predict_batch(&rows)?);
    Ok(())
}
```

`predict_batch` keeps the input order in both builds. Break
large inputs into chunks, starting at 512 rows per call. The library
checks the batch size against the input width and model shape. A batch
must have 1–65,536 rows and fit both [memory estimates](scale.md).
Use `predict_csv` and `evaluate` to stream whole files.
Run `cargo doc --no-deps --open` for the local API reference.
The alpha exposes in-process inference. The HTTP service, load tests and
operational limits are a [later milestone](plan.md).

## In-process latency

Use `make compare-quick` for single-row requests or `make compare` to
measure response times, throughput, model size and memory across batch
sizes. The [interactive CPU comparison](latency.md) shows both TabRivet
builds and XGBoost decision trees. Validation rows are prepared outside
the clock. Request times include preprocessing, inference and decoding.
Load and first-prediction costs are separate.

`predict` and single-element `predict_batch` calls use the same Rust
kernel on compact CPU models. Larger calls benefit from LibTorch batching
in the full build. The standalone build uses Rust for all batch sizes.
See [how inference selects a kernel](architecture.md#two-inference-builds).
Expect small differences in float32 reductions between devices, kernels
and batch sizes. Test the exact model and input distribution you deploy.

For a quick check of your own model after the [Iris walkthrough](quickstart.md),
the synthetic example is still available.

```sh
cargo run --release --locked --example latency -- \
  runs/flowers/best.safetensors --iterations 20000
```

This diagnostic generates rows from the model's fitted statistics. Use
the paired benchmark for comparisons with XGBoost. A network service
would need separate end-to-end measurements that include queueing,
serialization, concurrency and transport.

## Loading safely

Use files from trusted sources. TabRivet limits artifact and header sizes,
validates expected names, shapes, types and finite values and checks a
SHA-256 digest before constructing tensors. A digest detects accidental
corruption. Anyone who replaces a model can also recalculate its digest.
Distribute artifacts with a trusted release signature or independently
verified hash. Keep arbitrary uploads outside the inference process.
