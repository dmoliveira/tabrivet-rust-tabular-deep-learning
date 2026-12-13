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
`None` for a missing measurement. Inside another Cargo package, add TabRivet
as a path dependency and configure the same native LibTorch runtime.

```rust,ignore
use std::path::Path;
use tabrivet::{Predictor, device::Backend};

fn main() -> anyhow::Result<()> {
    let file = Path::new("runs/flowers/best.safetensors");
    let predictor = Predictor::load(file, Backend::Cpu)?;
    let row = [Some(5.1), Some(3.5), Some(1.4), Some(0.2)];
    println!("{:?}", predictor.predict(&row)?);
    Ok(())
}
```

The library also provides `predict_csv` and `evaluate` for larger batches.
Run `cargo doc --no-deps --open` for the local API reference.
The alpha exposes in-process inference. The HTTP service, load tests and
operational limits are a [later milestone](plan.md).

## Loading safely

Use files from trusted sources. TabRivet limits artifact and header sizes,
validates expected names, shapes, types and finite values and checks a
SHA-256 digest before constructing tensors. A digest detects accidental
corruption. Anyone who replaces a model can also recalculate its digest.
Distribute artifacts with a trusted release signature or independently
verified hash. Keep arbitrary uploads outside the inference process.
