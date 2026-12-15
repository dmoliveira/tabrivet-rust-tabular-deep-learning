//! Compare three ways to serve the same two validation rows on CPU.
//! Train with `cargo tabrivet train examples/abalone/regression.yaml --run runs/shells`.
use anyhow::{Context, Result, ensure};
use std::path::Path;
use tabrivet::{Backend, Prediction, Predictor, Row, Task};

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("pass the Abalone model")?;
    let model = Predictor::load(Path::new(&path), Backend::Cpu)?;
    let schema = &model.profile().schema;
    ensure!(
        schema.task == Task::Regression
            && schema.target == "rings"
            && schema.features
                == [
                    "length", "diameter", "height", "whole", "shucked", "viscera", "shell"
                ]
            && schema.categorical == ["sex"],
        "expected the Abalone recipe's feature order"
    );

    // The first two rows of examples/abalone/validation.csv, without labels.
    let a = [0.62, 0.475, 0.15, 0.9545, 0.455, 0.1865, 0.277].map(Some);
    let b = [0.445, 0.35, 0.12, 0.4425, 0.192, 0.0955, 0.135].map(Some);
    let rows = [Row::new(&a, &[Some("F")]), Row::new(&b, &[Some("M")])];
    let dense = model.transform_batch(&rows)?;
    let csr = model.transform_sparse(&rows, 1024)?;
    let vectors = model.embed_transformed(&dense)?;

    let scores = model.predict_transformed(&dense)?;
    let sparse = model.predict_sparse(&csr)?;
    let cached = model.predict_embeddings(&vectors)?;
    let size = csr.summary();
    println!(
        "Dense: {} bytes · CSR: {} bytes · Vectors: {} bytes",
        size.dense_bytes,
        size.sparse_bytes,
        size_of_val(vectors.as_flat())
    );
    for (i, score) in scores.iter().enumerate() {
        let Prediction::Regression { prediction } = score else {
            unreachable!()
        };
        println!("Row {}: {prediction:.3} rings", i + 1);
        for other in [&sparse[i], &cached[i]] {
            let Prediction::Regression { prediction: value } = other else {
                unreachable!()
            };
            // The optional LibTorch head can round differently.
            ensure!(
                prediction == value
                    || (cfg!(feature = "torch") && (prediction - value).abs() < 1e-5)
            );
        }
    }
    Ok(())
}
