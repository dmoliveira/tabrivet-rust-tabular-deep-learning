//! cargo tabrivet train examples/banknote/shared.yaml --run runs/notes
//! cargo run --locked --no-default-features --example shared_temperature -- runs/notes
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};
use tabrivet::{Backend, Prediction, Predictor, Row, Task, Temperature};

fn main() -> Result<()> {
    let run = PathBuf::from(std::env::args_os().nth(1).context("pass the run folder")?);
    let source = Path::new("examples/banknote");
    let model = Predictor::load(&run.join("best.safetensors"), Backend::Cpu)?;
    let profile = model.profile();
    ensure!(
        profile.model.shared_members == 3
            && profile.schema.task == Task::Binary
            && profile.schema.target == "class"
            && profile.schema.features == ["variance", "skewness", "kurtosis", "entropy"],
        "expected examples/banknote/shared.yaml"
    );

    // The validation rows already chose the weights. Fit T on separate notes.
    let (temperature, fit) = model.fit_temperature(&source.join("calibration.csv"), 64)?;
    let path = run.join("temperature.json");
    temperature.save(&path)?;
    println!(
        "Calibration: {} notes · T = {:.5}",
        fit.rows,
        temperature.value()
    );

    // A serving process only needs the model and this small JSON file.
    // ANCHOR: serve
    let saved = Temperature::load(&path)?;
    let scaled = model.temperature_scaled(&saved)?;
    // ANCHOR_END: serve
    let test = source.join("test.csv");
    let raw = model.classification_report_with_review(&test, 64, &[10])?;
    let adjusted = scaled.classification_report_with_review(&test, 64, &[10])?;
    ensure!(raw.confusion_matrix == adjusted.confusion_matrix);
    ensure!(
        raw.review == adjusted.review
            && raw.roc_auc == adjusted.roc_auc
            && raw.average_precision == adjusted.average_precision
    );
    println!(
        "Test: {} notes · same decisions and 10% review queue",
        raw.metrics.rows()
    );
    for (name, report) in [("Raw", raw), ("Scaled", adjusted)] {
        println!(
            "{name:6} · log loss ↓ {:.8} · Brier ↓ {:.5e} · calibration error ↓ {:.6}%",
            report.metrics.score(),
            report.brier_score,
            100. * report.expected_calibration_error
        );
    }

    // Reuse a fitted input batch in either format. Keep both probabilities.
    let mut csv = csv::Reader::from_path(test)?;
    let mut notes = Vec::new();
    for record in csv.deserialize().take(4) {
        let (variance, skewness, kurtosis, entropy, _): (f32, f32, f32, f32, u8) = record?;
        notes.push([variance, skewness, kurtosis, entropy].map(Some));
    }
    let rows: Vec<_> = notes.iter().map(|x| Row::new(x, &[])).collect();
    // ANCHOR: inputs
    let dense = model.transform_batch(&rows)?;
    let sparse = model.transform_sparse(&rows, 1024)?;
    let predictions = scaled.predict_batch(&rows)?;
    ensure!(predictions[0] == scaled.predict(rows[0])?);
    ensure!(predictions == scaled.predict_transformed(&dense)?);
    ensure!(predictions == scaled.predict_sparse(&sparse)?);
    // ANCHOR_END: inputs

    // ANCHOR: shortlist
    let winners = scaled.top_classes_transformed(&dense, 1)?;
    ensure!(winners == scaled.top_classes_sparse(&sparse, 1)?);
    ensure!(winners == scaled.top_classes_batch(&rows, 1)?);
    ensure!(winners[0] == scaled.top_classes(rows[0], 1)?);
    // ANCHOR_END: shortlist
    for (full, list) in predictions.iter().zip(&winners) {
        let Prediction::Classification {
            prediction,
            probabilities,
        } = full
        else {
            anyhow::bail!("expected a classifier")
        };
        ensure!(list.len() == 1 && list[0].class == *prediction);
        ensure!(list[0].probability.to_bits() == probabilities[*prediction].to_bits());
    }
    println!(
        "First note: {:?} · top 1: {:?}",
        predictions[0], winners[0][0]
    );
    Ok(())
}
