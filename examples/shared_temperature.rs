//! cargo tabrivet train examples/banknote/shared.yaml --run runs/notes
//! cargo run --locked --no-default-features --example shared_temperature -- runs/notes
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};
use tabrivet::{Backend, Predictor, Row, Task, Temperature};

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
    let saved = Temperature::load(&path)?;
    let scaled = model.temperature_scaled(&saved)?;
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
    let dense = model.transform_batch(&rows)?;
    let sparse = model.transform_sparse(&rows, 1024)?;
    let predictions = scaled.predict_batch(&rows)?;
    ensure!(predictions == scaled.predict_transformed(&dense)?);
    ensure!(predictions == scaled.predict_sparse(&sparse)?);
    println!("First note: {:?}", predictions[0]);
    Ok(())
}
