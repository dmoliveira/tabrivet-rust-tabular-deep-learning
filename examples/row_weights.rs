//! Give the long recording three times the influence of the short one.
use anyhow::Result;
use tabrivet::{Backend, Config, Predictor, data, train};

fn main() -> Result<()> {
    let mut config = Config::load("examples/bells/plain.yaml".as_ref())?;
    config.training.weight_column = Some("share".into());
    let scan = data::inspect(&config)?;
    if let Some(w) = scan.row_weights {
        println!("{} active, {} zero", w.positive_rows, w.zero_rows);
    }
    let dir = tempfile::tempdir()?;
    let run = dir.path().join("bell");
    let report = train::train(&config, &run, None, Default::default())?;
    println!(
        "{} updates, {} skipped",
        report.updates, report.skipped_zero_batches
    );
    let model = Predictor::load(&report.checkpoint, Backend::Cpu)?;
    println!("Final prediction: {:?}", model.predict(&[Some(1.)])?);
    Ok(())
}
