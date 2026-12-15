//! Follow one raw frequency into a network with five local slopes.
use anyhow::Result;
use tabrivet::{Config, Row, fit};

fn main() -> Result<()> {
    let mut config = Config::load("examples/airfoil/scalar.yaml".as_ref())?;
    config
        .schema
        .piecewise_bins
        .insert("frequency_hz".into(), 5);
    let dir = tempfile::tempdir()?;
    let model = fit(&config, dir.path().join("airfoil"))?;
    let p = model.profile();
    let frequency = p.numeric_inputs().last().unwrap();
    println!("Training edges in Hz: {:?}", frequency.edges.unwrap());
    println!("{} inputs, {} parameters", p.inputs(), p.parameter_count());

    // Keep the airfoil and air speed fixed. Change only the last number.
    for hz in [Some(200.), Some(1000.), Some(20_000.), None] {
        let raw = [Some(0.), Some(0.3048), Some(31.7), Some(0.00331266), hz];
        let x = model.transform_batch(&[Row::new(&raw, &[])])?;
        let row = x.row(0)?;
        println!(
            "{hz:?} Hz: {:?}, missing {}",
            &row[frequency.values.clone()],
            row[frequency.missing]
        );
    }
    let validation = model.evaluate(&config.data.validation, config.training.batch_size)?;
    println!("Validation RMSE ↓: {:.3} dB", validation.score());
    Ok(())
}
