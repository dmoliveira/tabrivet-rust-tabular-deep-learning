//! Train with `cargo tabrivet tune examples/airfoil/regression.yaml --grid examples/ensemble.yaml --run runs/sound`.
//! Then `cargo run --release --no-default-features --example ensemble -- runs/sound`.
use anyhow::{Context, Result, ensure};
use std::path::PathBuf;
use tabrivet::{Ensemble, Prediction};

fn main() -> Result<()> {
    let run = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("pass the Airfoil tuning directory")?,
    );
    let paths =
        [42, 7, 123].map(|seed| run.join(format!("trial-001/seed-{seed}/best.safetensors")));
    let mean = Ensemble::load(&paths)?;
    let schema = &mean.profile().schema;
    ensure!(
        schema.target == "scaled_spl_db"
            && schema.features
                == [
                    "ln_frequency",
                    "angle_deg",
                    "ln_chord",
                    "ln_speed",
                    "ln_relative"
                ],
        "expected the Airfoil regression recipe"
    );
    // First validation row. Compute the logs before rounding to float32.
    let features = [
        200_f64.ln(),
        0.,
        0.3048_f64.ln(),
        31.7_f64.ln(),
        (0.00331266_f64 / 0.3048).ln(),
    ]
    .map(|x| Some(x as f32));
    let [Prediction::Regression { prediction }] = mean.predict_batch(&[features])?[..] else {
        anyhow::bail!("expected one regression prediction")
    };
    println!(
        "Mean of {} fits: {prediction:.3} dB",
        mean.member_sha256().len()
    );
    let scores = mean.evaluate("examples/airfoil/validation.csv".as_ref(), 512)?;
    println!("{}", serde_json::to_string_pretty(&scores)?);
    Ok(())
}
