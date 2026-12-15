//! Train with `cargo tabrivet tune examples/bank/ramp9.yaml --grid examples/ensemble.yaml --run runs/bank-mean`.
//! Serve with `cargo run --release --no-default-features --example bank_mean -- runs/bank-mean`.
use anyhow::{Context, Result, ensure};
use std::path::PathBuf;
use tabrivet::{Ensemble, Prediction, Row, Task};

fn main() -> Result<()> {
    let run = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("pass the Bank tuning directory")?,
    );
    let paths = [42, 7, 123].map(|s| run.join(format!("trial-001/seed-{s}/best.safetensors")));
    let models = Ensemble::load(&paths)?;
    let schema = &models.profile().schema;
    ensure!(
        schema.task == Task::Binary
            && schema.target == "subscribed"
            && schema.features == ["prior_calls", "previous", "age"]
            && schema.categorical
                == [
                    "job",
                    "marital",
                    "education",
                    "default",
                    "housing",
                    "loan",
                    "contact",
                    "poutcome"
                ]
            && schema.piecewise_bins.get("age") == Some(&9),
        "expected the Bank Ramp 9 recipe"
    );

    // First two validation rows. Supply raw values in the two schema orders.
    // The literal category "unknown" differs from an absent field (None).
    let first = [
        "self-employed",
        "married",
        "university.degree",
        "unknown",
        "no",
        "no",
        "cellular",
        "failure",
    ]
    .map(Some);
    let second = [
        "self-employed",
        "married",
        "basic.4y",
        "no",
        "no",
        "no",
        "cellular",
        "nonexistent",
    ]
    .map(Some);
    let rows = [
        Row::new(&[Some(3.), Some(1.), Some(42.)], &first),
        Row::new(&[Some(0.), Some(0.), Some(51.)], &second),
    ];
    println!(
        "{} fits · {} channels",
        models.member_sha256().len(),
        models.profile().inputs()
    );
    for (i, score) in models.predict_mixed_batch(&rows)?.into_iter().enumerate() {
        let Prediction::Classification { probabilities, .. } = score else {
            unreachable!()
        };
        println!("Row {}: P(subscribed) = {:.6}", i + 1, probabilities[1]);
    }
    Ok(())
}
