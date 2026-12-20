//! Follow one key from examples/repurchases.rs through the fitted vocabulary.
use anyhow::{Context, Result, ensure};
use std::path::PathBuf;
use tabrivet::{Backend, Prediction, Predictor, Row};

fn main() -> Result<()> {
    let path = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("pass best.safetensors")?,
    );
    let model = Predictor::load(&path, Backend::Cpu)?;
    let profile = model.profile();
    ensure!(
        profile.model.shared_members == 3
            && profile.schema.target == "bought"
            && profile.schema.features == ["frequency", "recency"]
            && profile.schema.categorical == ["key"],
        "train a shared repurchase recipe"
    );

    // ANCHOR: predict
    // The first validation pair: two purchase days, last seen 13 days ago.
    let row = Row::new(&[Some(2.), Some(13.)], &[Some("0:0")]);
    let answer = model.predict_mixed(row.numeric, row.categorical)?;
    let top = model.top_classes(row, 1)?;
    // ANCHOR_END: predict
    let Prediction::Classification {
        prediction,
        probabilities,
    } = &answer
    else {
        anyhow::bail!("expected a classifier");
    };
    ensure!(probabilities.len() == 2 && top[0].class == *prediction);
    ensure!(top[0].probability.to_bits() == probabilities[*prediction].to_bits());
    println!("Repeat purchase: {:.2}%", 100. * probabilities[1]);

    // ANCHOR: column
    let key = &profile.vocabularies[0];
    let bucket = key.bucket("0:0").context("expected a hashed key")?;
    let slot = key.id(Some("0:0")).context("bucket absent from training")?;
    let column = profile.numeric_width() + slot;
    // ANCHOR_END: column
    println!(
        "Bucket {bucket} · slot {slot} · column {column} of {} (zero-based)",
        profile.inputs()
    );

    // Materialize a single sparse row only to check the explanation.
    let sparse = model.transform_sparse(&[row], 1024)?;
    ensure!(sparse.row(0)?.last() == Some(&(column as u32, 1.)));
    ensure!(model.predict_sparse(&sparse)? == [answer]);
    Ok(())
}
