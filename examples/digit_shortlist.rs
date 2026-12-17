//! Train: `cargo tabrivet tune examples/digits/classifier.yaml --grid examples/ensemble.yaml --run runs/numbers`
//! Read one image: `cargo run --locked --no-default-features --example digit_shortlist -- runs/numbers/trial-001 414`
use anyhow::{Context, Result, ensure};
use std::path::Path;
use tabrivet::{Ensemble, Row, Task};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let trial = args.next().context("pass the Digits trial directory")?;
    let number = args
        .next()
        .map(|s| s.to_string_lossy().parse::<usize>())
        .transpose()?
        .unwrap_or(414);
    ensure!(
        number > 0 && args.next().is_none(),
        "expected TRIAL [ROW], counting from 1"
    );
    let paths = [42, 7, 123].map(|s| Path::new(&trial).join(format!("seed-{s}/best.safetensors")));
    let models = Ensemble::load(&paths)?;
    let schema = &models.profile().schema;
    let input = Path::new("examples/digits/validation.csv");
    let mut reader = csv::Reader::from_path(input)?;
    let header = reader.headers()?;
    ensure!(
        schema.task == Task::Multiclass
            && schema.classes == Some(10)
            && schema.target == "class"
            && schema.categorical.is_empty()
            && schema.features.len() == 64
            && header
                .iter()
                .eq(schema.features.iter().map(String::as_str).chain(["class"])),
        "expected the Digits recipe and validation columns in the same order"
    );
    let record = reader
        .records()
        .nth(number - 1)
        .context("row out of range")??;
    let pixels = record
        .iter()
        .take(64)
        .map(|field| field.parse::<f32>().map(Some))
        .collect::<Result<Vec<_>, _>>()?;

    // ANCHOR: shortlist
    let image = Row::new(&pixels, &[]);
    let guesses = models.top_classes(image, 3)?;
    for (i, guess) in guesses.iter().enumerate() {
        println!(
            "{}. Digit {}: {:.2}%",
            i + 1,
            guess.class,
            100. * guess.probability
        );
    }
    // ANCHOR_END: shortlist
    println!("Validation image {number} · true digit {}", &record[64]);

    // Count hits over the entire split, including the last partial batch.
    let report = models.classification_report(input, 512)?;
    for score in report.top_k_accuracy.iter().take(guesses.len()) {
        println!(
            "Top {}: {} / {}",
            score.k,
            score.hits,
            report.metrics.rows()
        );
    }
    Ok(())
}
