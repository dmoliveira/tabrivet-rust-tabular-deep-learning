//! Measure one sparse model operation per process. Build this same worker
//! on both revisions. No random generator, training data or trained files.
use anyhow::{Result, ensure};
use clap::Parser;
use serde_json::json;
use std::{path::PathBuf, time::Instant};
use tabrivet::{
    ProcessMemory,
    matrix::classifier::{Architecture, Classifier, Shape},
    text::Predictor,
};

#[derive(Parser)]
struct Args {
    model: PathBuf,
    terms: usize,
    hidden: usize,
    #[arg(long)]
    save: bool,
}

fn term(i: usize) -> String {
    format!("t{i:05}")
}

// Exactly representable, including the endpoints (-1/8 and 1/8).
fn parameter(i: usize) -> f32 {
    ((i % 257) as f32 - 128.) / 1024.
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!((1..=100_000).contains(&args.terms) && args.hidden <= 256);
    let labels = ["a", "b", "c", "d"].map(str::to_owned);
    let shape = Shape {
        features: args.terms,
        classes: labels.len(),
        architecture: match args.hidden {
            0 => Architecture::Logistic,
            hidden => Architecture::Relu { hidden },
        },
    };
    let n = shape.parameter_count()?;
    let mut result = if args.save {
        let features: Vec<_> = (0..args.terms).map(term).collect();
        let model = Classifier::from_parameters(shape, (0..n).map(parameter).collect())?;
        let start = Instant::now();
        let hash = model.save(&args.model, &features, &labels)?;
        let elapsed = start.elapsed().as_secs_f64();
        json!({"elapsed_seconds":elapsed, "content_sha256":hash})
    } else {
        let start = Instant::now();
        let reader = Predictor::load(&args.model)?;
        let elapsed = start.elapsed().as_secs_f64();
        // Verify every decoded weight and mapping outside the operation timer.
        ensure!(
            reader.classifier().shape() == shape
                && reader.labels() == labels
                && reader.vocabulary().terms().eq((0..args.terms).map(term))
                && reader
                    .classifier()
                    .parameters()
                    .iter()
                    .copied()
                    .eq((0..n).map(parameter)),
            "changed model"
        );
        let probe = reader.predict_one(&format!("t00000 {}", term(args.terms - 1)))?;
        json!({"elapsed_seconds":elapsed, "probabilities":probe})
    };
    result["parameters"] = json!(n);
    result["artifact_bytes"] = json!(args.model.metadata()?.len());
    result["peak_rss_bytes"] = json!(ProcessMemory::capture().peak_rss_bytes);
    println!("{result}");
    Ok(())
}
