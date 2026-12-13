//! Native timing worker. Both workers use the same request and warm-up loop.
mod worker;
use anyhow::{Result, ensure};
use clap::Parser;
use std::time::Instant;
use tabrivet::{Predictor, device::Backend, metrics::Prediction};
use worker::Args;

enum Reply {
    Single(Prediction),
    Batch(Vec<Prediction>),
}

impl Reply {
    fn rows(&self) -> &[Prediction] {
        match self {
            Self::Single(result) => std::slice::from_ref(result),
            Self::Batch(results) => results,
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let Args {
        features,
        classes,
        batch,
        ..
    } = args;
    let input: Vec<_> = args
        .input()?
        .chunks_exact(features)
        .map(|row| row.iter().copied().map(Some).collect::<Vec<_>>())
        .collect();
    #[cfg(feature = "torch")]
    tch::set_num_threads(1);
    let start = Instant::now();
    let model = Predictor::load(&args.model, Backend::Cpu)?;
    let load = start.elapsed();
    ensure!(
        model.profile().columns.len() == features,
        "feature count mismatch"
    );
    let score = |i: usize| -> Result<Reply> {
        if batch == 1 {
            Ok(Reply::Single(model.predict(&input[i])?))
        } else {
            Ok(Reply::Batch(model.predict_batch(&input[i..i + batch])?))
        }
    };
    args.measure(load, score, |reply, take, predictions| {
        ensure!(reply.rows().len() == batch, "unexpected output rows");
        for row in reply.rows().iter().take(take) {
            match row {
                Prediction::Ranking { .. } => anyhow::bail!("ranking requires a grouped benchmark"),
                Prediction::Regression { prediction } => {
                    ensure!(classes == 0, "expected classification");
                    predictions.push(*prediction);
                }
                Prediction::Classification {
                    prediction,
                    probabilities,
                } => {
                    ensure!(classes == probabilities.len(), "class count mismatch");
                    predictions.push(*prediction as f64);
                    predictions.extend(probabilities);
                }
            }
        }
        Ok(())
    })
}
