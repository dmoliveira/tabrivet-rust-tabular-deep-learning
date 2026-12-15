//! Native timing worker. Both workers use the same request and warm-up loop.
mod worker;
use anyhow::{Result, ensure};
use clap::Parser;
use std::time::Instant;
use tabrivet::{Predictor, device::Backend, metrics::Prediction};
use worker::Args;

#[derive(Parser)]
struct Options {
    #[command(flatten)]
    request: Args,
    /// Receive the fitted design matrix, shared with the tree worker.
    #[arg(long)]
    transformed: bool,
}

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

fn export(
    rows: &[Prediction],
    take: usize,
    classes: usize,
    predictions: &mut Vec<f64>,
) -> Result<()> {
    for row in rows.iter().take(take) {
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
}

fn main() -> Result<()> {
    let Options {
        request: args,
        transformed,
    } = Options::parse();
    let Args {
        features,
        classes,
        batch,
        ..
    } = args;
    if args.groups.is_some() {
        ensure!(transformed, "ranking needs transformed queries");
        let queries = args.queries(|x| tabrivet::matrix::DenseMatrix::from_flat(features, x))?;
        let start = Instant::now();
        let model = Predictor::load(&args.model, Backend::Cpu)?;
        ensure!(model.profile().schema.task == tabrivet::Task::Ranking);
        return args.rank(start.elapsed(), |i| {
            model
                .predict_transformed(&queries[i])?
                .into_iter()
                .map(|p| match p {
                    Prediction::Ranking { score } => Ok(score as f32),
                    _ => anyhow::bail!("expected ranking scores"),
                })
                .collect()
        });
    }
    let values = args.input()?;
    if transformed {
        ensure!(batch == 1, "expected a single transformed row");
        let rows = values
            .chunks_exact(features)
            .map(|x| tabrivet::matrix::DenseMatrix::from_flat(features, x.to_vec()))
            .collect::<Result<Vec<_>>>()?;
        drop(values);
        let start = Instant::now();
        let model = Predictor::load(&args.model, Backend::Cpu)?;
        let load = start.elapsed();
        return args.measure(
            load,
            |i| model.predict_transformed(&rows[i]),
            |reply, take, output| {
                ensure!(reply.len() == batch, "unexpected output rows");
                export(&reply, take, classes, output)
            },
        );
    }
    let input: Vec<_> = values
        .chunks_exact(features)
        .map(|row| row.iter().copied().map(Some).collect::<Vec<_>>())
        .collect();
    drop(values);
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
        export(reply.rows(), take, classes, predictions)
    })
}
