//! One native CPU worker, shared by the selection, holdout and cost runs.
#[path = "../../examples/retail/checksum.rs"]
mod checksum;
#[path = "decay/design.rs"]
mod design;
mod purchase_quality;
mod purchase_trace;
#[path = "decay/quality.rs"]
mod quality;
#[path = "../../examples/retail/mod.rs"]
mod retail;
#[path = "decay/timing.rs"]
mod timing;

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use tabrivet::{baskets::PurchaseLog, features::Tfidf};

#[derive(Parser)]
struct Args {
    /// Prepared Online Retail directory.
    data: PathBuf,
    #[command(subcommand)]
    stage: Stage,
}

#[derive(Subcommand)]
enum Stage {
    /// Score the grid through July on the larger catalog.
    Select,
    /// Check selected rules and baseline rankings on August–September.
    Rehearse {
        #[arg(value_parser = parse_weights)]
        weights: [f32; 3],
    },
    /// Score the locked rules on October–November and save per-shopper results.
    Holdout {
        #[arg(value_parser = parse_weights)]
        weights: [f32; 3],
        output: PathBuf,
    },
    /// Measure just one policy on the October prefix.
    Time {
        rule: Policy,
        weight: f32,
        #[arg(long)]
        calls: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Policy {
    Count,
    Decay,
}

fn parse_weights(s: &str) -> Result<[f32; 3], String> {
    s.split(',')
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "expected numeric weights")?
        .try_into()
        .map_err(|_| "expected count,decay,scale weights".into())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let end = match &args.stage {
        Stage::Select => 243,
        Stage::Rehearse { .. } | Stage::Time { .. } => 304,
        Stage::Holdout { .. } => 365,
    };
    let retail::Retail { names, mut events } = retail::load(&args.data)?;
    events.retain(|e| e.0 < end);
    let text = Tfidf::fit(&names, 16_384)?.transform(&names)?;
    let log = PurchaseLog::from_sparse(text, events)?;
    let result = match args.stage {
        Stage::Select => {
            ensure!(names.len() == 2877, "select on the full catalog");
            quality::select(&log)?
        }
        Stage::Rehearse { weights } => quality::score(&log, weights, None)?,
        Stage::Holdout { weights, output } => quality::score(&log, weights, Some(&output))?,
        Stage::Time {
            rule,
            weight,
            calls,
        } => timing::run(&log, rule, weight, calls)?,
    };
    println!("{result}");
    Ok(())
}
