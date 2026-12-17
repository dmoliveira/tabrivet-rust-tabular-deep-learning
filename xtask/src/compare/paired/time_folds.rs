//! The outer weeks are slices of the training CSV. Only the intervening
//! selection weeks choose epochs and tree rounds.
pub(crate) mod backtest;
mod design;
mod scores;

use super::{Run, digest, read_json, replay, save};
use anyhow::{Context, Result, ensure};
use design::{History, K, POLICIES, RECIPE, SPLITS, Table};
use flate2::{Compression, write::GzEncoder};
use scores::Forecasts;
pub(in crate::compare) use scores::{Report, Series};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

const FILE: &str = "native-time-folds.json";
const TRACE: &str = "time-folds.jsonl.gz";
const RESULTS: &str = "benchmarks/results";
const AUDITED: &str = "2f0ccb38da341d2e3fdd09baf2f6ec9e550e2fcb84948335d4a26bdff2d3b1c8";
const PROTOCOL: &str = "benchmarks/time-folds-protocol.md";
const PLAN_SHA256: &str = "aadfc380f389625a9203556e264f1655ef85042e06f79749f9d76e4787c8172e";
const SOURCE: &str = "outer weeks of examples/energy/train.csv";

#[derive(clap::Args)]
pub struct Args {
    /// Official XGBoost 3.4.1 shared library for the paired reference.
    #[arg(long, required_unless_present = "archive")]
    xgboost: Option<PathBuf>,
    /// Check a published or local comparison offline without fitting.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with="xgboost")]
    archive: Option<PathBuf>,
    /// Print weekly, pooled and per-seed scores with the process costs.
    #[arg(long, requires = "archive", conflicts_with = "xgboost")]
    json: bool,
}

fn collect(library: &Path, table: &Table) -> Result<PathBuf> {
    ensure!(
        digest(Path::new(PROTOCOL))? == PLAN_SHA256,
        "changed time-fold protocol"
    );
    let run = Run::new(Some(library), true)?;
    let workers = run.workers()?;
    let dir = crate::output_dir("time-folds.")?;
    println!("Saving runs in {}", dir.display());
    let mut routed = Sha256::new();
    // First check every routed file before spending any compute on fits.
    for policy in POLICIES {
        for fold in 0..K {
            let base = dir.join(policy.name(fold));
            let mut cmd = run.cli.command();
            cmd.args([
                "time-folds",
                "examples/energy/forecast.yaml",
                "--time",
                "target_time",
                "--origin",
                "origin_time",
                "--test-rows",
                "1008",
                "--selection-rows",
                "1008",
                "--gap",
                "5",
                "--holdout",
                &fold.to_string(),
                "-o",
            ])
            .arg(&base);
            if policy == History::Rolling {
                cmd.args(["--max-train-rows", "4032"]);
            }
            let report = super::invoke(&mut cmd)?;
            ensure!(
                report["windows"] == policy.windows()
                    && report["holdout"] == fold
                    && report["input"]["sha256"] == design::INPUT,
                "changed split preview"
            );
            for split in SPLITS {
                routed.update(hex::decode(digest(&base.join(format!("{split}.csv")))?)?);
            }
        }
    }
    ensure!(
        hex::encode(routed.finalize()) == design::ROUTED,
        "routed CSVs differ from scikit-learn reference"
    );
    let file = dir.join(TRACE);
    let mut trace = GzEncoder::new(
        BufWriter::new(fs::File::create_new(&file)?),
        Compression::fast(),
    );
    let mut datasets = vec![];
    for policy in POLICIES {
        for fold in 0..K {
            let name = policy.name(fold);
            datasets.push(run.prepared(
                &dir.join(&name),
                (&name, RECIPE, 0),
                &table.recipe,
                &mut trace,
            )?);
        }
    }
    trace.finish()?.flush()?;
    ensure!(
        run.workers()? == workers,
        "workers changed during comparison"
    );
    save(
        &dir.join(FILE),
        &json!({
            "version":1, "threads":1, "workers_sha256":workers, "selection_split":"validation",
            "test_source":SOURCE, "include_test":true, "protocol_sha256":digest(Path::new(PROTOCOL))?,
            "source_sha256":design::INPUT, "routed_sha256":design::ROUTED,
            "trace_sha256":digest(&file)?, "datasets":datasets
        }),
    )?;
    Ok(dir)
}

fn verify(
    dir: &Path,
    table: &Table,
    mut observe: impl FnMut(History, usize, &serde_json::Value, &super::Trace) -> Result<()>,
) -> Result<Report> {
    let manifest = dir.join(FILE);
    if dir == Path::new(RESULTS) {
        ensure!(
            digest(&manifest)? == AUDITED,
            "published time-fold comparison changed"
        );
    }
    let study = read_json(&manifest)?;
    ensure!(
        study["protocol_sha256"] == PLAN_SHA256
            && digest(Path::new(PROTOCOL))? == PLAN_SHA256
            && study["test_source"] == SOURCE
            && study["source_sha256"] == design::INPUT
            && study["routed_sha256"] == design::ROUTED,
        "changed time-fold plan"
    );
    replay(&study, &dir.join(TRACE), |archive| {
        ensure!(
            archive.test && archive.trees,
            "missing tree reference or evaluation"
        );
        let mut datasets = study["datasets"].as_array().context("missing fits")?.iter();
        let mut routed = Sha256::new();
        let mut forecasts = Forecasts::default();
        for policy in POLICIES {
            for fold in 0..K {
                let name = policy.name(fold);
                let data = datasets.next().context("missing week")?;
                let expected = table
                    .verify(data, policy, fold, &mut routed)
                    .with_context(|| format!("checking design for {name}"))?;
                archive.dataset(
                    data,
                    (&name, RECIPE, 0),
                    &table.recipe,
                    expected,
                    |record| {
                        observe(policy, fold, data, &record)?;
                        forecasts.add(policy, fold, data, record)
                    },
                )?;
            }
        }
        ensure!(datasets.next().is_none() && hex::encode(routed.finalize()) == design::ROUTED);
        forecasts.finish(table)
    })
}

pub(in crate::compare) fn published() -> Result<(Report, serde_json::Value, backtest::Study)> {
    let table = Table::read()?;
    let (report, study) = backtest::published(&table)?;
    Ok((report, table.boundaries()?, study))
}

pub fn run(args: Args) -> Result<()> {
    let table = Table::read()?;
    let dir = match args.archive {
        Some(path) => path,
        None => collect(
            args.xgboost.as_deref().context("missing --xgboost")?,
            &table,
        )?,
    };
    let report = verify(&dir, &table, |_, _, _, _| Ok(()))?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        report.print();
    }
    Ok(())
}
