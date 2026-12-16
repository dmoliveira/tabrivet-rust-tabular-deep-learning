//! Hold the examples, model seeds and outer folds fixed. Predict both stopping
//! decisions from the archived curves before running either release command.
mod audit;

use super::{
    K, RESULTS, SEEDS, SOURCES, Worker, digest,
    jobs::{Observation, Pair},
    out_of_fold::{self, Published},
    predict,
    replay::Choice,
    save, sha256,
};
use crate::compare::{document, valid_hash};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

const PLAN: &str = "18a59aa16d30cf4404e7d7be1a17d2c9217f00c259e1f0e46c993c82336de972";
const AUDITED: &str = "c61a47455a1faaef0a1e94a86bb912736f10fb8b88327e6ccec35077278f41cc";
const FILE: &str = "native-min-delta.json";
const MODES: [&str; 2] = ["strict", "margin"];
const MARGINS: [f64; 2] = [0., 0.01];
const FITS: usize = SEEDS.len() * K;

#[derive(clap::Args)]
pub struct Args {
    /// Print the 45 paired epoch forecasts as JSON, without fitting.
    #[arg(long, conflicts_with = "archive")]
    preview: bool,
    /// Verify the archived observations, selections, scores and CSV identities.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include observations and per-seed outcomes, for archive replay only.
    #[arg(long, requires = "archive", conflicts_with = "preview")]
    json: bool,
}

#[derive(Serialize)]
struct Forecast {
    dataset: &'static str,
    seed: u64,
    fold: usize,
    strict: Choice,
    margin: Choice,
}

impl Forecast {
    fn changed(&self) -> bool {
        self.strict.selected != self.margin.selected
    }
}

fn forecast(old: &Published) -> Result<Vec<Forecast>> {
    ensure!(
        digest(Path::new("benchmarks/min-delta-protocol.md"))? == PLAN,
        "changed protocol"
    );
    let mut forecasts = vec![];
    for (i, trace) in old.traces.iter().enumerate() {
        let dataset = SOURCES[i / SEEDS.len()].name;
        let seed = SEEDS[i % SEEDS.len()];
        for (fold, curve) in trace.histories.iter().enumerate() {
            let strict = Choice::predict(dataset, curve, MARGINS[0])?;
            let margin = Choice::predict(dataset, curve, MARGINS[1])?;
            ensure!(
                strict.completed == curve.len()
                    && margin.completed <= strict.completed
                    && margin.accepted.iter().all(|e| strict.accepted.contains(e)),
                "margin accepted an epoch that was not a strict minimum"
            );
            forecasts.push(Forecast {
                dataset,
                seed,
                fold,
                strict,
                margin,
            });
        }
    }
    ensure!(forecasts.len() == SOURCES.len() * FITS);
    Ok(forecasts)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    protocol_sha256: String,
    cv_sha256: String,
    exports_sha256: String,
    cli_sha256: String,
    datasets: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    dataset: String,
    processes: Vec<Observation>,
    /// Each hash covers all five primary validation curves read from disk.
    histories_sha256: Vec<String>,
    /// Only changed selections need new values; reuse the pinned trace otherwise.
    changes: Vec<Change>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Change {
    seed: u64,
    fold: usize,
    content_sha256: String,
    predictions: Vec<f64>,
}

fn pair(dataset: usize, context: &str) -> Pair<'_> {
    Pair {
        dataset,
        modes: &MODES,
        margins: MARGINS,
        context,
    }
}

fn curves_hash(curves: &[impl Serialize]) -> Result<String> {
    sha256(serde_json::to_vec(curves)?.as_slice())
}

impl Case {
    fn inspect(
        &mut self,
        dir: &Path,
        worker: &Worker,
        old: &Published,
        dataset: usize,
        plan: &[Forecast],
    ) -> Result<()> {
        for row in &self.processes {
            let arm = usize::from(row.mode == MODES[1]);
            let curves = row.files(dir, worker, &self.dataset, MARGINS[arm])?;
            self.histories_sha256.push(curves_hash(&curves)?);
        }
        // Independently run `predict` for the margin arm's first measured
        // occurrence of each seed, even if all five checkpoints are unchanged.
        for (index, &seed) in SEEDS.iter().enumerate() {
            let round = index + 1;
            let run = dir.join(MODES[1]).join(format!("round-{round}"));
            let row = self
                .processes
                .iter()
                .find(|r| r.mode == MODES[1] && r.round == round)
                .context("missing margin arm")?;
            let trace = &old.traces[dataset * SEEDS.len() + index];
            for fold in 0..K {
                let fit = &row.report["folds"][fold];
                let predictions = predict(worker, &run, &self.dataset, fold, fit)?;
                if plan[index * K + fold].changed() {
                    self.changes.push(Change {
                        seed,
                        fold,
                        predictions,
                        content_sha256: fit["content_sha256"].as_str().context("model ID")?.into(),
                    });
                } else {
                    ensure!(
                        predictions == trace.predictions[fold],
                        "changed predictions for the same epoch"
                    );
                }
            }
        }
        Ok(())
    }
}

fn collect(old: &Published, plan: &[Forecast]) -> Result<PathBuf> {
    let worker = Worker::rust("TabRivet", crate::build("tabrivet", true)?);
    let cli_sha256 = digest(&worker.bin)?;
    let root = crate::output_dir("min-delta.")?;
    println!("Saving measurements in {}", root.display());
    save(&root.join("forecast.json"), &json!(plan))?;
    let mut datasets = vec![];
    for (dataset, source) in SOURCES.into_iter().enumerate() {
        let name = source.name;
        let input = fs::read(Path::new("examples").join(name).join("train.csv"))?;
        let dir = root.join(name);
        fs::create_dir(&dir)?;
        let processes = pair(dataset, &format!("{PLAN}/{name}")).measure(
            &dir,
            &worker,
            &cli_sha256,
            [&input; 2],
            [&["--out-of-fold"]; 2],
        )?;
        datasets.push(Case {
            dataset: name.into(),
            processes,
            histories_sha256: vec![],
            changes: vec![],
        });
    }
    let mut archive = Archive {
        version: 1,
        protocol_sha256: PLAN.into(),
        cv_sha256: super::AUDITED.into(),
        exports_sha256: out_of_fold::AUDITED.into(),
        cli_sha256,
        datasets,
    };
    save(&root.join("measurements.json"), &json!(archive))?;
    for (i, (case, subset)) in archive
        .datasets
        .iter_mut()
        .zip(plan.as_chunks::<FITS>().0)
        .enumerate()
    {
        case.inspect(&root.join(&case.dataset), &worker, old, i, subset)?;
    }
    ensure!(digest(&worker.bin)? == archive.cli_sha256, "changed worker");
    save(&root.join(FILE), &json!(archive))?;
    Ok(root)
}

fn verify(root: &Path, old: &Published, plan: &[Forecast]) -> Result<Value> {
    let file = root.join(FILE);
    if root == Path::new(RESULTS) {
        ensure!(digest(&file)? == AUDITED, "changed published margin study");
    }
    let archive: Archive = document(&file)?;
    ensure!(
        archive.version == 1
            && archive.protocol_sha256 == PLAN
            && archive.cv_sha256 == super::AUDITED
            && archive.exports_sha256 == out_of_fold::AUDITED
            && valid_hash(&archive.cli_sha256)
            && archive.datasets.len() == SOURCES.len(),
        "changed margin study inputs"
    );
    let mut summaries = vec![];
    for (dataset, (case, subset)) in archive
        .datasets
        .iter()
        .zip(plan.as_chunks::<FITS>().0)
        .enumerate()
    {
        let summary = case
            .verify(dataset, &archive.cli_sha256, old, subset)
            .with_context(|| format!("{} margin replay", SOURCES[dataset].name))?;
        summaries.push(summary);
    }
    Ok(json!({"archive":archive, "forecast":plan, "summaries":summaries}))
}

pub(in crate::compare) fn published(old: &Published) -> Result<Value> {
    verify(Path::new(RESULTS), old, &forecast(old)?)
}

pub fn run(args: Args) -> Result<()> {
    let old = out_of_fold::published()?;
    let plan = forecast(&old)?;
    if args.preview {
        println!("{}", serde_json::to_string_pretty(&plan)?);
        return Ok(());
    }
    let root = match args.archive {
        Some(root) => root,
        None => collect(&old, &plan)?,
    };
    let out = verify(&root, &old, &plan)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }
    println!("Absolute margin 0 → 0.01 · five folds × three seeds · six measured pairs");
    for row in out["summaries"].as_array().unwrap() {
        let name = row["dataset"].as_str().unwrap();
        println!(
            "{name} · epochs {} → {} · {}/15 selections changed",
            row["epochs"][0], row["epochs"][1], row["changed"]
        );
        for &key in super::metrics::fields(name) {
            let direction = if key == "log_loss" { "↓" } else { "↑" };
            println!(
                "{key} {direction} {:.6} → {:.6}",
                row["pooled"][0][key].as_f64().unwrap(),
                row["pooled"][1][key].as_f64().unwrap()
            );
        }
        super::jobs::print_costs(&row["cost"]);
    }
    Ok(())
}
