//! Export or discard the held-out outputs of identical five-fit commands.
//! The historical trace supplies all expected values, including tie order.
mod reference;

use super::{
    RESULTS, SEEDS, SOURCES, Source, Worker, digest, invoke,
    jobs::{CSV, Observation, Pair, without_cost},
    replay, save,
};
use crate::compare::{
    document,
    paired::{exports::SavedRun, folds::Study, ranking::map},
    valid_hash,
};
use anyhow::{Context, Result, ensure};
use reference::Reference;
pub(super) use reference::reconstruct;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

const PLAN: &str = "9088ff83ec9e9b927b0b507daf07fb3637e9ba21b573ffe70e3688d276e2b7b5";
pub(super) const AUDITED: &str = "e8fbd56561cedfb4fe3f217320c7efb022b04fddf4d610e6929d4e4ba58b78dd";
const FILE: &str = "native-out-of-fold.json";
const MODES: [&str; 2] = ["report", "export"];

#[derive(clap::Args)]
pub struct Args {
    /// Reconstruct all nine CSV identities and verify the timings without fitting.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include all observations, seed scores, predictions' identities and paired costs.
    #[arg(long, requires = "archive")]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    protocol_sha256: String,
    cv_sha256: String,
    cli_sha256: String,
    datasets: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    dataset: String,
    processes: Vec<Observation>,
    /// One untimed scoring command per distinct exported CSV.
    rescored: Vec<Value>,
}

fn rescore(worker: &Worker, source: Source, base: &Path, index: usize) -> Result<Value> {
    let train = base.join("train.csv");
    let scores = base.join(format!("round-{}", index + 1)).join(CSV);
    let mut cmd = worker.command();
    if source.name == "motion" {
        cmd.arg("score-predictions")
            .arg(train)
            .args(["--target", "activity", "--classes", "6"]);
    } else {
        cmd.arg("score-ranking").arg(train).args([
            "--group",
            source.id,
            "--target",
            super::metrics::target(source.name),
            "--top-k",
            "1,3,5,10",
        ]);
    }
    without_cost(invoke(cmd.arg("--scores").arg(scores))?)
}

fn collect() -> Result<PathBuf> {
    let worker = Worker::rust("TabRivet", crate::build("tabrivet", true)?);
    let cli_sha256 = digest(&worker.bin)?;
    let root = crate::output_dir("out-of-fold.")?;
    println!("Saving commands in {}", root.display());
    let mut datasets = Vec::new();
    for (dataset, source) in SOURCES.into_iter().enumerate() {
        let input = fs::read(Path::new("examples").join(source.name).join("train.csv"))?;
        let dir = root.join(source.name);
        fs::create_dir(&dir)?;
        let pair = Pair {
            dataset,
            modes: &MODES,
            margins: [0.; 2],
            context: &format!("{PLAN}/{}", source.name),
        };
        let processes = pair.measure(
            &dir,
            &worker,
            &cli_sha256,
            [&input; 2],
            [&[], &["--out-of-fold"]],
        )?;
        datasets.push(Case {
            dataset: source.name.into(),
            processes,
            rescored: vec![],
        });
    }
    // Retain the first complete measurement even if post-run auditing fails.
    let mut archive = Archive {
        version: 1,
        protocol_sha256: PLAN.into(),
        cv_sha256: super::AUDITED.into(),
        cli_sha256,
        datasets,
    };
    save(
        &root.join("measurements.json"),
        &serde_json::to_value(&archive)?,
    )?;
    for (case, source) in archive.datasets.iter_mut().zip(SOURCES) {
        let dir = root.join(source.name);
        for row in &case.processes {
            row.files(&dir, &worker, source.name, 0.)?;
        }
        for index in 0..SEEDS.len() {
            case.rescored
                .push(rescore(&worker, source, &dir.join(MODES[1]), index)?);
        }
    }
    ensure!(digest(&worker.bin)? == archive.cli_sha256, "changed worker");
    save(&root.join(FILE), &serde_json::to_value(&archive)?)?;
    Ok(root)
}

fn verify(root: &Path, reference: &mut Reference) -> Result<(Value, Vec<SavedRun>)> {
    let file = root.join(FILE);
    if root == Path::new(RESULTS) {
        ensure!(
            digest(&file)? == AUDITED,
            "changed published out-of-fold study"
        );
    }
    let archive: Archive = document(&file)?;
    ensure!(
        archive.version == 1
            && archive.protocol_sha256 == PLAN
            && archive.cv_sha256 == super::AUDITED
            && valid_hash(&archive.cli_sha256)
            && archive.datasets.len() == SOURCES.len(),
        "changed out-of-fold study"
    );
    let mut summaries = vec![];
    let mut saved = Vec::new();
    for (dataset, (case, source)) in archive.datasets.iter().zip(SOURCES).enumerate() {
        let name = source.name;
        ensure!(
            case.dataset == name && case.rescored.len() == SEEDS.len(),
            "dataset or seed mismatch"
        );
        let expected = &mut reference.exports[dataset * SEEDS.len()..][..SEEDS.len()];
        let pair = Pair {
            dataset,
            modes: &MODES,
            margins: [0.; 2],
            context: &format!("{PLAN}/{name}"),
        };
        let cost = pair.verify(
            &case.processes,
            &archive.cli_sha256,
            &reference.cv,
            |row, arm, index, original| {
                let mut report = without_cost(row.report.clone())?;
                let file = report.as_object_mut().unwrap().remove("out_of_fold");
                ensure!(
                    report == without_cost(original.clone())?,
                    "changed {name} fit or scores"
                );
                ensure!(
                    file.as_ref() == (arm == 1).then_some(&expected[index].file),
                    "wrong {name} predictions for seed {} in round {}",
                    row.seed,
                    row.round
                );
                // The first three measured export rounds cover each seed once.
                if arm == 1 && (1..=SEEDS.len()).contains(&row.round) {
                    saved.push(SavedRun {
                        report: row.report.clone(),
                        csv: std::mem::take(&mut expected[index].csv),
                        expected: case.rescored[index].clone(),
                    });
                }
                Ok(())
            },
        )?;
        let mut seeds = vec![];
        for (index, (csv, score)) in expected.iter().zip(&case.rescored).enumerate() {
            csv.check(score)
                .with_context(|| format!("{name} seed {}", SEEDS[index]))?;
            seeds.push(json!({"seed":SEEDS[index], "file":csv.file, "rescored":score}));
        }
        let at_k = if name == "motion" {
            Value::Null
        } else {
            let [a, b, c] = expected else { unreachable!() };
            json!(map::mean([a, b, c].map(|r| r.ranking.as_ref().unwrap())))
        };
        let rows = expected[0].file["rows"].as_u64().unwrap();
        let width = if name == "motion" { 6 } else { 1 };
        summaries.push(
            json!({"dataset":name, "rows":rows, "logit_bytes":4*rows*width,
            "pooled":reference.cv["summaries"][dataset]["pooled"], "at_k":at_k,
            "seeds":seeds, "cost":cost}),
        );
    }
    ensure!(saved.len() == SOURCES.len() * SEEDS.len());
    Ok((json!({"archive":archive, "summaries":summaries}), saved))
}

pub(in crate::compare) struct Published {
    pub cv: Value,
    pub study: Study,
    pub exports: Value,
    pub(super) traces: Vec<replay::Trace>,
    pub(in crate::compare::paired) saved: Vec<SavedRun>,
}

/// All grouped figures use one pass over the historical prediction traces.
pub(in crate::compare) fn published() -> Result<Published> {
    let (mut reference, study) = Reference::load()?;
    let (exports, saved) = verify(Path::new(RESULTS), &mut reference)?;
    Ok(Published {
        cv: reference.cv,
        study,
        exports,
        traces: reference.traces,
        saved,
    })
}

pub fn run(args: Args) -> Result<()> {
    let (mut reference, _) = Reference::load()?;
    let root = match args.archive {
        Some(root) => root,
        None => collect()?,
    };
    let (result, _) = verify(&root, &mut reference)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(());
    }
    println!("Five fits · report → report + source-ordered CSV · six measured pairs");
    for summary in result["summaries"].as_array().unwrap() {
        let files = summary["seeds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["file"]["bytes"].as_u64().unwrap())
            .collect::<Vec<_>>();
        println!(
            "{} · {} rows · {} temporary bytes · CSV bytes {files:?}",
            summary["dataset"].as_str().unwrap(),
            summary["rows"],
            summary["logit_bytes"]
        );
        if let Some(points) = summary["at_k"].as_array() {
            for point in points {
                println!(
                    "  Top {} · MAP ↑ {:.6} · recall ↑ {:.6}",
                    point["k"],
                    point["map"].as_f64().unwrap(),
                    point["recall"].as_f64().unwrap()
                );
            }
        } else {
            println!(
                "  Log loss ↓ {:.6} · accuracy ↑ {:.6} · macro F1 ↑ {:.6}",
                summary["pooled"]["log_loss"].as_f64().unwrap(),
                summary["pooled"]["accuracy"].as_f64().unwrap(),
                summary["pooled"]["macro_f1"].as_f64().unwrap()
            );
        }
        super::jobs::print_costs(&summary["cost"]);
    }
    Ok(())
}
