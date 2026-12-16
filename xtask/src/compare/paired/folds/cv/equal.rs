//! Identical five-fit jobs, with inverse group sizes either supplied by
//! the caller in the source CSV or taken directly from the fold plan.
mod quality;

use super::{
    K, RESULTS, SOURCES, Table, Worker, digest,
    jobs::{Observation, Pair},
    save, sha256,
};
use crate::compare::{document, paired::folds::Study, valid_hash};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

const PLAN: &str = "a8f5aed491b72b7ebff0a4221a3447a071e57e744380b3cf20e9ded925de82d7";
const AUDITED: &str = "abfe7f953ca43d3c276f400cf29ca9851ae7b30a88b168adf6623c235b51e5c8";
const FILE: &str = "native-equal-groups.json";
const MODES: [&str; 2] = ["column", "automatic"];
const MOTION: usize = 2;
const PAIR: Pair<'static> = Pair {
    dataset: MOTION,
    modes: &MODES,
    margins: [0.; 2],
    context: PLAN,
};

#[derive(clap::Args)]
pub struct Args {
    /// Verify all commands and recompute both models' scores without fitting.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include individual observations, seed scores and paired costs.
    #[arg(long, requires = "archive")]
    json: bool,
}

struct Input {
    csv: Vec<u8>,
    sha256: String,
    splits: Vec<[String; 2]>,
    split_bytes: usize,
}

impl Input {
    fn new(table: &Table, csv: Vec<u8>, expected: &str) -> Result<Self> {
        let source_hash = sha256(csv.as_slice())?;
        ensure!(source_hash == expected, "changed Motion source");
        let mut splits = Vec::new();
        let mut split_bytes = 0;
        for id in 0..K {
            let [train, outer] = table.csvs(&table.grouped, id)?;
            split_bytes += train.len() + outer.len();
            splits.push([sha256(&train[..])?, sha256(&outer[..])?]);
        }
        Ok(Self {
            csv,
            sha256: source_hash,
            splits,
            split_bytes,
        })
    }
}

fn inputs() -> Result<[Input; 2]> {
    ensure!(
        digest(Path::new("benchmarks/equal-groups-protocol.md"))? == PLAN,
        "changed protocol"
    );
    let (mut table, _) = Table::read(SOURCES[MOTION])?;
    let original = Input::new(
        &table,
        fs::read("examples/motion/train.csv")?,
        "d0636222a1f3983c40fa96b3c5c65bcee0a5250c5c5368189e9a56092d526ece",
    )?;
    let mut counts = BTreeMap::<String, usize>::new();
    for row in &table.rows {
        *counts.entry(row[0].to_owned()).or_default() += 1;
    }
    let mut csv = csv::Writer::from_writer(Vec::new());
    table.header.push_field("share");
    csv.write_record(&table.header)?;
    for row in &mut table.rows {
        row.push_field(&(1. / counts[&row[0]] as f64).to_string());
        csv.write_record(&*row)?;
    }
    let column = Input::new(
        &table,
        csv.into_inner()?,
        "0d1ef164e555097f47941c6b8f426379db2e9e9716a4561831cfe7b318aa7f46",
    )?;
    Ok([column, original])
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    protocol_sha256: String,
    cv_sha256: String,
    folds_sha256: String,
    cli_sha256: String,
    processes: Vec<Observation>,
}

fn collect(inputs: &[Input; 2]) -> Result<PathBuf> {
    let worker = Worker::rust("TabRivet", crate::build("tabrivet", true)?);
    let cli_sha256 = digest(&worker.bin)?;
    let dir = crate::output_dir("equal-groups.")?;
    println!("Saving runs in {}", dir.display());
    let processes = PAIR.measure(
        &dir,
        &worker,
        &cli_sha256,
        inputs.each_ref().map(|i| i.csv.as_slice()),
        [&["--weight-column", "share"], &["--equal-groups"]],
    )?;
    ensure!(
        digest(&worker.bin)? == cli_sha256,
        "worker changed during comparison"
    );
    let archive = Archive {
        version: 1,
        protocol_sha256: PLAN.into(),
        cv_sha256: super::AUDITED.into(),
        folds_sha256: super::super::AUDITED.into(),
        cli_sha256,
        processes,
    };
    save(&dir.join(FILE), &serde_json::to_value(&archive)?)?;
    // Verify both physical files for all 70 splits outside the timers.
    for r in &archive.processes {
        r.files(&dir, &worker, SOURCES[MOTION].name, 0.)?;
    }
    Ok(dir)
}

fn verify(root: &Path, inputs: &[Input; 2], cv: &Value, quality: &[Value]) -> Result<Value> {
    let file = root.join(FILE);
    if root == Path::new(RESULTS) {
        ensure!(
            digest(&file)? == AUDITED,
            "changed published equal-group study"
        );
    }
    let archive: Archive = document(&file)?;
    ensure!(
        archive.version == 1
            && archive.protocol_sha256 == PLAN
            && archive.cv_sha256 == super::AUDITED
            && archive.folds_sha256 == super::super::AUDITED
            && valid_hash(&archive.cli_sha256),
        "changed equal-groups archive"
    );
    let mut previous = None;
    let mut cost = PAIR.verify(
        &archive.processes,
        &archive.cli_sha256,
        cv,
        |row, arm, index, original| {
            let round = row.round;
            let expected = &quality[0]["seeds"][index];
            let weighted = quality::check(row, original, &inputs[arm], expected)
                .with_context(|| format!("round {round} {}", row.mode))?;
            if let Some(first) = previous.take() {
                ensure!(
                    weighted == first,
                    "different weighted reports in round {round}"
                );
            } else {
                previous = Some(weighted);
            }
            Ok(())
        },
    )?;
    cost["input_bytes"] = json!(inputs.each_ref().map(|x| x.csv.len()));
    cost["split_bytes"] = json!(inputs.each_ref().map(|x| x.split_bytes));
    Ok(json!({"archive":archive,"quality":quality,"cost":cost}))
}

/// Share both historical trace traversals with the other fold figures.
pub(in crate::compare) fn verified(root: &Path, cv: &Value, study: &Study) -> Result<Value> {
    verify(root, &inputs()?, cv, &quality::compare(study, cv)?)
}

pub fn run(args: Args) -> Result<()> {
    let inputs = inputs()?;
    let (cv, study) = super::verified(Path::new(RESULTS))?;
    let quality = quality::compare(&study, &cv)?;
    let root = match args.archive {
        Some(path) => path,
        None => collect(&inputs)?,
    };
    let out = verify(&root, &inputs, &cv, &quality)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }
    println!("Three seeds · window → person · log loss ↓ · accuracy ↑ · macro F1 ↑");
    for r in &quality {
        print!("{}", r["engine"].as_str().unwrap());
        for key in super::metrics::fields("motion") {
            print!(
                " · {:.6} → {:.6}",
                r["windows"][key].as_f64().unwrap(),
                r["people"][key].as_f64().unwrap()
            );
        }
        println!();
    }
    let cost = &out["cost"];
    println!(
        "Column → automatic · input bytes {} · split bytes {}",
        cost["input_bytes"], cost["split_bytes"]
    );
    super::jobs::print_costs(cost);
    Ok(())
}
