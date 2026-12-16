//! Identical five-fit jobs, with inverse group sizes either supplied by
//! the caller in the source CSV or taken directly from the fold plan.
mod quality;

use super::{
    K, RESULTS, SEED, SEEDS, SELECTION, SOURCES, Table, Worker, atlas, digest, model, read_json,
    recipe, replay, save, sha256,
};
use crate::compare::{document, paired::folds::Study, trials, valid_hash};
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
struct Observation {
    round: usize,
    mode: String,
    seed: u64,
    recipe_sha256: String,
    process: atlas::Timing,
    report: Value,
    binding_sha256: String,
}

impl Observation {
    fn binding(&self, worker: &str) -> Result<String> {
        let data = serde_json::to_vec(&(
            PLAN,
            worker,
            self.round,
            &self.mode,
            self.seed,
            &self.recipe_sha256,
            &self.process,
            &self.report,
        ))?;
        sha256(data.as_slice())
    }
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

fn schedule() -> impl Iterator<Item = (usize, usize, usize)> {
    trials::schedule(&MODES).map(|(round, mode)| {
        let arm = usize::from(mode == MODES[1]);
        (round, arm, round.saturating_sub(1) % SEEDS.len())
    })
}

fn collect(inputs: &[Input; 2]) -> Result<PathBuf> {
    let worker = Worker::rust("TabRivet", crate::build("tabrivet", true)?);
    let cli_sha256 = digest(&worker.bin)?;
    let dir = crate::output_dir("equal-groups.")?;
    println!("Saving runs in {}", dir.display());
    for (mode, input) in MODES.into_iter().zip(inputs) {
        let base = dir.join(mode);
        fs::create_dir(&base)?;
        fs::write(base.join("train.csv"), &input.csv)?;
        fs::copy(
            "examples/motion/validation.csv",
            base.join("validation.csv"),
        )?;
        ensure!(digest(&base.join("validation.csv"))? == SELECTION[MOTION]);
        for seed in SEEDS {
            fs::write(
                base.join(format!("{seed}.yaml")),
                recipe(SOURCES[MOTION], seed)?,
            )?;
        }
    }
    let mut processes = Vec::new();
    for (round, arm, index) in schedule() {
        let mode = MODES[arm];
        let seed = SEEDS[index];
        let base = dir.join(mode);
        let path = base.join(format!("{seed}.yaml"));
        let run = base.join(format!("round-{round}"));
        let recipe_sha256 = digest(&path)?;
        let mut cmd = worker.command();
        cmd.arg("cross-validate")
            .arg(path)
            .args([
                "--group",
                "subject",
                "--folds",
                &K.to_string(),
                "--split-seed",
                &SEED.to_string(),
                "--run",
            ])
            .arg(&run);
        if arm == 0 {
            cmd.args(["--weight-column", "share"]);
        } else {
            cmd.arg("--equal-groups");
        }
        println!("Round {round} · {mode} · seed {seed}");
        let (mut process, mut report) = atlas::worker(&cmd)?;
        if !cfg!(any(target_os = "linux", target_os = "macos")) {
            process.peak_rss_bytes = None;
        }
        ensure!(
            report == read_json(&run.join("report.json"))?,
            "CLI and saved report differ"
        );
        for id in 0..K {
            let key = &mut report["folds"][id]["model"];
            ensure!(*key == json!(run.join(model(id))));
            *key = model(id).into();
        }
        let mut row = Observation {
            round,
            mode: mode.into(),
            seed,
            recipe_sha256,
            process,
            report,
            binding_sha256: String::new(),
        };
        row.binding_sha256 = row.binding(&cli_sha256)?;
        processes.push(row);
    }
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
        let run = dir.join(&r.mode).join(format!("round-{}", r.round));
        ensure!(digest(&run.join("selection.csv"))? == SELECTION[MOTION]);
        for id in 0..K {
            for name in ["train", "outer"] {
                let path = run.join(format!("fold-{id:03}/{name}.csv"));
                ensure!(
                    digest(&path)? == r.report["folds"][id][name]["sha256"],
                    "changed routed CSV {}",
                    path.display()
                );
            }
        }
    }
    Ok(dir)
}

fn costs(rows: &[Observation], inputs: &[Input; 2]) -> Result<Value> {
    let mut wall = [[0.; 2]; 6];
    let mut op = wall;
    let mut peak = wall;
    let mut complete = true;
    for r in rows {
        let (seconds, _) = replay::check_cost(&r.process, &r.report)?;
        if r.round == 0 {
            continue;
        }
        let i = r.round - 1;
        let j = usize::from(r.mode == MODES[1]);
        wall[i][j] = r.process.wall_seconds * 1e3;
        op[i][j] = seconds * 1e3;
        if let Some(bytes) = r.process.peak_rss_bytes {
            peak[i][j] = bytes as f64;
        } else {
            complete = false;
        }
    }
    Ok(json!({"modes":MODES,
        "input_bytes":inputs.each_ref().map(|x| x.csv.len()),
        "split_bytes":inputs.each_ref().map(|x| x.split_bytes),
        "wall_ms":trials::metric(wall,false),"operation_ms":trials::metric(op,false),
        "peak_bytes":complete.then(|| trials::metric(peak,false)),
        "peak_mib":complete.then(|| trials::metric(peak.map(|p|p.map(|v|v/1_048_576.)),false))}))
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
            && valid_hash(&archive.cli_sha256)
            && archive.processes.len() == schedule().count(),
        "changed equal-groups archive"
    );
    let mut previous = None;
    for (row, (round, arm, index)) in archive.processes.iter().zip(schedule()) {
        ensure!(
            row.round == round
                && row.mode == MODES[arm]
                && row.seed == SEEDS[index]
                && row.recipe_sha256 == sha256(recipe(SOURCES[MOTION], row.seed)?.as_bytes())?
                && row.binding(&archive.cli_sha256)? == row.binding_sha256,
            "changed order, worker, timing or report in round {round} {}",
            MODES[arm]
        );
        let original = &cv["archive"]["processes"][MOTION * SEEDS.len() + index]["report"];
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
    }
    let cost = costs(&archive.processes, inputs)?;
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
    for name in ["wall_ms", "operation_ms", "peak_bytes", "peak_mib"] {
        let v = &cost[name];
        if v.is_null() {
            println!("{name} ↓ unavailable");
        } else {
            println!(
                "{name} ↓ {:.3} → {:.3} · paired Δ {:+.3} · {}/6 lower",
                v["previous"].as_f64().unwrap(),
                v["current"].as_f64().unwrap(),
                v["paired_delta"].as_f64().unwrap(),
                v["wins"]
            );
        }
    }
    Ok(())
}
