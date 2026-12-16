//! Four separate requests versus a single grid on identical log bytes.
mod inputs;

use super::{
    atlas, digest, document, save,
    trials::{
        costs::{Costs, print_costs, without_cost},
        schedule,
    },
    valid_hash,
};
use crate::install::sha256;
use anyhow::{Result, ensure};
use inputs::{GRID, NAMES, prepare};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const RESULTS: &str = "benchmarks/results";
const FILE: &str = "native-stopping-replay.json";
const AUDITED: &str = "a04a700743fb76812d0535ab595e615cafdc2937eec239a99ff86d8269ab50c1";
const PLAN: &str = "9d1db9dc337f008f6bc65345f01d37eb8f4f9304d50d561e0b9d9bcfd6005ce1";
const MODES: [&str; 2] = ["separate", "grid"];

#[derive(clap::Args)]
pub struct Args {
    /// Verify archived decisions and costs without executing the CLI.
    #[arg(long, num_args = 0..=1, default_missing_value = RESULTS)]
    archive: Option<PathBuf>,
    /// Include every individual report and the six paired measurements.
    #[arg(long, requires = "archive")]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    protocol_sha256: String,
    cli_sha256: String,
    cases: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    config_sha256: String,
    log_bytes: u64,
    processes: Vec<Observation>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    round: usize,
    mode: String,
    process: atlas::Timing,
    report: Value,
    binding_sha256: String,
}

impl Observation {
    fn binding(&self, cli: &str, case: &Case) -> Result<String> {
        let data = serde_json::to_vec(&(
            PLAN,
            cli,
            &case.name,
            &case.config_sha256,
            case.log_bytes,
            self.round,
            &self.mode,
            &self.process,
            &self.report,
        ))?;
        sha256(data.as_slice())
    }
}

fn jobs() -> impl Iterator<Item = (usize, &'static str, Option<usize>)> {
    schedule(&MODES).flat_map(|(round, mode)| {
        let separate = mode == MODES[0];
        let count = if separate { GRID.len() } else { 1 };
        (0..count).map(move |i| (round, mode, separate.then_some(i)))
    })
}

fn collect() -> Result<PathBuf> {
    let cli = crate::build("tabrivet", true)?;
    let root = crate::output_dir("stopping-replay.")?;
    let mut study = Archive {
        version: 1,
        protocol_sha256: PLAN.into(),
        cli_sha256: digest(&cli)?,
        cases: Vec::new(),
    };
    println!("Saving measurements in {}", root.display());
    for name in NAMES {
        let run = root.join(name);
        let input = prepare(name, Some(&run))?;
        let mut case = Case {
            name: name.into(),
            config_sha256: input.config_sha256,
            log_bytes: input.log_bytes,
            processes: Vec::new(),
        };
        for (round, mode, index) in jobs() {
            let (margins, waits) = index.map_or(("0,0.01", "5,0"), |i| GRID[i]);
            let (mut process, report) =
                atlas::worker(Command::new(&cli).arg("preview-stopping").arg(&run).args([
                    "--min-delta",
                    margins,
                    "--patience",
                    waits,
                ]))?;
            if !cfg!(any(target_os = "linux", target_os = "macos")) {
                process.peak_rss_bytes = None;
            }
            let mut row = Observation {
                round,
                mode: mode.into(),
                process,
                report,
                binding_sha256: String::new(),
            };
            row.binding_sha256 = row.binding(&study.cli_sha256, &case)?;
            case.processes.push(row);
        }
        ensure!(
            digest(&run.join("config.toml"))? == case.config_sha256
                && digest(&run.join("metrics.jsonl"))? == input.expected["log_sha256"],
            "changed replay input"
        );
        study.cases.push(case);
    }
    ensure!(digest(&cli)? == study.cli_sha256, "changed CLI");
    save(&root.join(FILE), &json!(study))?;
    Ok(root)
}

fn protocol() -> Result<()> {
    ensure!(
        digest(Path::new("benchmarks/stopping-replay-protocol.md"))? == PLAN,
        "changed stopping replay protocol"
    );
    Ok(())
}

pub(super) fn verify(dir: &Path) -> Result<Value> {
    protocol()?;
    let file = dir.join(FILE);
    if dir == Path::new(RESULTS) {
        ensure!(
            digest(&file)? == AUDITED,
            "changed published stopping replay"
        );
    }
    let study: Archive = document(&file)?;
    ensure!(
        study.version == 1
            && study.protocol_sha256 == PLAN
            && valid_hash(&study.cli_sha256)
            && study.cases.len() == NAMES.len(),
        "invalid stopping replay study"
    );
    let mut summaries = Vec::new();
    for (case, name) in study.cases.iter().zip(NAMES) {
        let input = prepare(name, None)?;
        ensure!(
            case.name == name
                && case.config_sha256 == input.config_sha256
                && case.log_bytes == input.log_bytes
                && case.processes.len() == jobs().count(),
            "invalid {name} history or schedule"
        );
        let mut costs = Costs::default();
        for (row, (round, mode, index)) in case.processes.iter().zip(jobs()) {
            ensure!(
                row.round == round
                    && row.mode == mode
                    && row.binding(&study.cli_sha256, case)? == row.binding_sha256,
                "changed {name} round {round} {mode} observation"
            );
            let mut expected = input.expected.clone();
            if let Some(i) = index {
                expected["previews"] = json!([input.expected["previews"][i]]);
            }
            ensure!(
                without_cost(row.report.clone())? == expected,
                "wrong {name} decisions in round {round} {mode}"
            );
            costs.add(
                round,
                usize::from(index.is_none()),
                &row.process,
                &row.report,
            )?;
        }
        summaries.push(json!({"name":name, "log_bytes":case.log_bytes,
            "expected":input.expected, "cost":costs.summary(&MODES)}));
    }
    Ok(json!({"archive":study, "summaries":summaries}))
}

pub fn run(args: Args) -> Result<()> {
    let root = match args.archive {
        Some(path) => path,
        None => {
            protocol()?;
            collect()?
        }
    };
    let report = verify(&root)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!("Four serial requests → one grid · six measured pairs per input");
    for (name, row) in NAMES.iter().zip(report["summaries"].as_array().unwrap()) {
        println!(
            "{name} · {} epochs · {} log bytes",
            row["expected"]["recorded_epochs"], row["log_bytes"]
        );
        print_costs(&row["cost"]);
    }
    Ok(())
}
