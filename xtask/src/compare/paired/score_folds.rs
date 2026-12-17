//! Check the same fifteen exports and costs both at collection and on a
//! clean checkout. No reference files depend on the scorer under test.
mod inputs;

use super::{
    SEEDS, exports::scores_agree, folds::cv::out_of_fold, schedule, time_folds, valid_hash,
};
use crate::{
    compare::{
        Worker,
        atlas::{Timing, worker},
        digest, document, save,
        trials::costs::{check_cost, without_cost},
    },
    install::sha256,
};
use anyhow::{Context, Result, ensure};
use inputs::CASES;
pub(in crate::compare) use inputs::Input;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};

const PLAN: &str = "ebd011f928e4ddf28f7f360591520302fa76a99e6420a5875830fe57b91a23e2";
const COMMANDS: usize = CASES.len() * SEEDS.len();
const RESULTS: &str = "benchmarks/results";
const FILE: &str = "native-score-folds.json";
const AUDITED: &str = "8297836d1b1730a6529e5be7121ea01193101fd9a4a7701ebb820175564f702d";

#[derive(clap::Args)]
#[command(group(clap::ArgGroup::new("action").args(["archive","guard_builds","prepare"]).required(true)))]
pub struct Args {
    /// Check an archived scoring schedule and reconstruct the original inputs.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Write fifteen portable run directories without measuring or fitting.
    #[arg(long, value_name = "NEW_DIRECTORY")]
    prepare: Option<PathBuf>,
    /// Measure fifteen inference-only processes on Unix, rejecting any build overlap.
    #[arg(long)]
    guard_builds: bool,
    /// Include every command, cost, digest and result.
    #[arg(long, requires = "archive", conflicts_with_all = ["prepare", "guard_builds"])]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    case: String,
    seed: u64,
    inputs: Value,
    process: Timing,
    report: Value,
    binding_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    protocol_sha256: String,
    cli_sha256: String,
    guarded: bool,
    attempts: Vec<schedule::Attempt<Observation>>,
}

impl Observation {
    fn binding(&self, cli: &str) -> Result<String> {
        let bytes = serde_json::to_vec(&(
            PLAN,
            cli,
            &self.case,
            self.seed,
            &self.inputs,
            &self.process,
            &self.report,
        ))?;
        sha256(&bytes[..])
    }

    fn check(&self, input: &Input<'_>, cli: &str) -> Result<()> {
        ensure!(
            self.case == input.case
                && self.seed == input.seed
                && self.inputs == input.identity
                && self.binding(cli)? == self.binding_sha256,
            "changed worker, order, inputs or output at {} seed {}",
            input.case,
            input.seed
        );
        check_cost(&self.process, &self.report)?;
        let actual = without_cost(self.report.clone())?;
        ensure!(
            scores_agree(&actual, &input.expected),
            "changed scores or alignment at {} seed {}",
            input.case,
            input.seed
        );
        Ok(())
    }
}

fn prepare(root: &Path, inputs: &[Input<'_>]) -> Result<()> {
    for input in inputs {
        input.write(root)?;
    }
    println!(
        "Restored {COMMANDS} reports and exports under {}",
        root.display()
    );
    Ok(())
}

fn collect(inputs: &[Input<'_>]) -> Result<PathBuf> {
    let cli = Worker::rust(
        "TabRivet",
        crate::artifact("tabrivet", &["--release", "--no-default-features"])?,
    );
    let cli_sha256 = digest(&cli.bin)?;
    let root = crate::output_dir("score-folds.")?;
    prepare(&root, inputs)?;
    let attempts = schedule::collect::<_, COMMANDS>(&root.join("attempts.jsonl"), true, 0, |i| {
        let input = &inputs[i];
        ensure!(digest(&cli.bin)? == cli_sha256, "changed executable");
        let mut cmd = cli.command();
        cmd.arg("score-folds")
            .arg(input.directory(&root))
            .arg(&input.source)
            .args(["--target", input.target]);
        let (mut process, report) = worker(&cmd)?;
        if !cfg!(any(target_os = "linux", target_os = "macos")) {
            process.peak_rss_bytes = None;
        }
        let mut row = Observation {
            case: input.case.into(),
            seed: input.seed,
            inputs: input.identity.clone(),
            process,
            report,
            binding_sha256: String::new(),
        };
        row.binding_sha256 = row.binding(&cli_sha256)?;
        Ok(row)
    })?;
    let archive = Archive {
        version: 1,
        protocol_sha256: PLAN.into(),
        cli_sha256,
        guarded: true,
        attempts,
    };
    save(
        &root.join("measurements.json"),
        &serde_json::to_value(&archive)?,
    )?;
    ensure!(digest(&cli.bin)? == archive.cli_sha256);
    for input in inputs {
        input.check_files(&root)?;
    }
    fs::copy(root.join("measurements.json"), root.join(FILE))?;
    Ok(root)
}

#[derive(Serialize)]
pub(in crate::compare) struct Summary {
    pub case: &'static str,
    pub rows: u64,
    pub source_bytes: u64,
    pub report_bytes: [usize; 3],
    pub export_bytes: [usize; 3],
    pub former_label_write_bytes: usize,
    pub former_label_read_bytes: usize,
    pub temporary_label_bytes: usize,
    #[serde(flatten)]
    pub cost: schedule::Medians,
}

#[derive(Serialize)]
struct Study {
    archive: Archive,
    summaries: Vec<Summary>,
    waits: usize,
    discarded_commands: usize,
    seeds: [u64; 3],
}

fn verify(dir: &Path, inputs: &[Input<'_>]) -> Result<Study> {
    let file = dir.join(FILE);
    if dir == Path::new(RESULTS) {
        ensure!(
            digest(&file)? == AUDITED,
            "published scoring schedule changed"
        );
    }
    let archive: Archive = document(&file)?;
    ensure!(
        archive.version == 1
            && archive.protocol_sha256 == PLAN
            && archive.guarded
            && valid_hash(&archive.cli_sha256)
            && inputs.len() == COMMANDS,
        "wrong scoring protocol"
    );
    let kept = schedule::audit(&archive.attempts, true, 0, COMMANDS, |i, row| {
        row.check(&inputs[i], &archive.cli_sha256)
    })?;
    let mut summaries = vec![];
    for (runs, measured) in inputs
        .as_chunks::<3>()
        .0
        .iter()
        .zip(kept.samples.as_chunks::<3>().0)
    {
        let input = &runs[0];
        summaries.push(Summary {
            case: input.case,
            rows: input.rows,
            source_bytes: input.source_bytes,
            report_bytes: runs.each_ref().map(|r| r.report.len()),
            export_bytes: runs.each_ref().map(|r| r.csv.len()),
            former_label_write_bytes: input.old_bytes,
            former_label_read_bytes: input.old_bytes,
            temporary_label_bytes: 0,
            cost: schedule::medians(measured.iter().map(|r| (&r.process, &r.report)))?,
        });
    }
    Ok(Study {
        waits: kept.waits,
        discarded_commands: kept.discarded_commands,
        archive,
        summaries,
        seeds: SEEDS,
    })
}

/// The figures share the grouped and chronological replays. Pair each
/// verified prediction CSV with its own measured score, in schedule order.
pub(in crate::compare) fn published(
    grouped: &out_of_fold::Published,
    time: &time_folds::backtest::Study,
    mut visit: impl FnMut(&Input<'_>, &Value) -> Result<()>,
) -> Result<Vec<Summary>> {
    let inputs = inputs::restored(grouped, time)?;
    let study = verify(Path::new(RESULTS), &inputs)?;
    let kept = study.archive.attempts.last().context("missing schedule")?;
    for (input, row) in inputs.iter().zip(kept.samples.iter().flatten()) {
        visit(input, &row.report)?;
    }
    Ok(study.summaries)
}

pub fn run(args: Args) -> Result<()> {
    let grouped = out_of_fold::published()?;
    let (_, _, time) = time_folds::published()?;
    let inputs = inputs::restored(&grouped, &time)?;
    if let Some(dir) = args.prepare {
        if let Some(parent) = dir.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(&dir)?;
        return prepare(&dir, &inputs);
    }
    let root = if let Some(dir) = args.archive {
        dir
    } else {
        ensure!(
            args.guard_builds && cfg!(unix),
            "measurement requires --guard-builds on Unix"
        );
        collect(&inputs)?
    };
    let result = verify(&root, &inputs)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(());
    }
    println!(
        "{COMMANDS} exports · 53,412 predictions · one source and one export scan per command"
    );
    for s in result.summaries {
        let peak = s
            .cost
            .peak_rss_mib
            .map_or_else(|| "unavailable".into(), |v| format!("{v:.3} MiB"));
        println!(
            "{} · {} rows · label copy ↓ {} → {} bytes · median wall ↓ {:.3} ms · peak ↓ {peak}",
            s.case,
            s.rows,
            s.former_label_write_bytes,
            s.temporary_label_bytes,
            s.cost.wall_seconds * 1000.
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn verify_even_the_discarded_prefix_and_keep_only_the_first_clear_run() -> Result<()> {
        let archive: Archive = document(Path::new("..").join(RESULTS).join(FILE))?;
        let kept = json!(archive.attempts[0]);
        let mut retry = kept.clone();
        retry["busy"] = json!(["rustc"]);
        retry["accepted"] = false.into();
        for sample in &mut retry["samples"].as_array_mut().unwrap()[2..] {
            *sample = Value::Null;
        }
        let replay = |prefix: &Value| -> Result<usize> {
            let log = serde_json::from_value::<Vec<schedule::Attempt<Observation>>>(json!([
                prefix, kept
            ]))?;
            let result = schedule::audit(&log, true, 0, COMMANDS, |_, row| {
                ensure!(row.binding(&archive.cli_sha256)? == row.binding_sha256);
                Ok(())
            })?;
            Ok(result.discarded_commands)
        };
        assert_eq!(replay(&retry)?, 2);
        assert!(replay(&kept).is_err());
        let mut gap = retry.clone();
        gap["samples"].as_array_mut().unwrap().swap(1, 2);
        assert!(replay(&gap).is_err());
        retry["samples"][1]["report"]["at_k"][1]["map"] = json!(0.);
        assert!(replay(&retry).is_err());
        Ok(())
    }

    #[test]
    fn tolerances_apply_to_scores_only_even_in_nested_reports() {
        let original = json!({"at_k":[{"map":0.8,"k":3}], "rmse":1., "weight_sum":1.});
        let mut rounded = original.clone();
        rounded["rmse"] = json!(1. + 1e-10);
        rounded["at_k"][0]["map"] = json!(0.8 + 1e-13);
        assert!(scores_agree(&rounded, &original));
        rounded["weight_sum"] = json!(1. + 1e-13);
        assert!(!scores_agree(&rounded, &original));
        rounded["weight_sum"] = json!(1.);
        rounded["at_k"][0]["map"] = json!(0.8 + 1e-10);
        assert!(!scores_agree(&rounded, &original));
    }
}
