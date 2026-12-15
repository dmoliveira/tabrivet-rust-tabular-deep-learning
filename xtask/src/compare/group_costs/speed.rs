//! Reuse a group-costs run, including its full scores, for paired comparisons
//! of two inference CLIs. Add a control just below the first spill.
pub(crate) mod csv;

use super::{BANK, CASES, Case, IN_MEMORY, RESULTS, Study, Workload, collect};
use crate::{
    artifact,
    compare::{
        digest, invoke, read_json, save,
        trials::{self, Comparison, SIDES, Trial},
        valid_hash,
    },
    output_dir,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const FILE: &str = "native-report-speed.json";
const PLAN: &str = "7dbe2553b32f3afdce0a7e5818ae3810b0e9931d3a37b364df3aa3be8836cdaa";
const AUDITED: &str = "5886cd98eed8e8b1d39ec1339746bf77804d279dd4d33272609d65c8bb220059";

#[derive(clap::Args)]
pub struct Args {
    /// A complete local group-costs directory. Reuse its models without fitting.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    fixtures: Option<PathBuf>,
    /// Inference-only control executable with --group-by support.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    previous: Option<PathBuf>,
    /// Candidate inference executable (default: build the current source).
    #[arg(long, conflicts_with = "archive")]
    candidate: Option<PathBuf>,
    /// Verify the published measurements or a local directory, including its reports.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct Pair {
    #[serde(flatten)]
    overall: Workload,
    grouped_trials: Vec<Trial>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    text: Option<Value>,
}

#[derive(Serialize, Deserialize)]
struct Run {
    protocol_sha256: String,
    previous_sha256: String,
    current_sha256: String,
    workloads: Vec<Pair>,
}

pub(in crate::compare) struct Summary {
    pub name: &'static str,
    pub rows: usize,
    pub overall: Comparison,
    pub grouped: Comparison,
}

fn cases() -> impl Iterator<Item = Case> {
    CASES.into_iter().chain([IN_MEMORY])
}

fn measure(
    case: Case,
    programs: [&Path; 2],
    fixtures: &Path,
    dir: &Path,
    original: Option<&Workload>,
) -> Result<Pair> {
    let model = if case.text() {
        fixtures.join("Reviews.safetensors")
    } else {
        let name = if case.repeated() {
            BANK.name
        } else {
            case.name
        };
        fixtures.join(name).join("best.safetensors")
    };
    let mut cmd = Command::new(programs[0]);
    if case.text() {
        cmd.arg("text");
    }
    let identity = invoke(cmd.arg("inspect").arg(&model))?;
    let content = identity["content_sha256"]
        .as_str()
        .context("missing model identity")?;
    let model_hash = digest(&model)?;
    let scratch = tempfile::tempdir_in(dir)?;
    let path = if original.is_none() {
        collect::repeated(scratch.path(), case.rows / BANK.rows)?
    } else if case.repeated() {
        fixtures.join("repeated.csv")
    } else {
        case.input.into()
    };
    let input = case.input_sha256()?;
    ensure!(digest(&path)? == input, "different evaluation input");
    let file = format!("{}.json", case.name);
    let mut grouped = match original {
        Some(w) => {
            ensure!(w.content_sha256 == content, "different fitted model");
            read_json(&fixtures.join(&file))?
        }
        None => Value::Null,
    };
    let mut overall = grouped["overall"].clone();
    let mut text = None;
    let mut run = |by_group| -> Result<Vec<Trial>> {
        let mut trials = Vec::new();
        for (round, side) in trials::schedule(&SIDES) {
            let program = programs[usize::from(side == SIDES[1])];
            let mut job = case.score(program, &model, &path, case.batch(), by_group)?;
            if case.text() {
                let meta = job["text"].take();
                ensure!(
                    meta["input"]["sha256"] == input
                        && meta["content_sha256"] == content
                        && meta["input"]["rows"] == case.rows,
                    "different text inputs or model"
                );
                ensure!(
                    text.get_or_insert_with(|| meta.clone()) == &meta,
                    "different text inputs, model or encoding"
                );
            }
            let report = job["result"].take();
            let expected = if by_group { &mut grouped } else { &mut overall };
            if expected.is_null() {
                ensure!(original.is_none() && round == 0 && side == SIDES[0] && report.is_object());
                *expected = report;
            } else {
                ensure!(
                    *expected == report,
                    "different scores: {side} round {round}, grouped={by_group}"
                );
            }
            trials.push(Trial::new(round, side, &job)?);
        }
        Ok(trials)
    };
    let trials = run(false)?;
    let grouped_trials = run(true)?;
    ensure!(
        grouped["overall"] == overall
            && overall["rows"] == case.rows
            && grouped["groups"].as_array().map(Vec::len) == Some(case.groups)
            && model_hash == digest(&model)?
            && input == digest(&path)?,
        "different pooled report, group count, model or input"
    );
    let out = dir.join(file);
    save(&out, &grouped)?;
    Ok(Pair {
        overall: Workload {
            name: case.name.into(),
            group_by: case.key.into(),
            groups: case.groups,
            rows: case.rows,
            batch_size: case.batch(),
            input_sha256: input,
            recipe_sha256: digest(Path::new(case.recipe))?,
            content_sha256: content.into(),
            overall_sha256: collect::fingerprint(&overall)?,
            grouped_sha256: digest(&out)?,
            trials,
        },
        grouped_trials,
        text,
    })
}

struct Measured {
    dir: PathBuf,
    programs: [PathBuf; 2],
    study: Run,
}

fn measure_all(args: Args, prefix: &str, protocol: &str) -> Result<Measured> {
    let fixtures = args.fixtures.as_deref().context("missing --fixtures")?;
    let previous = args.previous.as_deref().context("missing --previous")?;
    let source: Study = serde_json::from_value(read_json(&fixtures.join(super::FILE))?)?;
    super::verify(&source, Some(fixtures))?;
    let previous_sha256 = digest(previous)?;
    let current = match args.candidate {
        Some(path) => path,
        None => artifact(
            "tabrivet",
            &["--profile", "inference", "--no-default-features"],
        )?,
    };
    let current_sha256 = digest(&current)?;
    ensure!(
        previous_sha256 != current_sha256 && previous_sha256 == digest(previous)?,
        "expected two distinct stable executables"
    );
    let dir = output_dir(prefix)?;
    println!("Reports and observations: {}", dir.display());
    let mut workloads = Vec::new();
    for (i, case) in cases().enumerate() {
        workloads.push(
            measure(
                case,
                [previous, &current],
                fixtures,
                &dir,
                source.workloads.get(i),
            )
            .with_context(|| case.name)?,
        );
    }
    ensure!(current_sha256 == digest(&current)? && previous_sha256 == digest(previous)?);
    let study = Run {
        protocol_sha256: protocol.into(),
        previous_sha256,
        current_sha256,
        workloads,
    };
    Ok(Measured {
        dir,
        programs: [previous.into(), current],
        study,
    })
}

fn summaries(study: &Run, local: Option<&Path>, protocol: &str) -> Result<Vec<Summary>> {
    ensure!(
        study.protocol_sha256 == protocol
            && valid_hash(&study.previous_sha256)
            && valid_hash(&study.current_sha256)
            && study.previous_sha256 != study.current_sha256
            && study.workloads.len() == cases().count(),
        "invalid report comparison"
    );
    let compare =
        |samples: &[Trial]| trials::compare(samples.iter().map(|t| (t, t.wall_seconds())));
    study
        .workloads
        .iter()
        .zip(cases())
        .map(|(p, case)| {
            p.overall
                .verify(case, local, &study.workloads[0].overall.content_sha256)?;
            Ok(Summary {
                name: case.name,
                rows: case.rows,
                overall: compare(&p.overall.trials)?,
                grouped: compare(&p.grouped_trials)?,
            })
        })
        .collect()
}

fn print(label: &str, summaries: Vec<Summary>) {
    println!("{label} · wall time and peak RAM ↓ · median of six pairs");
    for s in summaries {
        for (mode, pair) in [("overall", s.overall), ("grouped", s.grouped)] {
            println!(
                "{} · {} rows · {mode} {:.3} → {:.3} ms · {} → {} MiB · paired {:+.3} ms ({}/6 faster)",
                s.name,
                s.rows,
                pair.previous.wall_ms,
                pair.current.wall_ms,
                trials::format_mib(pair.previous.peak_mib),
                trials::format_mib(pair.current.peak_mib),
                pair.paired_wall_ms,
                pair.wall_faster
            );
        }
    }
}

pub fn run(args: Args) -> Result<()> {
    if args.archive.as_deref() == Some(Path::new(RESULTS)) {
        let all = published(Path::new(RESULTS))?;
        for (label, summaries) in all.pairs {
            print(label, summaries);
        }
        println!("Follow-up against the pre-group CLI");
        super::print(all.history);
        return Ok(());
    }
    check_plan()?;
    let dir = match args.archive {
        Some(dir) => dir,
        None => {
            let Measured { dir, study, .. } = measure_all(args, "report-speed.", PLAN)?;
            save(&dir.join(FILE), &serde_json::to_value(study)?)?;
            dir
        }
    };
    let study = serde_json::from_value(read_json(&dir.join(FILE))?)?;
    print("Local", summaries(&study, Some(&dir), PLAN)?);
    Ok(())
}

fn check_plan() -> Result<()> {
    ensure!(
        digest(Path::new("benchmarks/report-speed-protocol.md"))? == PLAN,
        "changed report comparison plan"
    );
    Ok(())
}

pub(in crate::compare) struct Published {
    pub pairs: [(&'static str, Vec<Summary>); 4],
    pub history: Vec<super::Summary>,
}

// The confirmation uses the first grouped CLI. Each exploratory trial
// starts from the same later revision, with one or both changes applied.
pub(in crate::compare) fn published(data: &Path) -> Result<Published> {
    check_plan()?;
    let load = |file: &str, hash: &str| -> Result<Run> {
        let path = data.join(file);
        ensure!(digest(&path)? == hash, "changed report trials: {file}");
        Ok(serde_json::from_value(read_json(&path)?)?)
    };
    let primary = load(FILE, AUDITED)?;
    let scalar = load(
        "native-report-scalar.json",
        "6f92c54df8a530460cc0ec97b5e2a2d9780e9b27438ffb26b5751eb88934bacd",
    )?;
    let spill = load(
        "native-report-spill.json",
        "3f2880fe0c98488ffbce2078db502f1a522a1ffd3e13e806a19b857a0d3bb070",
    )?;
    let both = load(
        "native-report-both.json",
        "9567ac45b41f505fbc2c7e0acf79b4851eea8579848db7386356506186cc3dfc",
    )?;
    let original = super::load(data)?;
    let path = data.join("native-report-history.json");
    ensure!(
        digest(&path)? == "dc31182f5551b77716ecb11ad02385afe67ce5eabde1e06bb34b4f90c320a5c1",
        "changed historical comparison"
    );
    let history: Study = serde_json::from_value(read_json(&path)?)?;
    ensure!(
        history.previous_sha256 == original.previous_sha256
            && history.current_sha256 == primary.current_sha256
            && primary.previous_sha256 == original.current_sha256
            && primary.current_sha256 == both.current_sha256
            && scalar.previous_sha256 == both.previous_sha256
            && spill.previous_sha256 == both.previous_sha256,
        "different reference programs"
    );
    for ((p, w), h) in primary
        .workloads
        .iter()
        .zip(&original.workloads)
        .zip(&history.workloads)
    {
        ensure!(
            p.overall.matches_reports(w) && h.matches_reports(w),
            "changed {} scores",
            w.name
        );
    }
    for stage in [&scalar, &spill, &both] {
        for (p, q) in primary.workloads.iter().zip(&stage.workloads) {
            ensure!(
                p.overall.matches_reports(&q.overall),
                "changed {} scores",
                p.overall.name
            );
        }
    }
    Ok(Published {
        pairs: [
            ("Confirmation", summaries(&primary, None, PLAN)?),
            ("Binary scoring", summaries(&scalar, None, PLAN)?),
            ("Block reads", summaries(&spill, None, PLAN)?),
            ("Both", summaries(&both, None, PLAN)?),
        ],
        history: super::verify(&history, None)?,
    })
}
