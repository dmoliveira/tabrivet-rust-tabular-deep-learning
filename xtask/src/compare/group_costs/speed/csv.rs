//! Matched descriptive scans and the same evaluation jobs as report-speed.
//! Compare the statistical output after each worker exits. Only the scan
//! exposes an inner timer consistently across all its inputs.
use super::{
    Args, Comparison, Measured, RESULTS, Run, SIDES, Trial, collect, digest, read_json, save,
    trials,
};
use crate::replay::timed;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const FILE: &str = "native-csv-speed.json";
const PLAN: &str = "e201124576f1191c0abc5ec6e3dc035654a84035ecfee3b6299a89c33c0a7963";
const AUDITED: &str = "af8564d7d38494068f3b851ca7d60bd59774f8fef4f2c5dc19e4aedbbe3baac8";

struct Recipe {
    name: &'static str,
    path: &'static str,
    rows: [usize; 2],
    features: [usize; 2],
}

const RECIPES: [Recipe; 3] = [
    Recipe {
        name: "Motion",
        path: "examples/motion/classifier.yaml",
        rows: [5962, 1390],
        features: [36, 0],
    },
    Recipe {
        name: "Bank",
        path: "examples/bank/classifier.yaml",
        rows: [24712, 8238],
        features: [3, 8],
    },
    Recipe {
        name: "MSNBC",
        path: "examples/msnbc/next.yaml",
        rows: [172530, 37053],
        features: [4, 5],
    },
];

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: Trial,
    elapsed_seconds: f64,
    peak_before_output_bytes: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct Scan {
    recipe: String,
    recipe_sha256: String,
    report: Value,
    report_sha256: String,
    trials: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Archive {
    #[serde(flatten)]
    reports: Run,
    scans: Vec<Scan>,
}

pub(in crate::compare) struct Row {
    pub name: &'static str,
    pub rows: usize,
    pub task: &'static str,
    pub pair: Comparison,
    trials: Vec<Trial>,
}

impl Row {
    pub fn series(&self) -> Result<[[f64; 4]; 6]> {
        trials::series(&self.trials[SIDES.len()..], SIDES[0], SIDES[1])?
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected six CSV pairs"))
    }

    pub fn primary(&self) -> bool {
        self.name == "Bank × 127" && self.task == "Overall"
    }

    pub fn flagged(&self) -> bool {
        let p = &self.pair;
        (p.paired_wall_ms > 0.5 && p.paired_wall_ms > p.previous.wall_ms * 0.05)
            || p.paired_peak_mib.is_some_and(|v| v > 1.)
    }
}

fn scan(programs: &[PathBuf; 2], recipe: &Recipe) -> Result<Scan> {
    let recipe_sha256 = digest(Path::new(recipe.path))?;
    let mut trials = vec![];
    let mut report = Value::Null;
    for (round, mode) in trials::schedule(&SIDES) {
        let mut cmd = Command::new(&programs[usize::from(mode == SIDES[1])]);
        cmd.args(["describe", recipe.path])
            .env("RAYON_NUM_THREADS", "1");
        let mut job = timed(&cmd, None, 0)?;
        let r = job["result"].as_object_mut().context("missing scan")?;
        let elapsed_seconds = r
            .remove("elapsed_seconds")
            .and_then(|v| v.as_f64())
            .context("missing scan time")?;
        let peak_before_output_bytes = r.remove("peak_rss_bytes").and_then(|v| v.as_u64());
        r.remove("peak_rss_mib");
        if report.is_null() {
            report = job["result"].take();
        } else {
            ensure!(
                report == job["result"],
                "{}: changed scan in {mode}, round {round}",
                recipe.name
            );
        }
        trials.push(Sample {
            trial: Trial::new(round, mode, &job)?,
            elapsed_seconds,
            peak_before_output_bytes,
        });
    }
    Ok(Scan {
        recipe: recipe.path.into(),
        recipe_sha256,
        report_sha256: collect::fingerprint(&report)?,
        report,
        trials,
    })
}

fn measure(args: Args) -> Result<PathBuf> {
    let Measured {
        dir,
        programs,
        study,
    } = super::measure_all(args, "csv-speed.", PLAN)?;
    let scans = RECIPES
        .iter()
        .map(|r| scan(&programs, r))
        .collect::<Result<_>>()?;
    ensure!(
        digest(&programs[0])? == study.previous_sha256
            && digest(&programs[1])? == study.current_sha256,
        "changed executable"
    );
    save(
        &dir.join(FILE),
        &serde_json::to_value(Archive {
            reports: study,
            scans,
        })?,
    )?;
    Ok(dir)
}

fn summarize(scan: Scan, recipe: &Recipe) -> Result<Row> {
    let report = &scan.report;
    let path = Path::new(recipe.path);
    ensure!(
        scan.recipe == recipe.path
            && scan.recipe_sha256 == digest(path)?
            && scan.report_sha256 == collect::fingerprint(report)?
            && report["correlations"].as_array().is_some_and(Vec::is_empty)
            && report["numeric"].as_array().map(Vec::len) == Some(recipe.features[0])
            && report["categorical"].as_array().map(Vec::len) == Some(recipe.features[1]),
        "different recipe or scan output for {}",
        recipe.name
    );
    for (i, (split, file)) in [("train", "train.csv"), ("comparison", "validation.csv")]
        .into_iter()
        .enumerate()
    {
        ensure!(
            report[split]["rows"] == recipe.rows[i]
                && report[split]["sha256"] == digest(&path.with_file_name(file))?,
            "different {} {file}",
            recipe.name
        );
    }
    for s in &scan.trials {
        if let Some(peak) = s.peak_before_output_bytes {
            ensure!(
                peak > 0 && s.trial.peak_at_exit_bytes().is_none_or(|n| n >= peak),
                "invalid scan peak"
            );
        }
    }
    let pair = trials::compare(scan.trials.iter().map(|s| (&s.trial, s.elapsed_seconds)))?;
    Ok(Row {
        name: recipe.name,
        task: "Scan",
        rows: recipe.rows.iter().sum(),
        pair,
        trials: scan.trials.into_iter().map(|s| s.trial).collect(),
    })
}

fn check_plan() -> Result<()> {
    super::check_plan()?;
    ensure!(
        digest(Path::new("benchmarks/csv-speed-protocol.md"))? == PLAN,
        "changed CSV protocol"
    );
    Ok(())
}

pub(in crate::compare) fn archived(dir: &Path) -> Result<Vec<Row>> {
    check_plan()?;
    let path = dir.join(FILE);
    let local = (dir != Path::new(RESULTS)).then_some(dir);
    if local.is_none() {
        ensure!(
            digest(&path)? == AUDITED,
            "changed published CSV comparison"
        );
    }
    let study: Archive = serde_json::from_value(read_json(&path)?)?;
    let control = Path::new(RESULTS).join(super::FILE);
    ensure!(
        digest(&control)? == super::AUDITED,
        "changed reference reports"
    );
    let expected: Run = serde_json::from_value(read_json(&control)?)?;
    let reports = super::summaries(&study.reports, local, PLAN)?;
    for (a, b) in study.reports.workloads.iter().zip(&expected.workloads) {
        let w = &a.overall;
        ensure!(
            w.matches_reports(&b.overall),
            "different model or scores for {}",
            w.name
        );
        if w.name == "Reviews" {
            let meta = a.text.as_ref().context("missing text input")?;
            ensure!(
                meta["input"]["sha256"] == w.input_sha256
                    && meta["input"]["rows"] == w.rows
                    && meta["content_sha256"] == w.content_sha256
                    && meta["active_entries"] == 81
                    && meta["empty_rows"] == 0
                    && meta["labels"] == serde_json::json!(["negative", "positive"])
            );
        } else {
            ensure!(a.text.is_none());
        }
    }
    ensure!(study.scans.len() == RECIPES.len(), "missing CSV scans");
    let mut rows = vec![];
    for (s, recipe) in study.scans.into_iter().zip(&RECIPES) {
        rows.push(summarize(s, recipe)?);
    }
    for (r, measured) in reports.into_iter().zip(study.reports.workloads) {
        for (task, pair, trials) in [
            ("Overall", r.overall, measured.overall.trials),
            ("Grouped", r.grouped, measured.grouped_trials),
        ] {
            rows.push(Row {
                name: r.name,
                task,
                rows: r.rows,
                pair,
                trials,
            });
        }
    }
    Ok(rows)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => {
            check_plan()?;
            measure(args)?
        }
    };
    let rows = archived(&dir)?;
    println!("Wall ms ↓ · rows/s ↑ · peak MiB ↓ · six measured pairs");
    for r in &rows {
        let p = &r.pair;
        let before = &p.previous;
        let after = &p.current;
        let rate = |ms: f64| r.rows as f64 * 1000. / ms;
        let delta = p
            .paired_peak_mib
            .map_or_else(|| "—".into(), |x| format!("{x:+.3}"));
        println!(
            "{} · {} · {:.3} → {:.3} ms ({:+.3}, {}/6 faster) · {:.0} → {:.0} rows/s · {} → {} MiB ({delta}){}",
            r.name,
            r.task,
            before.wall_ms,
            after.wall_ms,
            p.paired_wall_ms,
            p.wall_faster,
            rate(before.wall_ms),
            rate(after.wall_ms),
            trials::format_mib(before.peak_mib),
            trials::format_mib(after.peak_mib),
            if r.flagged() { " · investigate" } else { "" }
        );
        if r.task == "Scan" {
            println!(
                "  Scan ↓ {:.3} → {:.3} ms ({:+.3}, {}/6 faster)",
                before.operation_ms, after.operation_ms, p.paired_ms, p.faster
            );
        }
    }
    let primary = &rows
        .iter()
        .find(|r| r.primary())
        .context("missing primary comparison")?
        .pair;
    println!(
        "Bank × 127 overall · speed criterion passed: {} · {} flagged workloads",
        primary.paired_wall_ms < 0. && primary.wall_faster >= 4,
        rows.iter().filter(|r| r.flagged()).count()
    );
    Ok(())
}
