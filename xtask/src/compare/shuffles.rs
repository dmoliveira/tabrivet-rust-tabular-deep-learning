//! Compare one-input permutations with a focused list of joint and singleton
//! shuffles. The validation playbook supplies the models and Rust API outputs.
use super::{
    digest, invoke, save,
    trials::{self, Trial},
    valid_hash,
};
use crate::replay::timed;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fmt::Write,
    fs::File,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(clap::Args)]
pub struct Args {
    /// Output folder from a complete validation run of `cargo playbook`.
    #[arg(required_unless_present = "archive", conflicts_with = "archive")]
    playbook: Option<PathBuf>,
    /// Also run all individual inputs on an older release CLI.
    #[arg(long, requires = "playbook")]
    previous: Option<PathBuf>,
    /// Check the two published studies offline.
    #[arg(long)]
    archive: bool,
}

const MODES: [&str; 3] = ["all", "focused", "previous"];
const FILE: &str = "native-shuffles.json";
const REPEAT: &str = "native-shuffles-repeat.json";
const DRAWS: usize = 10;

struct Task {
    dataset: &'static str,
    recipe: &'static str,
    rows: usize,
    inputs: &'static [&'static str],
    groups: &'static [&'static str],
}

const TASKS: [Task; 3] = [
    Task {
        dataset: "mpg",
        recipe: "regression",
        rows: 58,
        inputs: &[
            "weight",
            "horsepower",
            "cylinders",
            "displacement",
            "acceleration",
            "year",
            "origin",
        ],
        groups: &["weight", "horsepower", "weight,horsepower"],
    },
    Task {
        dataset: "cars",
        recipe: "ranking",
        rows: 288,
        inputs: &["price", "maintenance", "doors", "seats", "boot", "safety"],
        groups: &["seats", "safety", "seats,safety", "price,doors,boot"],
    },
    Task {
        dataset: "retail",
        recipe: "ranking",
        rows: 373_760,
        inputs: &[
            "buyers",
            "recent_buyers",
            "days",
            "distinct_items",
            "similarity",
            "co_purchase",
        ],
        groups: &["similarity", "co_purchase", "similarity,co_purchase"],
    },
];

#[derive(Serialize, Deserialize)]
struct Study {
    worker_sha256: String,
    previous_sha256: Option<String>,
    cases: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
struct Case {
    dataset: String,
    content_sha256: String,
    validation_sha256: String,
    all: Value,
    focused: Value,
    trials: Vec<Trial>,
}

#[derive(Deserialize, Serialize)]
pub(super) struct Group {
    pub features: Vec<String>,
    pub loss_increase: f64,
    stddev: f64,
    per_shuffle: [f64; DRAWS],
}

#[derive(Deserialize, Serialize)]
pub(super) struct Focus {
    pub baseline: Value,
    pub groups: Vec<Group>,
}

fn json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_reader(
        File::open(path).with_context(|| path.display().to_string())?,
    )?)
}

impl Task {
    fn measure(&self, root: &Path, bin: &Path, previous: Option<&Path>) -> Result<Case> {
        let dir = root.join(self.dataset).join(self.recipe);
        let csv = if self.dataset == "retail" {
            root
        } else {
            Path::new("examples")
        }
        .join(self.dataset)
        .join("validation.csv");
        let model = dir.join("best.safetensors");
        let inspect = |path: &Path| invoke(Command::new(bin).arg("inspect").arg(path));
        let id = inspect(&model)?["content_sha256"]
            .as_str()
            .context("model digest")?
            .to_owned();
        let state = inspect(&dir.join("latest.safetensors"))?;
        let validation = digest(&csv)?;
        let focused = json(&dir.join("shuffles.json"))?;
        ensure!(
            json(&dir.join("runtime.json"))?["split"] == "validation.csv"
                && state["progress"]["inputs"]["validation"]["sha256"] == validation
                && state["progress"]["best"]["metrics"] == focused["baseline"]
                && state["progress"]["settings"]["seed"] == 42
                && focused["baseline"] == json(&dir.join("scores.json"))?,
            "expected seed-42 validation playbook outputs for {}",
            self.dataset
        );
        let mut all = None;
        let mut trials = Vec::new();
        for (round, mode) in trials::schedule(MODES, previous.is_some()) {
            let worker = if mode == "previous" {
                previous.context("missing control")?
            } else {
                bin
            };
            let mut cmd = Command::new(worker);
            cmd.arg("importance").arg(&model).arg(&csv).args([
                "--batch-size",
                "128",
                "--threads",
                "1",
                "--seed",
                "42",
                "--permutations",
                "10",
            ]);
            if mode == "focused" {
                for spec in self.groups {
                    cmd.args(["--shuffle-group", spec]);
                }
            }
            let job = timed(&cmd, None, 0)?;
            let report = &job["result"];
            let expected = if mode == "focused" {
                &focused
            } else {
                all.get_or_insert_with(|| report.clone())
            };
            ensure!(
                report == expected,
                "{} {mode} round {round} changed the report",
                self.dataset
            );
            if round > 0 {
                trials.push(Trial::new(round, mode, &job)?);
            }
        }
        ensure!(
            inspect(&model)?["content_sha256"] == id && digest(&csv)? == validation,
            "inputs changed while measuring {}",
            self.dataset
        );
        Ok(Case {
            dataset: self.dataset.into(),
            content_sha256: id,
            validation_sha256: validation,
            all: all.context("missing single-input report")?,
            focused,
            trials,
        })
    }
}

impl Case {
    fn check(&self, task: &Task) -> Result<Focus> {
        let focus: Focus = serde_json::from_value(self.focused.clone())?;
        let base = &focus.baseline;
        ensure!(
            self.dataset == task.dataset
                && valid_hash(&self.content_sha256)
                && self.all["baseline"] == *base
                && base["rows"] == task.rows
                && base["kind"] == task.recipe
                && focus.groups.len() == task.groups.len(),
            "wrong task or baseline"
        );
        for report in [&self.all, &self.focused] {
            ensure!(
                report["repeats"] == DRAWS
                    && report["seed"] == 42
                    && report["rows_seen"] == task.rows,
                "wrong shuffle settings"
            );
        }
        if self.dataset == "retail" {
            ensure!(
                valid_hash(&self.validation_sha256)
                    && base["groups"] == 2920
                    && base["skipped_zero_gain"] == 1759,
                "wrong retail validation queries"
            );
        } else {
            let csv = Path::new("examples")
                .join(&self.dataset)
                .join("validation.csv");
            ensure!(
                self.validation_sha256 == digest(&csv)?,
                "wrong validation split"
            );
            if self.dataset == "cars" {
                ensure!(
                    base["groups"] == 8 && base["skipped_zero_gain"] == 0,
                    "wrong ranking queries"
                );
            }
        }
        let singles = self.all["features"]
            .as_array()
            .context("missing single-input effects")?;
        ensure!(
            singles.len() == task.inputs.len()
                && task.inputs.iter().all(|&name| {
                    singles.iter().any(|s| {
                        s["feature"] == name
                            && s["loss_increase"].is_number()
                            && s["stddev"].as_f64().is_some_and(|x| x >= 0.)
                    })
                }),
            "incomplete single-input report"
        );
        ensure!(
            focus
                .groups
                .windows(2)
                .all(|p| p[0].loss_increase >= p[1].loss_increase),
            "unsorted shuffle groups"
        );
        let ranking = task.recipe == "ranking";
        let score = base[if ranking { "ndcg_at_10" } else { "rmse" }]
            .as_f64()
            .context("missing baseline score")?;
        let valid = |v: f64| v.is_finite() && v >= 0. && (!ranking || v <= 1.);
        ensure!(valid(score), "invalid baseline score");
        for &name in task.groups {
            let group = focus
                .groups
                .iter()
                .find(|g| g.features.iter().map(String::as_str).eq(name.split(',')))
                .with_context(|| format!("missing {name}"))?;
            let values = group.per_shuffle;
            ensure!(
                values
                    .iter()
                    .all(|d| valid(if ranking { score - d } else { score + d })),
                "invalid shuffled score: {name}"
            );
            let mean = values.iter().sum::<f64>() / DRAWS as f64;
            let sd = (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / DRAWS as f64).sqrt();
            ensure!(
                (group.loss_increase - mean).abs() < 1e-12 && (group.stddev - sd).abs() < 1e-12,
                "incorrect mean or deviation: {name}"
            );
            if group.features.len() == 1 {
                let single = singles
                    .iter()
                    .find(|s| s["feature"] == name)
                    .context("missing matching effect")?;
                ensure!(
                    single["loss_increase"] == group.loss_increase
                        && single["stddev"] == group.stddev,
                    "unpaired single input {name}"
                );
            }
            if name == "price,doors,boot" {
                ensure!(
                    values == [0.; DRAWS],
                    "query-defining inputs changed within a query"
                );
            }
        }
        Ok(focus)
    }
}

const HEAD: &str =
    "| Data | Inputs tested | Wall ms ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: |\n";

impl Study {
    fn summary(&self) -> Result<(Vec<Focus>, String)> {
        let mut table = String::from(HEAD);
        let mut examples = Vec::new();
        let previous = self.previous_sha256.is_some();
        ensure!(
            self.cases.len() == TASKS.len()
                && valid_hash(&self.worker_sha256)
                && self
                    .previous_sha256
                    .as_deref()
                    .is_none_or(|h| valid_hash(h) && h != self.worker_sha256),
            "invalid shuffle workers or missing dataset"
        );
        for (case, task) in self.cases.iter().zip(&TASKS) {
            examples.push(case.check(task).with_context(|| task.dataset)?);
            trials::check(&case.trials, MODES, previous).context(task.dataset)?;
            for mode in ["previous", "all", "focused"] {
                let Some((wall, peak)) = trials::medians(&case.trials, mode) else {
                    continue;
                };
                let label = match mode {
                    "previous" => format!("{} singles · previous CLI", task.inputs.len()),
                    "all" => format!("{} singles", task.inputs.len()),
                    _ => format!("{} groups", task.groups.len()),
                };
                writeln!(table, "| {} | {label} | {wall:.3} | {peak} |", task.dataset)?;
            }
        }
        Ok((examples, table))
    }
}

pub(super) fn published(dir: &Path) -> Result<(Vec<Focus>, String)> {
    let read = |file| -> Result<Study> { Ok(serde_json::from_value(json(&dir.join(file))?)?) };
    let first = read(FILE)?;
    let second = read(REPEAT)?;
    let (examples, a) = first.summary()?;
    let (_, b) = second.summary()?;
    // Require the original control binary for these published sessions.
    // A local playbook on another CPU may produce different trained weights.
    ensure!(
        first.previous_sha256.as_deref()
            == Some("6e61b73dfbf3b6076d35f9198c7fb491d787f6efdd24696f1b7af8153ffb34ec")
            && second.previous_sha256.is_none()
            && first.worker_sha256 == second.worker_sha256,
        "unexpected control or repeat worker"
    );
    let retail = json(&dir.join("native-retail-604eb12.json"))?;
    let ranker = &first.cases[2];
    ensure!(
        retail["training"]["inputs"]["validation"]["sha256"] == ranker.validation_sha256
            && retail["content_sha256"] == ranker.content_sha256
            && retail["validation"]["ranknet"] == ranker.focused["baseline"],
        "wrong published retail ranker, input or baseline"
    );
    for (x, y) in first.cases.iter().zip(&second.cases) {
        ensure!(
            x.content_sha256 == y.content_sha256
                && x.validation_sha256 == y.validation_sha256
                && x.all == y.all
                && x.focused == y.focused,
            "mismatched repeat for {}",
            x.dataset
        );
    }
    Ok((
        examples,
        format!("**Session 1 · with historical control**\n\n{a}\n**Session 2**\n\n{b}"),
    ))
}

pub fn run(args: Args) -> Result<()> {
    if args.archive {
        let (_, table) = published(Path::new("benchmarks/results"))?;
        println!("{table}\nVerified both shuffle studies.");
        return Ok(());
    }
    let root = args.playbook.context("missing playbook")?;
    let bin = crate::build("tabrivet", true)?;
    let previous = args.previous.as_deref();
    let out = crate::output_dir("shuffles.")?;
    let mut study = Study {
        worker_sha256: digest(&bin)?,
        previous_sha256: previous.map(digest).transpose()?,
        cases: Vec::new(),
    };
    for task in &TASKS {
        let case = task.measure(&root, &bin, previous)?;
        case.check(task)?;
        println!(
            "{} · {} validation rows · {} timed processes",
            task.dataset,
            task.rows,
            case.trials.len()
        );
        study.cases.push(case);
    }
    ensure!(
        study.worker_sha256 == digest(&bin)?
            && study.previous_sha256 == previous.map(digest).transpose()?,
        "worker changed during measurement"
    );
    let (_, table) = study.summary()?;
    save(&out.join(FILE), &serde_json::to_value(&study)?)?;
    println!("{table}\nVerified {}", out.display());
    Ok(())
}
