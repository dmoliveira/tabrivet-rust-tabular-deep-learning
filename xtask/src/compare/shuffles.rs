//! Compare different shuffle requests, or two rankers on the same requests.
//! The validation playbook supplies the models and Rust API outputs.
mod queries;

use super::{
    digest, invoke, read_json as json, save,
    trials::{self, Trial},
    valid_hash,
};
use crate::replay::timed;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fmt::Write,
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
    /// Compare identical ranking requests with a previous grouped-shuffle CLI.
    #[arg(long, requires = "playbook", conflicts_with = "previous")]
    rank_control: Option<PathBuf>,
    /// Compare query reuse with an earlier CLI at one and four scoring threads.
    #[arg(long, requires = "playbook", conflicts_with_all = ["previous", "rank_control"])]
    query_control: Option<PathBuf>,
    /// Repeat just Microsoft Web in reverse order, including the thread settings.
    #[arg(long, requires = "query_control")]
    web_repeat: bool,
    /// Check the published studies offline.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-shuffles.json";
const REPEAT: &str = "native-shuffles-repeat.json";
const RANK_FILE: &str = "native-shuffles-rank.json";
const RANK_REPEAT: &str = "native-shuffles-rank-repeat.json";
const DRAWS: usize = 10;

#[derive(Clone, Copy)]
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

const RANKS: [Task; 3] = [
    TASKS[1],
    TASKS[2],
    Task {
        dataset: "msweb",
        recipe: "ranking",
        rows: 989_271,
        inputs: &[
            "log_visitors",
            "seen_count",
            "text",
            "cosine",
            "mean_confidence",
            "max_confidence",
            "log_lift",
            "log_shared",
        ],
        groups: &["text", "cosine", "text,cosine"],
    },
];

#[derive(Clone, Copy, PartialEq)]
enum Comparison {
    Workloads,
    Rankers,
    Queries,
    WebRepeat,
}

impl Comparison {
    fn tasks(self) -> &'static [Task] {
        match self {
            Self::Workloads => &TASKS,
            Self::Rankers => &RANKS,
            Self::Queries => &queries::TASKS,
            Self::WebRepeat => &RANKS[2..],
        }
    }

    fn schedule(self, previous: bool) -> Vec<(usize, &'static str)> {
        match self {
            Self::Workloads => trials::schedule(if previous {
                &["all", "focused", "previous"]
            } else {
                &["all", "focused"]
            })
            .collect(),
            // Warm up each distinct request and alternate the order within
            // each pair, so the amount of work is fixed on both sides.
            Self::Rankers | Self::Queries => {
                let mut runs: Vec<_> = trials::schedule(&["previous_all", "all"])
                    .chain(trials::schedule(&["previous_focused", "focused"]))
                    .collect();
                if self == Self::Queries {
                    runs.extend(trials::schedule(&["previous_context", "context"]));
                }
                runs
            }
            Self::WebRepeat => trials::schedule(&["context", "previous_context"])
                .chain(trials::schedule(&["focused", "previous_focused"]))
                .chain(trials::schedule(&["all", "previous_all"]))
                .collect(),
        }
    }
}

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
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<Value>,
    trials: Vec<Trial>,
}

#[derive(Deserialize, Serialize)]
pub(super) struct Group {
    pub features: Vec<String>,
    pub loss_increase: f64,
    stddev: f64,
    pub per_shuffle: [f64; DRAWS],
}

#[derive(Deserialize, Serialize)]
pub(super) struct Focus {
    pub baseline: Value,
    pub groups: Vec<Group>,
}

impl Task {
    fn measure(
        &self,
        root: &Path,
        bin: &Path,
        previous: Option<&Path>,
        comparison: Comparison,
        threads: usize,
    ) -> Result<Case> {
        let dir = root.join(self.dataset).join(self.recipe);
        let csv = if matches!(self.dataset, "retail" | "msweb" | "wide") {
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
        ensure!(
            state["progress"]["inputs"]["validation"]["sha256"] == validation
                && state["progress"]["settings"]["seed"] == 42,
            "expected seed-42 validation data for {}",
            self.dataset
        );
        let baseline = &state["progress"]["best"]["metrics"];
        // The generated wide fixture has no playbook. In that case the
        // excluded first run of the control supplies the reference report.
        let mut focused = if self.dataset == "wide" {
            None
        } else {
            let report = json(&dir.join("shuffles.json"))?;
            ensure!(
                json(&dir.join("runtime.json"))?["split"] == "validation.csv"
                    && report["baseline"] == *baseline
                    && report["baseline"] == json(&dir.join("scores.json"))?,
                "expected validation playbook outputs for {}",
                self.dataset
            );
            Some(report)
        };
        let mut all = None;
        let mut context = None;
        let mut trials = Vec::new();
        for (round, mode) in comparison.schedule(previous.is_some()) {
            let worker = if mode.starts_with("previous") {
                previous.context("missing control")?
            } else {
                bin
            };
            let mut cmd = Command::new(worker);
            cmd.arg("importance").arg(&model).arg(&csv).args([
                "--batch-size",
                "128",
                "--threads",
                &threads.to_string(),
                "--seed",
                "42",
                "--permutations",
                "10",
            ]);
            let expected = if mode.ends_with("context") {
                cmd.args(["--shuffle-group", self.context()]);
                &mut context
            } else if mode.ends_with("focused") {
                for &spec in self.groups {
                    cmd.args(["--shuffle-group", spec]);
                }
                &mut focused
            } else {
                &mut all
            };
            let job = timed(&cmd, None, 0)?;
            let report = &job["result"];
            ensure!(
                report["baseline"] == *baseline
                    && report == expected.get_or_insert_with(|| report.clone()),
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
            focused: focused.context("missing grouped report")?,
            context,
            trials,
        })
    }
}

impl Case {
    fn same_reports(&self, other: &Self) -> Result<()> {
        ensure!(
            self.dataset == other.dataset
                && self.content_sha256 == other.content_sha256
                && self.validation_sha256 == other.validation_sha256
                && self.all == other.all
                && self.focused == other.focused,
            "different models, inputs or results for {}",
            self.dataset
        );
        Ok(())
    }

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
        if matches!(self.dataset.as_str(), "retail" | "msweb" | "wide") {
            let (groups, skipped) = match self.dataset.as_str() {
                "retail" => (2920, 1759),
                "wide" => (3000, 273),
                _ => (3398, 0),
            };
            ensure!(
                valid_hash(&self.validation_sha256)
                    && base["groups"] == groups
                    && base["skipped_zero_gain"] == skipped,
                "wrong validation queries"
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
        for effect in singles {
            if matches!(
                effect["feature"].as_str(),
                Some("distinct_items" | "seen_count" | "context_num" | "context_cat")
            ) {
                ensure!(
                    effect["loss_increase"] == 0. && effect["stddev"] == 0.,
                    "query-constant input changed the scores"
                );
            }
        }
        focus.check(task.recipe == "ranking", task.groups)?;
        for group in &focus.groups {
            if group.features.len() == 1 {
                let single = singles
                    .iter()
                    .find(|s| s["feature"] == group.features[0])
                    .context("missing matching effect")?;
                ensure!(
                    single["loss_increase"] == group.loss_increase
                        && single["stddev"] == group.stddev,
                    "unpaired single input {}",
                    group.features[0]
                );
            }
        }
        Ok(focus)
    }
}

impl Focus {
    pub(super) fn check(&self, ranking: bool, groups: &[&str]) -> Result<()> {
        ensure!(
            self.groups.len() == groups.len()
                && self
                    .groups
                    .windows(2)
                    .all(|p| p[0].loss_increase >= p[1].loss_increase),
            "unsorted shuffle groups"
        );
        let score = self.baseline[if ranking { "ndcg_at_10" } else { "rmse" }]
            .as_f64()
            .context("missing baseline score")?;
        let valid = |v: f64| v.is_finite() && v >= 0. && (!ranking || v <= 1.);
        ensure!(valid(score), "invalid baseline score");
        for &name in groups {
            let group = self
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
            if name == "price,doors,boot" {
                ensure!(
                    values == [0.; DRAWS],
                    "query-defining inputs changed within a query"
                );
            }
        }
        Ok(())
    }
}

const HEAD: &str =
    "| Data | Inputs tested | Wall ms ↓ | Peak MiB ↓ |\n| --- | --- | ---: | ---: |\n";
const RANK_HEAD: &str = "| Data | Inputs tested | Full ms ↓ | Reuse ms ↓ | Paired Δ ms | Faster | Peak MiB ↓ · full → reuse |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n";

impl Study {
    fn summary(&self, comparison: Comparison) -> Result<(Vec<Focus>, String)> {
        let ranking = comparison != Comparison::Workloads;
        let mut table = String::from(match comparison {
            Comparison::Workloads => HEAD,
            Comparison::Rankers => RANK_HEAD,
            Comparison::Queries | Comparison::WebRepeat => queries::HEAD,
        });
        let mut examples = Vec::new();
        let previous = self.previous_sha256.is_some();
        ensure!(
            self.cases.len() == comparison.tasks().len()
                && (!ranking || previous)
                && valid_hash(&self.worker_sha256)
                && self
                    .previous_sha256
                    .as_deref()
                    .is_none_or(|h| valid_hash(h) && h != self.worker_sha256),
            "invalid shuffle workers or missing dataset"
        );
        for (case, task) in self.cases.iter().zip(comparison.tasks()) {
            examples.push(case.check(task).with_context(|| task.dataset)?);
            trials::check(&case.trials, comparison.schedule(previous)).context(task.dataset)?;
            if matches!(comparison, Comparison::Queries | Comparison::WebRepeat) {
                case.check_context(task)?;
            } else {
                ensure!(case.context.is_none(), "unexpected context report");
            }
            for mode in ["previous", "all", "focused", "context"] {
                let Some((wall, peak)) = trials::medians(&case.trials, mode) else {
                    continue;
                };
                let label = match mode {
                    "previous" => format!("{} singles · previous CLI", task.inputs.len()),
                    "all" => format!("{} singles", task.inputs.len()),
                    "context" => "Context only".into(),
                    _ => format!("{} groups", task.groups.len()),
                };
                if ranking {
                    let control = format!("previous_{mode}");
                    let (before, ram) = trials::medians(&case.trials, &control)
                        .context("missing ranking control")?;
                    let (change, faster) = trials::paired_ms(&case.trials, &control, mode)?;
                    writeln!(
                        table,
                        "| {} | {label} | {before:.3} | {wall:.3} | {change:+.3} | {faster}/6 | {ram} → {peak} |",
                        task.dataset
                    )?;
                } else {
                    writeln!(table, "| {} | {label} | {wall:.3} | {peak} |", task.dataset)?;
                }
            }
        }
        Ok((examples, table))
    }
}

pub(super) struct Published {
    pub examples: Vec<Focus>,
    pub workloads: String,
    pub ranking: String,
    pub queries: queries::Published,
    // [all or focused][dataset][session] · percent of the matched control.
    pub time_percent: [[[f64; 2]; 3]; 2],
}

pub(super) fn published(dir: &Path) -> Result<Published> {
    let read = |file| -> Result<Study> { Ok(serde_json::from_value(json(&dir.join(file))?)?) };
    let first = read(FILE)?;
    let second = read(REPEAT)?;
    let (mut examples, a) = first.summary(Comparison::Workloads)?;
    let (_, b) = second.summary(Comparison::Workloads)?;
    // Require the original control binary for these published sessions.
    // A local playbook on another CPU may produce different trained weights.
    ensure!(
        first.previous_sha256.as_deref()
            == Some("6e61b73dfbf3b6076d35f9198c7fb491d787f6efdd24696f1b7af8153ffb34ec")
            && second.previous_sha256.is_none()
            && first.worker_sha256
                == "9f58b8738464583b2ce31a1a2a60282eab03de7eeb4db657c5be1b6a60ce5f0d"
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
        x.same_reports(y)?;
    }
    let mut ranking = String::new();
    let mut time_percent = [[[0.; 2]; 3]; 2];
    let ranks = [read(RANK_FILE)?, read(RANK_REPEAT)?];
    let web = json(&dir.join("native-msweb-c91c05c.json"))?;
    for (i, study) in ranks.iter().enumerate() {
        let (mut results, table) = study.summary(Comparison::Rankers)?;
        if i > 0 {
            ranking.push('\n');
        }
        write!(ranking, "**Session {}**\n\n{table}", i + 1)?;
        ensure!(
            study.previous_sha256.as_ref() == Some(&first.worker_sha256)
                && study.worker_sha256
                    == "4a672dc9b827a532bf2ea3f5eae8e64c7ee81c20d0868b424c58c6eadde027e8",
            "wrong rank-shuffle workers"
        );
        let site = &study.cases[2];
        ensure!(
            site.content_sha256 == web["content_sha256"]
                && site.validation_sha256 == web["validation"]["sha256"]
                && site.focused["baseline"] == web["refits"][0]["result"]["best"]["metrics"],
            "wrong Microsoft Web model, split or score"
        );
        for (j, case) in study.cases.iter().enumerate() {
            if i == 0 && j < 2 {
                case.same_reports(&first.cases[j + 1])?;
            } else if i == 1 {
                case.same_reports(&ranks[0].cases[j])?;
            }
            for (k, mode) in ["all", "focused"].iter().enumerate() {
                let wall = |name| trials::medians(&case.trials, name).context("missing time");
                time_percent[k][j][i] = 100. * wall(mode)?.0 / wall(&format!("previous_{mode}"))?.0;
            }
        }
        if i == 0 {
            examples.push(results.pop().context("missing Web example")?);
        }
    }
    Ok(Published {
        examples,
        workloads: format!("**Session 1 · with historical control**\n\n{a}\n**Session 2**\n\n{b}"),
        ranking,
        queries: queries::published(dir, &ranks[0])?,
        time_percent,
    })
}

pub fn run(args: Args) -> Result<()> {
    if args.archive {
        let study = published(Path::new("benchmarks/results"))?;
        println!(
            "{}\n{}\n{}\nVerified all six shuffle studies.",
            study.workloads, study.ranking, study.queries.table
        );
        return Ok(());
    }
    let root = args.playbook.context("missing playbook")?;
    let bin = crate::build("tabrivet", true)?;
    if let Some(control) = args.query_control {
        return queries::run(&root, &bin, &control, args.web_repeat);
    }
    let (comparison, previous, filename) = if let Some(control) = args.rank_control.as_deref() {
        (Comparison::Rankers, Some(control), RANK_FILE)
    } else {
        (Comparison::Workloads, args.previous.as_deref(), FILE)
    };
    let out = crate::output_dir("shuffles.")?;
    let mut study = Study {
        worker_sha256: digest(&bin)?,
        previous_sha256: previous.map(digest).transpose()?,
        cases: Vec::new(),
    };
    ensure!(
        study.previous_sha256.as_ref() != Some(&study.worker_sha256),
        "expected a different control build"
    );
    for task in comparison.tasks() {
        let case = task.measure(&root, &bin, previous, comparison, 1)?;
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
    let (_, table) = study.summary(comparison)?;
    save(&out.join(filename), &serde_json::to_value(&study)?)?;
    println!("{table}\nVerified {}", out.display());
    Ok(())
}
