//! One process per fit, reference scan and evaluation. Run the exact recipes
//! a reader gets, with no hyperparameter search or test-based selection.
use super::{digest, invoke, read_json, save, valid_hash};
use crate::{build, output_dir, ram_mib, replay::timed};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(clap::Args)]
pub struct Args {
    /// Folder under examples/, e.g. energy, cars or retail.
    #[arg(long)]
    only: Option<String>,
    /// Add hourly Bike Sharing from data/bike (prepare with `cargo xtask bike`).
    #[arg(long, conflicts_with_all = ["only", "archive"])]
    hourly: bool,
    /// After fitting, also profile and score the labeled test CSV.
    #[arg(long, conflicts_with = "archive")]
    include_test: bool,
    /// Check and print the published report offline, including held-out scores.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-atlas.json";
const AUDITED: &str = "a4f9d110f3f89f9f54373566dcfab76d86dcc095e8b392cb8c286a5bd4801813";

// Alternate objectives share a dataset section, never a metric scale.
const DATASETS: &[(&str, &[&str])] = &[
    ("iris", &["multiclass.toml", "binary.toml"]),
    ("wine", &["classifier.yaml"]),
    ("digits", &["classifier.yaml"]),
    ("letters", &["classifier.yaml"]),
    ("motion", &["classifier.yaml"]),
    ("spam", &["classifier.yaml"]),
    ("bank", &["classifier.yaml"]),
    ("banknote", &["classifier.yaml"]),
    ("maintenance", &["classifier.yaml"]),
    ("msnbc", &["next.yaml"]),
    ("energy", &["forecast.yaml"]),
    ("airfoil", &["regression.yaml"]),
    ("mpg", &["regression.yaml", "quantile.yaml"]),
    ("abalone", &["regression.yaml", "lower.yaml", "upper.yaml"]),
    ("bikes", &["poisson.yaml"]),
    ("hourly-bike", &["seed-7.toml"]),
    ("cars", &["classifier.yaml", "ranking.yaml"]),
    ("restaurants", &["ranking.yaml"]),
    ("shelf", &["recommend.yaml"]),
    ("retail", &["ranking.yaml"]),
    ("msweb", &["ranking.yaml", "votes.yaml"]),
];

fn selected(
    only: Option<&str>,
    hourly: bool,
) -> impl Iterator<Item = (&'static str, &'static [&'static str])> {
    DATASETS
        .iter()
        .copied()
        .filter(move |&(name, _)| only.map_or(hourly || name != "hourly-bike", |id| name == id))
}

fn source(name: &str) -> Result<PathBuf> {
    if name == "hourly-bike" {
        crate::datasets::directory(None, "bike")
    } else {
        Ok(Path::new("examples").join(name))
    }
}

// Archives must verify without a network connection or any generated CSVs.
// Bind the latter to the compact input tables or the pinned hourly manifest.
fn input_hash(name: &str, file: &str) -> Result<String> {
    if name == "hourly-bike" {
        let path = format!("data/bike/{file}");
        return include_str!("../../../scripts/bike.sha256")
            .lines()
            .filter_map(|line| line.split_once("  "))
            .find_map(|(hash, p)| (p == path).then(|| hash.to_owned()))
            .context("unknown hourly file");
    }
    digest(&source(name)?.join(file))
}

pub(super) fn compact_inputs(name: &str, test: bool) -> Result<BTreeMap<String, String>> {
    let files: &[&str] = match name {
        "msweb" => &[
            "areas.csv",
            "reference.csv",
            "train.csv",
            "validation.csv",
            "test.csv",
        ],
        "retail" => &["catalog.csv", "events.csv"],
        _ => &[],
    };
    files
        .iter()
        .copied()
        .filter(|&f| test || f != "test.csv")
        .map(|f| Ok((f.to_owned(), input_hash(name, f)?)))
        .collect()
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Timing {
    pub wall_seconds: f64,
    // Explicit null means an unavailable counter. A missing or misspelled
    // field would silently remove a peak from every downstream comparison.
    #[serde(deserialize_with = "Option::deserialize")]
    pub peak_rss_bytes: Option<u64>,
}

impl Timing {
    pub(super) fn check(&self) -> Result<()> {
        ensure!(
            std::time::Duration::try_from_secs_f64(self.wall_seconds).is_ok()
                && self.wall_seconds > 0.
                && self.peak_rss_bytes != Some(0)
        );
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Evaluation {
    pub profile: Value,
    pub reference: Value,
    pub metrics: Value,
    pub scan: Timing,
    pub evaluate: Timing,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Fit {
    pub dataset: String,
    pub recipe: String,
    recipe_sha256: String,
    compact_sha256: BTreeMap<String, String>,
    pub content_sha256: String,
    pub schema: Value,
    pub model: Value,
    pub settings: Value,
    pub channels: u64,
    pub best_epoch: u64,
    pub completed_epochs: u64,
    pub fit_seconds: f64,
    pub train: Value,
    pub training: Timing,
    pub validation: Evaluation,
    pub test: Option<Evaluation>,
}

#[derive(Serialize, Deserialize)]
struct Atlas {
    cli_sha256: String,
    playbook_sha256: Option<String>,
    only: Option<String>,
    hourly: bool,
    include_test: bool,
    fits: Vec<Fit>,
}

impl Fit {
    /// JSON field, display name, direction.
    pub fn metric(&self) -> Result<(&'static str, &'static str, bool)> {
        Ok(match self.schema["task"].as_str() {
            Some("regression") if self.dataset == "airfoil" => ("rmse", "RMSE (dB) ↓", false),
            Some("regression") => ("rmse", "RMSE ↓", false),
            Some("poisson") => ("mean_deviance", "Poisson deviance ↓", false),
            Some("quantile") => ("pinball", "Pinball loss ↓", false),
            Some("binary" | "multiclass") => ("log_loss", "Log loss ↓", false),
            Some("ranking") => ("ndcg_at_10", "NDCG@10 ↑", true),
            _ => anyhow::bail!("unknown task"),
        })
    }

    fn check_split(&self, split: &str, profile: &Value) -> Result<()> {
        let data = &profile["data"];
        let target = &profile["target"];
        let rows = data["rows"].as_u64().context("missing row count")?;
        let sha = data["sha256"]
            .as_str()
            .context("missing split fingerprint")?;
        ensure!(
            rows > 0
                && valid_hash(sha)
                && target["task"] == self.schema["task"]
                && target["name"] == self.schema["target"]
                && profile["missing_inputs"]
                    .as_u64()
                    .is_some_and(|n| n <= rows * self.channels)
        );
        if self.compact_sha256.is_empty() {
            ensure!(
                sha == input_hash(&self.dataset, &format!("{split}.csv"))?,
                "stale {split} CSV"
            );
        }
        if let Some(counts) = target["counts"].as_array() {
            let classes = if self.schema["task"] == "ranking" {
                32
            } else {
                self.schema["classes"].as_u64().unwrap_or(2)
            };
            ensure!(
                counts.len() as u64 == classes
                    && counts.iter().filter_map(Value::as_u64).sum::<u64>() == rows
            );
        } else {
            let stats = &target["numeric"];
            ensure!(
                stats["observed"] == rows
                    && stats["missing"] == 0
                    && stats["std"].as_f64().is_some_and(|s| s >= 0.)
            );
        }
        if self.schema["task"] == "ranking" {
            let q = &profile["queries"];
            let n = data["groups"].as_u64().context("missing queries")?;
            let min = q["min_rows"].as_u64().context("missing minimum")?;
            let max = q["max_rows"].as_u64().context("missing maximum")?;
            let skipped = q["skipped_zero_gain"]
                .as_u64()
                .context("missing zero-gain count")?;
            ensure!(
                skipped < n
                    && q["evaluated"] == n - skipped
                    && min > 0
                    && min * n <= rows
                    && rows <= max * n
            );
        }
        Ok(())
    }

    fn check(&self, name: &str, file: &str, test: bool) -> Result<()> {
        ensure!(
            self.dataset == name
                && self.recipe == file
                && self.recipe_sha256 == input_hash(name, file)?
                && self.compact_sha256 == compact_inputs(name, test)?
                && valid_hash(&self.content_sha256)
                && self.test.is_some() == test
                && self.channels > 0
                && self.best_epoch > 0
                && self.best_epoch <= self.completed_epochs
                && self.settings["epochs"]
                    .as_u64()
                    .is_some_and(|n| n >= self.completed_epochs)
                && self.fit_seconds > 0.
                && self.fit_seconds <= self.training.wall_seconds
        );
        self.training.check()?;
        self.check_split("train", &self.train)?;
        let (key, _, higher) = self.metric()?;
        for (split, e) in std::iter::once(("validation", &self.validation))
            .chain(self.test.iter().map(|e| ("test", e)))
        {
            self.check_split(split, &e.profile)?;
            e.scan.check()?;
            e.evaluate.check()?;
            let data = &e.profile["data"];
            ensure!(
                e.metrics["rows"] == data["rows"] && data["sha256"] != self.train["data"]["sha256"]
            );
            if split == "test" {
                ensure!(data["sha256"] != self.validation.profile["data"]["sha256"]);
            }
            if higher {
                ensure!(
                    e.metrics["groups"] == data["groups"]
                        && e.metrics["skipped_zero_gain"]
                            == e.profile["queries"]["skipped_zero_gain"]
                );
            }
            if key == "pinball" {
                ensure!(
                    self.schema["quantile"] == e.metrics["quantile"]
                        && e.reference["quantile"] == self.schema["quantile"]
                );
            }
            for score in [&e.reference[key], &e.metrics[key]] {
                ensure!(
                    score
                        .as_f64()
                        .is_some_and(|s| s.is_finite() && s >= 0. && (!higher || s <= 1.)),
                    "invalid {key}"
                );
            }
        }
        Ok(())
    }

    fn print(&self) -> Result<()> {
        let (key, metric, _) = self.metric()?;
        println!(
            "\n{}/{} · {} training rows · {} channels · epoch {}/{}",
            self.dataset,
            self.recipe,
            self.train["data"]["rows"],
            self.channels,
            self.best_epoch,
            self.completed_epochs
        );
        println!(
            "  Train · {:.3} s wall · {} peak RAM",
            self.training.wall_seconds,
            ram_mib(&json!(self.training.peak_rss_bytes))
        );
        for (name, e) in std::iter::once(("Validation", &self.validation))
            .chain(self.test.iter().map(|e| ("Test", e)))
        {
            println!(
                "  {name} · {} rows · {metric} reference {:.6} → network {:.6} · {:.2} ms wall · {} peak RAM",
                e.metrics["rows"],
                e.reference[key].as_f64().unwrap(),
                e.metrics[key].as_f64().unwrap(),
                e.evaluate.wall_seconds * 1000.,
                ram_mib(&json!(e.evaluate.peak_rss_bytes))
            );
            if let Some(total) = e.metrics["groups"].as_u64() {
                println!(
                    "    NDCG includes {}/{total} queries · {} skipped with no gain",
                    e.profile["queries"]["evaluated"], e.metrics["skipped_zero_gain"]
                );
            }
        }
        Ok(())
    }
}

pub(super) fn worker(command: &Command) -> Result<(Timing, Value)> {
    let mut report = timed(command, None, 0)?;
    let result = report
        .as_object_mut()
        .and_then(|m| m.remove("result"))
        .context("missing worker result")?;
    Ok((serde_json::from_value(report)?, result))
}

fn measure(
    cli: &Path,
    input: &Path,
    output: &Path,
    name: &str,
    file: &str,
    test: bool,
) -> Result<Fit> {
    let config = input.join(file);
    let run = output.join(name).join(file).with_extension("");
    let recipe_sha256 = digest(&config)?;
    let compact_sha256 = compact_inputs(name, test)?;
    let (training, fit) = worker(
        Command::new(cli)
            .arg("train")
            .arg(&config)
            .args(["--quiet", "--run"])
            .arg(&run),
    )?;
    let best = run.join("best.safetensors");
    let model = invoke(Command::new(cli).arg("inspect").arg(&best))?;
    let latest = invoke(
        Command::new(cli)
            .arg("inspect")
            .arg(run.join("latest.safetensors")),
    )?;
    let progress = &latest["progress"];
    let settings = &progress["settings"];
    let profile = &model["profile"];
    ensure!(
        fit["device"] == "cpu"
            && fit["rows_in_epoch"] == 0
            && model["progress"].is_null()
            && *profile == latest["profile"]
            && fit["inputs"] == progress["inputs"]
            && fit["best"] == progress["best"]
    );
    let batch = settings["batch_size"]
        .as_u64()
        .context("missing batch size")?;
    let channels = fit["buffers"]["batch_bytes"]
        .as_u64()
        .context("missing batch budget")?
        / (4 * batch)
        - 1;
    let mut train = Value::Null;
    let mut evaluate = |split: &str| -> Result<Evaluation> {
        let csv = input.join(format!("{split}.csv"));
        let (scan, mut report) = worker(
            Command::new(cli)
                .arg("baseline")
                .arg(&config)
                .arg("--compare")
                .arg(&csv),
        )?;
        if split == "validation" {
            ensure!(
                report["train"]["data"] == fit["inputs"]["train"]
                    && report["comparison"]["data"] == fit["inputs"]["validation"]
            );
            train = report["train"].take();
        } else {
            ensure!(train == report["train"], "training reference changed");
        }
        let (evaluate, metrics) = worker(
            Command::new(cli)
                .arg("evaluate")
                .arg(&best)
                .arg(&csv)
                .arg("--threads")
                .arg(settings["threads"].to_string())
                .arg("--batch-size")
                .arg(batch.to_string()),
        )?;
        ensure!(report["comparison"]["data"]["sha256"] == digest(&csv)?);
        Ok(Evaluation {
            scan,
            evaluate,
            metrics,
            profile: report["comparison"].take(),
            reference: report["reference"].take(),
        })
    };
    let validation = evaluate("validation")?;
    ensure!(
        validation.metrics == fit["best"]["metrics"],
        "saved model disagrees with validation"
    );
    let held = test.then(|| evaluate("test")).transpose()?;
    let fit = Fit {
        dataset: name.to_owned(),
        recipe: file.to_owned(),
        recipe_sha256,
        compact_sha256,
        schema: profile["schema"].clone(),
        model: profile["model"].clone(),
        channels,
        settings: settings.clone(),
        content_sha256: model["content_sha256"]
            .as_str()
            .context("missing model digest")?
            .to_owned(),
        best_epoch: fit["best"]["epoch"]
            .as_u64()
            .context("missing best epoch")?,
        completed_epochs: fit["completed_epochs"]
            .as_u64()
            .context("missing completed epochs")?,
        fit_seconds: fit["elapsed_seconds"]
            .as_f64()
            .context("missing fit time")?,
        train,
        training,
        validation,
        test: held,
    };
    fit.check(name, file, test)?;
    save(&run.join("atlas.json"), &serde_json::to_value(&fit)?)?;
    Ok(fit)
}

pub(super) fn prepare(playbook: &Path, name: &str, table: &Path, test: bool) -> Result<()> {
    let mut cmd = Command::new(playbook);
    cmd.args(["--only", name, "--prepare"]).arg(table);
    if name == "msweb" {
        cmd.arg("--peer-votes");
    }
    if test {
        cmd.arg("--test");
    }
    crate::run(&mut cmd)
}

fn collect(args: &Args) -> Result<PathBuf> {
    let datasets = || selected(args.only.as_deref(), args.hourly);
    if datasets().any(|(name, _)| name == "hourly-bike") {
        ensure!(
            source("hourly-bike")?.is_dir(),
            "run cargo xtask bike first"
        );
    }
    let cli = build("tabrivet", true)?;
    let playbook = datasets()
        .any(|(id, _)| matches!(id, "retail" | "msweb"))
        .then(|| build("playbook", true))
        .transpose()?;
    let mut atlas = Atlas {
        cli_sha256: digest(&cli)?,
        playbook_sha256: playbook.as_deref().map(digest).transpose()?,
        only: args.only.clone(),
        hourly: args.hourly,
        include_test: args.include_test,
        fits: vec![],
    };
    let dir = output_dir("atlas.")?;
    println!("Reports and model files: {}", dir.display());
    for (name, files) in datasets() {
        let input = if matches!(name, "retail" | "msweb") {
            let table = dir.join(format!("{name}-candidates"));
            prepare(
                playbook.as_deref().context("missing playbook")?,
                name,
                &table,
                args.include_test,
            )?;
            table
        } else {
            source(name)?
        };
        for file in files {
            let fit = measure(&cli, &input, &dir, name, file, args.include_test)
                .with_context(|| format!("{name}/{file}"))?;
            fit.print()?;
            atlas.fits.push(fit);
        }
    }
    ensure!(
        atlas.cli_sha256 == digest(&cli)?
            && atlas.playbook_sha256 == playbook.as_deref().map(digest).transpose()?,
        "worker changed during the run"
    );
    save(&dir.join(FILE), &serde_json::to_value(atlas)?)?;
    Ok(dir)
}

pub(super) fn verify(dir: &Path, archive: bool) -> Result<Vec<Fit>> {
    let path = dir.join(FILE);
    let atlas: Atlas = serde_json::from_value(read_json(&path)?)?;
    if archive {
        ensure!(
            atlas.only.is_none() && atlas.hourly && atlas.include_test && digest(&path)? == AUDITED,
            "atlas differs from the audited run"
        );
    }
    let mut fits = atlas.fits.iter();
    let mut generated = false;
    for (name, files) in selected(atlas.only.as_deref(), atlas.hourly) {
        generated |= matches!(name, "msweb" | "retail");
        for file in files {
            fits.next()
                .context("missing atlas fit")?
                .check(name, file, atlas.include_test)
                .with_context(|| format!("{name}/{file}"))?;
        }
    }
    ensure!(
        fits.next().is_none()
            && !atlas.fits.is_empty()
            && valid_hash(&atlas.cli_sha256)
            && atlas.playbook_sha256.is_some() == generated
            && atlas.playbook_sha256.as_deref().is_none_or(valid_hash)
    );
    Ok(atlas.fits)
}

pub fn run(args: Args) -> Result<()> {
    let filter = args.only.as_deref();
    ensure!(
        selected(filter, true).next().is_some(),
        "unknown dataset; use a folder under examples/ or hourly-bike"
    );
    let dir = if args.archive {
        PathBuf::from("benchmarks/results")
    } else {
        collect(&args)?
    };
    let fits = verify(&dir, args.archive)?;
    if args.archive {
        for fit in fits
            .iter()
            .filter(|f| filter.is_none_or(|name| f.dataset == name))
        {
            fit.print()?;
        }
    }
    println!(
        "\nVerified {} fits in {}",
        fits.len(),
        dir.join(FILE).display()
    );
    Ok(())
}
