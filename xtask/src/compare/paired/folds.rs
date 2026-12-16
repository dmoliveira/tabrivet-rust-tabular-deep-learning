//! Model selection uses a fixed external validation set. The paired worker's
//! local `test.csv` is one outer fold of motion/train.csv, never the UCI test set.
pub(crate) mod cv;
mod design;
mod partition;
mod score;

use super::{Run, digest, input_bytes, invoke, read_json, replay, save};
use crate::compare::{
    atlas::{Timing, worker},
    report::median,
};
use anyhow::{Context, Result, ensure};
use design::Design;
use flate2::{Compression, write::GzEncoder};
use partition::{Audit, SOURCES, Source, Table};
use score::Predictions;
pub(in crate::compare) use score::{Outcome, Score};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

const K: usize = 5;
const SEED: u64 = 42;
const FILE: &str = "native-folds.json";
const TRACE: &str = "folds.jsonl.gz";
const RESULTS: &str = "benchmarks/results";
const AUDITED: &str = "b9ce6c5ad8fa17b55a41841b91d89d35edcbd65eef7db506166a35aa3a6dad6e";
const RECIPE: &str = "classifier.yaml";
pub(in crate::compare) const POLICIES: [&str; 2] = ["rows", "people"];

#[derive(clap::Args)]
pub struct Args {
    /// Include the official XGBoost 3.4.1 library.
    #[arg(long)]
    xgboost: Option<PathBuf>,
    /// Check both partitions and all predictions offline, or replay a local run.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with="xgboost")]
    archive: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
pub(in crate::compare) struct Checked {
    pub audit: Audit,
    pub splits: Vec<Timing>,
}

pub(in crate::compare) struct Study {
    pub checks: Vec<Checked>,
    pub results: Vec<Outcome>,
    /// Held-out window counts by person, policy (rows, people) and outer fold.
    pub locations: BTreeMap<u8, [[usize; K]; 2]>,
}

impl Study {
    pub fn outcomes(&self, policy: &str, method: &str) -> Result<[&Outcome; 3]> {
        let fits = self
            .results
            .iter()
            .filter(|r| r.policy == policy && r.method == method)
            .collect::<Vec<_>>();
        let [a, b, c] = fits[..] else {
            anyhow::bail!("expected three {method} seeds for {policy}");
        };
        ensure!([a.seed, b.seed, c.seed] == super::SEEDS);
        Ok([a, b, c])
    }
}

fn measure(run: &Run, dir: &Path, source: Source, audit: Audit) -> Result<Checked> {
    let command = || {
        let mut cmd = run.cli.command();
        cmd.arg("group-folds")
            .arg(Path::new("examples").join(source.name).join(source.recipe))
            .args([
                "--group",
                source.id,
                "--folds",
                &K.to_string(),
                "--seed",
                &SEED.to_string(),
            ]);
        cmd
    };
    let matches = |report: &Value| {
        audit
            .preview
            .as_object()
            .unwrap()
            .iter()
            .all(|(key, value)| report.get(key) == Some(value))
    };
    ensure!(
        matches(&invoke(&mut command())?),
        "preview differs from reference"
    );
    let mut splits = Vec::new();
    for (id, expected) in audit.folds.iter().enumerate() {
        let path = dir.join(source.name).join(id.to_string());
        let (time, r) = worker(
            command()
                .args(["--holdout", &id.to_string(), "-o"])
                .arg(&path),
        )?;
        ensure!(
            matches(&r)
                && r["holdout"] == id
                && digest(&path.join("train.csv"))? == expected.train_sha256
                && digest(&path.join("validation.csv"))? == expected.validation_sha256,
            "{} fold {id}: changed assignment, row order or fields",
            source.name
        );
        time.check()?;
        splits.push(time);
    }
    Ok(Checked { audit, splits })
}

fn collect(library: Option<&Path>) -> Result<PathBuf> {
    let run = Run::new(library, true)?;
    let workers = run.workers()?;
    let dir = crate::output_dir("folds.")?;
    println!("Saving runs in {}", dir.display());
    let mut checks = Vec::new();
    let mut motion = None;
    for source in SOURCES {
        let (table, audit) = Table::read(source)?;
        checks.push(measure(&run, &dir, source, audit)?);
        println!("{}: all five grouped file pairs verified", source.name);
        if source.name == "motion" {
            motion = Some(table);
        }
    }
    let motion = motion.context("missing phone windows")?;
    let recipe = super::config("motion", RECIPE)?;
    let file = dir.join(TRACE);
    let mut trace = GzEncoder::new(
        BufWriter::new(fs::File::create_new(&file)?),
        Compression::fast(),
    );
    let mut datasets = Vec::new();
    for policy in POLICIES {
        for id in 0..K {
            let name = format!("{policy}-{id}");
            let base = dir.join(&name);
            fs::create_dir(&base)?;
            if policy == "people" {
                let split = dir.join("motion").join(id.to_string());
                fs::copy(split.join("train.csv"), base.join("train.csv"))?;
                fs::copy(split.join("validation.csv"), base.join("test.csv"))?;
            } else {
                let [train, held] = motion.csvs(&motion.shuffled, id)?;
                fs::write(base.join("train.csv"), train)?;
                fs::write(base.join("test.csv"), held)?;
            }
            fs::copy(
                "examples/motion/validation.csv",
                base.join("validation.csv"),
            )?;
            datasets.push(run.prepared(&base, (&name, RECIPE, 6), &recipe, &mut trace)?);
        }
    }
    trace.finish()?.flush()?;
    ensure!(
        run.workers()? == workers,
        "workers changed during comparison"
    );
    save(
        &dir.join(FILE),
        &json!({
            "version":1,"threads":1,"workers_sha256":workers,"selection_split":"validation",
            "include_test":true,"test_source":"outer fold of examples/motion/train.csv",
            "trace_sha256":digest(&file)?,"checks":checks,"datasets":datasets,
        }),
    )?;
    Ok(dir)
}

pub(in crate::compare) fn verified(dir: &Path) -> Result<Study> {
    verified_with(dir, |_, _| {})
}

fn verified_with(dir: &Path, mut grouped: impl FnMut(usize, &super::Trace)) -> Result<Study> {
    let path = dir.join(FILE);
    let published = dir == Path::new(RESULTS);
    if published {
        ensure!(digest(&path)? == AUDITED, "changed published folds study");
    }
    let mut study = read_json(&path)?;
    let checks: Vec<Checked> = serde_json::from_value(study["checks"].take())?;
    ensure!(checks.len() == SOURCES.len());
    let mut motion = None;
    for (case, source) in checks.iter().zip(SOURCES) {
        let (table, expected) = Table::read(source)?;
        ensure!(
            case.audit == expected && case.splits.len() == K,
            "changed {} folds",
            source.name
        );
        for time in &case.splits {
            time.check()?;
        }
        if source.name == "motion" {
            motion = Some(table);
        }
    }
    let motion = motion.context("missing phone windows")?;
    let recipe = super::config("motion", RECIPE)?;
    let validation = fs::read("examples/motion/validation.csv")?;
    let design = Design::new(&motion, &validation)?;
    let mut locations = BTreeMap::<u8, [[usize; K]; 2]>::new();
    for (i, row) in motion.rows.iter().enumerate() {
        let counts = locations.entry(row[0].parse()?).or_default();
        counts[0][motion.shuffled[i]] += 1;
        counts[1][motion.grouped[i]] += 1;
    }
    ensure!(locations.len() == 17);
    let results = replay(&study, &dir.join(TRACE), |archive| {
        ensure!(
            archive.test
                && (!published || archive.trees)
                && study["test_source"] == "outer fold of examples/motion/train.csv"
        );
        let mut datasets = study["datasets"].as_array().context("missing fits")?.iter();
        let mut results = Vec::new();
        for (policy, assignment) in POLICIES
            .into_iter()
            .zip([&motion.shuffled, &motion.grouped])
        {
            let mut predictions = Predictions::default();
            for id in 0..K {
                let data = datasets.next().context("missing fold")?;
                let name = format!("{policy}-{id}");
                design
                    .verify(data, assignment, id, archive.trees)
                    .with_context(|| format!("checking inputs for {name}"))?;
                let [mut train, mut held] = motion.csvs(assignment, id)?;
                let expected = input_bytes(true, "activity", |split| {
                    Ok(match split {
                        "train" => std::mem::take(&mut train),
                        "validation" => validation.clone(),
                        "test" => std::mem::take(&mut held),
                        _ => unreachable!(),
                    })
                })?;
                archive.dataset(data, (&name, RECIPE, 6), &recipe, expected, |record| {
                    if policy == "people" {
                        grouped(id, &record);
                    }
                    predictions.add(assignment, id, data, record)
                })?;
            }
            results.extend(predictions.finish(policy, &motion.rows)?);
        }
        ensure!(datasets.next().is_none(), "unexpected fold");
        Ok(results)
    })?;
    Ok(Study {
        checks,
        results,
        locations,
    })
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect(args.xgboost.as_deref())?,
    };
    let study = verified(&dir)?;
    for check in &study.checks {
        let shared = |grouped: bool| {
            check
                .audit
                .folds
                .iter()
                .map(|f| {
                    if grouped {
                        f.grouped.shared_ids
                    } else {
                        f.shuffled.shared_ids
                    }
                })
                .collect::<Vec<_>>()
        };
        println!(
            "{} · shared IDs ↓ by fold · rows {:?} · groups {:?}",
            check.audit.dataset,
            shared(false),
            shared(true)
        );
    }
    println!("5,962 outer predictions per seed · log loss ↓ · accuracy ↑ · macro F1 ↑");
    for policy in POLICIES {
        for method in ["TabRivet", "XGBoost"] {
            if !study.results.iter().any(|r| r.method == method) {
                continue;
            }
            let fits = study.outcomes(policy, method)?;
            let avg = Score::mean(fits.map(|r| &r.score));
            println!(
                "{policy} · {method} · mean · {:.5} · {:.2}% · {:.4}",
                avg.log_loss,
                avg.accuracy * 100.,
                avg.macro_f1
            );
        }
    }
    for mut r in study.results {
        let mean_person = r.loss_per_person();
        let peak = r.peaks.into_iter().collect::<Option<Vec<_>>>().map_or_else(
            || "—".into(),
            |mut sizes| {
                sizes.sort_unstable();
                format!("{:.2}", sizes[K / 2] as f64 / 1_048_576.)
            },
        );
        println!(
            "{} · {} · seed {} · {:.5} · {:.2}% · {:.4} · loss/person {:.5} · median {:.3} s / {peak} MiB",
            r.policy,
            r.method,
            r.seed,
            r.score.log_loss,
            r.score.accuracy * 100.,
            r.score.macro_f1,
            mean_person,
            median(&mut r.seconds)
        );
    }
    println!("Verified {}", dir.join(FILE).display());
    Ok(())
}
