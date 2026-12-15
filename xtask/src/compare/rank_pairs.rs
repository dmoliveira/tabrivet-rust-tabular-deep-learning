//! Matched RankNet fits. The final test here is a cross-version resume:
//! pause the old trainer inside the first shuffle block and finish with the new.
use super::{
    atlas, digest,
    fit_trials::{self, Identity, Sample},
    invoke, read_json, save,
    trials::{self, SIDES},
    valid_hash,
};
use crate::{build, install::sha256, output_dir, replay::timed};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
};

#[derive(clap::Args)]
pub struct Args {
    /// A separate release CLI from before the pair traversal change.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    previous: Option<PathBuf>,
    /// Check the published comparison offline, without fitting.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-rank-pairs.json";
const AUDITED: &str = "1aadee2c2d926fd1e6aea36a026021efec129e414a47fe8398eb48391bbe7ea0";
const ORDER: &str = "native-rank-order.json";
const ORDER_SHA256: &str = "99630256c489ddf4c22e1e6492dcba173b611dedcd6300afe5483f37ad7b201d";
const CASES: [(&str, &str); 5] = [
    ("cars", "Cars"),
    ("restaurants", "Restaurants"),
    ("retail", "Retail"),
    ("msweb", "Microsoft Web"),
    ("wide", "Synthetic · 65,536"),
];
const WIDE: &str = "\
version: 1
data: {train: train.csv, validation: validation.csv}
schema: {task: ranking, group: query, target: grade, features: [sum, difference]}
model: {width: 8, blocks: 1}
training: {threads: 2, batch_size: 65536, shuffle_batches: 4, epochs: 3, seed: 42}
";

// Repeatable stress case, not a generalization benchmark. An odd stride
// permutes every 16-bit word: 32 grades, exactly 2,048 of each per query.
fn prepare(dir: &Path, name: &str, playbook: &Path) -> Result<()> {
    if matches!(name, "retail" | "msweb") {
        return atlas::prepare(playbook, name, dir, false);
    }
    fs::create_dir(dir)?;
    if name == "wide" {
        fs::write(dir.join("ranking.yaml"), WIDE)?;
        for (file, queries) in [("train.csv", 0..8), ("validation.csv", 8..10)] {
            let mut out = BufWriter::new(fs::File::create_new(dir.join(file))?);
            writeln!(out, "query,sum,difference,grade")?;
            for q in queries {
                for i in 0..65_536 {
                    let word = (40503_i64 * i + 197 * q) & 65535;
                    let (x, y) = (word >> 8, (word & 255) + q);
                    writeln!(out, "{q},{},{},{}", x + y, x - y, x / 8)?;
                }
            }
            out.flush()?;
        }
    } else {
        for file in ["ranking.yaml", "train.csv", "validation.csv"] {
            fs::copy(Path::new("examples").join(name).join(file), dir.join(file))?;
        }
    }
    Ok(())
}

#[derive(Default, Serialize, Deserialize, PartialEq)]
struct Work {
    queries: u64,
    unequal_pairs: u64,
    pairs_per_epoch: u64,
    sampled_queries: u64,
    longest_query: u64,
}

// Independent of the trainer's grade ordering. Every new row makes one
// pair with each previous row of a different grade in that same query.
fn workload(path: &Path, schema: &Value) -> Result<Work> {
    let mut csv = csv::Reader::from_path(path)?;
    let header = csv.headers()?;
    let column = |field: &str| {
        header
            .iter()
            .position(|s| schema[field] == s)
            .context("unknown column")
    };
    let (group, label) = (column("group")?, column("target")?);
    let mut work = Work::default();
    let mut finish = |rows: u64, pairs: u64| -> Result<()> {
        ensure!(pairs > 0 && rows <= 65_536);
        work.queries += 1;
        work.longest_query = work.longest_query.max(rows);
        work.unequal_pairs += pairs;
        work.pairs_per_epoch += pairs.min(4096);
        work.sampled_queries += u64::from(pairs > 4096);
        Ok(())
    };
    let mut key = String::new();
    let mut grades = [0u64; 32];
    let (mut rows, mut pairs) = (0, 0);
    let mut row = csv::StringRecord::new();
    while csv.read_record(&mut row)? {
        if row[group] != key {
            if rows > 0 {
                finish(rows, pairs)?;
            }
            key.clear();
            key.push_str(&row[group]);
            (rows, pairs, grades) = (0, 0, [0; 32]);
        }
        let n = grades
            .get_mut(row[label].parse::<usize>()?)
            .context("bad grade")?;
        pairs += rows - *n;
        *n += 1;
        rows += 1;
    }
    finish(rows, pairs)?;
    Ok(work)
}

#[derive(Serialize, Deserialize)]
struct Case {
    dataset: String,
    recipe_sha256: String,
    compact_sha256: BTreeMap<String, String>,
    inputs: Value,
    work: Work,
    settings: Value,
    best: Value,
    completed_epochs: u64,
    paused_sha256: String,
    resumed: Identity,
    #[serde(default)]
    checkpoint_losses: Vec<(u64, f64)>,
    samples: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    previous_sha256: String,
    current_sha256: String,
    playbook_sha256: String,
    cases: Vec<Case>,
}

pub(super) struct Summary {
    pub name: &'static str,
    pub rows: u64,
    pub queries: u64,
    pub longest: u64,
    pub available: u64,
    pub used: u64,
    pub sampled: u64,
    pub epochs: u64,
    pub best_epoch: u64,
    pub validation_rows: u64,
    pub validation_queries: u64,
    pub skipped: u64,
    pub ndcg: f64,
    pub mrr: f64,
    pub shuffle_batches: usize,
    pub stats: trials::Comparison,
}

impl Case {
    fn summary(&self, dataset: &str, name: &'static str) -> Result<Summary> {
        let source = Path::new("examples").join(dataset);
        let recipe = if dataset == "wide" {
            sha256(WIDE.as_bytes())?
        } else {
            digest(&source.join("ranking.yaml"))?
        };
        let stats = fit_trials::compare(&self.samples)?;
        let w = &self.work;
        let rows = self.inputs["train"]["rows"]
            .as_u64()
            .context("missing rows")?;
        let best_epoch = self.best["epoch"].as_u64().context("missing epoch")?;
        let metrics = &self.best["metrics"];
        let validation_rows = metrics["rows"]
            .as_u64()
            .context("missing validation size")?;
        let validation_queries = metrics["groups"].as_u64().context("missing query count")?;
        let skipped = metrics["skipped_zero_gain"]
            .as_u64()
            .context("missing zero-gain count")?;
        let ndcg = metrics["ndcg_at_10"].as_f64().context("missing NDCG")?;
        let mrr = metrics["mrr_at_10"].as_f64().context("missing MRR")?;
        let shuffle_batches = self.settings["shuffle_batches"]
            .as_u64()
            .context("missing shuffle size")?;
        ensure!(
            self.dataset == dataset
                && self.recipe_sha256 == recipe
                && self.compact_sha256 == atlas::compact_inputs(dataset, false)?
                && self.settings["threads"] == if dataset == "wide" { 2 } else { 1 }
                && self.settings["seed"] == 42
                && self.settings["batch_size"]
                    .as_u64()
                    .is_some_and(|n| n >= w.longest_query)
                && self.inputs["train"]["groups"] == w.queries
                && w.queries > 1
                && w.queries <= rows
                && w.sampled_queries <= w.queries
                && w.pairs_per_epoch >= w.queries
                && w.pairs_per_epoch <= 4096 * w.queries
                && w.pairs_per_epoch <= w.unequal_pairs
                && (w.pairs_per_epoch == w.unequal_pairs) == (w.sampled_queries == 0)
                && (1..=self.completed_epochs).contains(&best_epoch)
                && (1..=1024).contains(&shuffle_batches)
                && metrics["kind"] == "ranking"
                && validation_rows == self.inputs["validation"]["rows"]
                && validation_queries == self.inputs["validation"]["groups"]
                && skipped < validation_queries
                && validation_queries <= validation_rows
                && (0.0..=1.).contains(&ndcg)
                && (0.0..=1.).contains(&mrr)
                && valid_hash(&self.paused_sha256)
                && self.resumed == self.samples[0].identity
        );
        for split in ["train", "validation"] {
            let hash = self.inputs[split]["sha256"]
                .as_str()
                .context("missing hash")?;
            ensure!(valid_hash(hash));
            if self.compact_sha256.is_empty() && dataset != "wide" {
                ensure!(hash == digest(&source.join(format!("{split}.csv")))?);
            }
        }
        if dataset == "wide" {
            ensure!(
                rows == 8 * 65_536
                    && w.queries == 8
                    && w.sampled_queries == 8
                    && w.unequal_pairs == 8 * 496 * 2048 * 2048
                    && w.pairs_per_epoch == 8 * 4096
            );
        }
        Ok(Summary {
            name,
            rows,
            queries: w.queries,
            longest: w.longest_query,
            available: w.unequal_pairs,
            used: w.pairs_per_epoch,
            sampled: w.sampled_queries,
            epochs: self.completed_epochs,
            best_epoch,
            validation_rows,
            validation_queries,
            skipped,
            ndcg,
            mrr,
            shuffle_batches: shuffle_batches as usize,
            stats,
        })
    }
}

fn losses(run: &Path) -> Result<Vec<(u64, f64)>> {
    let mut entries = vec![];
    for line in fs::read_to_string(run.join("metrics.jsonl"))?.lines() {
        let row: Value = serde_json::from_str(line)?;
        if row["event"] == "checkpoint" {
            entries.push((
                row["updates"].as_u64().context("missing update")?,
                row["last_batch_loss"].as_f64().context("missing loss")?,
            ));
        }
    }
    Ok(entries)
}

fn measure(dir: &Path, name: &str, previous: &Path, current: &Path) -> Result<Case> {
    let config = dir.join("ranking.yaml");
    let check = |cli: &Path| invoke(Command::new(cli).arg("check").arg(&config));
    let (old, new) = (check(previous)?, check(current)?);
    ensure!(old["inputs"] == new["inputs"] && old["profile"] == new["profile"]);
    let inputs = &new["inputs"];
    let work = workload(&dir.join("train.csv"), &new["profile"]["schema"])?;
    ensure!(
        serde_json::to_value(&work)? == new["ranking_pairs"],
        "incorrect pair counts"
    );
    let train = |cli: &Path, run: &Path| {
        let mut cmd = Command::new(cli);
        cmd.arg("train")
            .arg(&config)
            .args(["--quiet", "--run"])
            .arg(run);
        cmd
    };
    // The first three queries include partial shuffle blocks even at width
    // 65,536. Resume outside the matched timings and verify all four hashes.
    let resumed = dir.join("resumed");
    let paused = invoke(train(previous, &resumed).args(["--max-steps", "3"]))?;
    ensure!(
        paused["status"] == "paused"
            && paused["updates"] == 3
            && paused["completed_epochs"] == 0
            && paused["inputs"] == *inputs
    );
    save(&resumed.join("pause.json"), &paused)?;
    let midpoint = invoke(
        Command::new(current)
            .arg("inspect")
            .arg(resumed.join("latest.safetensors")),
    )?;
    let probe = dir.join("paused-current");
    let check = invoke(train(current, &probe).args(["--max-steps", "3"]))?;
    let saved = invoke(
        Command::new(current)
            .arg("inspect")
            .arg(probe.join("latest.safetensors")),
    )?;
    ensure!(
        check["status"] == "paused" && midpoint == saved && losses(&probe)? == losses(&resumed)?,
        "pause changed the loss or checkpoint"
    );
    let full = invoke(
        Command::new(current)
            .arg("resume")
            .arg(&resumed)
            .arg("--quiet"),
    )?;
    save(&resumed.join("fit.json"), &full)?;
    let reference = fit_trials::inspect(current, &resumed, dir, &full)?;
    let checkpoint_losses = losses(&resumed)?;
    ensure!(checkpoint_losses.first().is_some_and(|&(n, _)| n == 3));
    let completed_epochs = full["completed_epochs"]
        .as_u64()
        .context("missing epochs")?;
    ensure!(
        reference.profile == new["profile"]
            && full["inputs"] == *inputs
            && full["updates"] == work.queries * completed_epochs
            && full["recovered_previous"] == false
    );
    let mut samples = vec![];
    for (round, side) in trials::schedule(&SIDES) {
        let cli = if side == SIDES[0] { previous } else { current };
        let run = dir.join(format!("{round}-{side}"));
        let job = timed(&train(cli, &run), None, 0)?;
        save(&run.join("fit.json"), &job)?;
        let fit = &job["result"];
        let observed = fit_trials::inspect(cli, &run, dir, fit)?;
        ensure!(
            fit["inputs"] == *inputs
                && fit["best"] == full["best"]
                && fit["completed_epochs"] == completed_epochs
                && fit["updates"] == full["updates"]
                && fit["status"] == full["status"]
                && observed.settings == reference.settings
                && observed.profile == reference.profile
                && losses(&run)? == checkpoint_losses[1..]
                && observed.identity == reference.identity,
            "unequal training results in {}",
            run.display()
        );
        samples.push(Sample::new(round, side, &job, observed.identity)?);
    }
    for split in ["train", "validation"] {
        ensure!(inputs[split]["sha256"] == digest(&dir.join(format!("{split}.csv")))?);
    }
    Ok(Case {
        dataset: name.into(),
        recipe_sha256: digest(&config)?,
        compact_sha256: atlas::compact_inputs(name, false)?,
        inputs: inputs.clone(),
        work,
        settings: reference.settings,
        best: full["best"].clone(),
        completed_epochs,
        paused_sha256: fit_trials::id(&midpoint)?,
        resumed: reference.identity,
        checkpoint_losses,
        samples,
    })
}

fn collect(previous: &Path) -> Result<PathBuf> {
    let previous = previous.canonicalize()?;
    let previous_sha256 = digest(&previous)?;
    let current = build("tabrivet", true)?;
    let current_sha256 = digest(&current)?;
    let playbook = build("playbook", true)?;
    let playbook_sha256 = digest(&playbook)?;
    ensure!(
        previous_sha256 != current_sha256 && digest(&previous)? == previous_sha256,
        "use a separate copy of the previous release CLI"
    );
    let root = output_dir("rank-pairs.")?;
    println!(
        "Saving fits and validation exports under {}",
        root.display()
    );
    let mut cases = vec![];
    for (dataset, name) in CASES {
        println!("{name} · one cross-version resume, two warm-ups, six alternating pairs");
        let dir = root.join(dataset);
        prepare(&dir, dataset, &playbook)?;
        let case = measure(&dir, dataset, &previous, &current).context(name)?;
        case.summary(dataset, name)?;
        cases.push(case);
    }
    ensure!(
        digest(&previous)? == previous_sha256
            && digest(&current)? == current_sha256
            && digest(&playbook)? == playbook_sha256,
        "executable changed during training"
    );
    let study = Study {
        previous_sha256,
        current_sha256,
        playbook_sha256,
        cases,
    };
    save(&root.join(FILE), &serde_json::to_value(study)?)?;
    Ok(root)
}

fn summaries(study: &Study) -> Result<Vec<Summary>> {
    ensure!(
        valid_hash(&study.previous_sha256)
            && valid_hash(&study.current_sha256)
            && valid_hash(&study.playbook_sha256)
            && study.previous_sha256 != study.current_sha256
            && study.cases.len() == CASES.len()
    );
    study
        .cases
        .iter()
        .zip(CASES)
        .map(|(case, (dataset, name))| case.summary(dataset, name).context(name))
        .collect()
}

/// Regression guard for the default objective, including the 65,536-row
/// sampled case and a paused checkpoint from the pre-weighting binary.
pub(super) fn uniform() -> Result<()> {
    let path = Path::new("benchmarks/results/native-rank-uniform.json");
    ensure!(digest(path)? == "d6bc4d42ad3aa1c1b273fc0be173134688aeab1167d90c7371af5f62c1df630b");
    let study: Study = super::document(path)?;
    ensure!(
        study.previous_sha256 == "28e4c13167c3fdec39a36a717d20f6714013de41f8bcb659e617fb01f2339dab"
    );
    summaries(&study)?;
    Ok(())
}

pub(super) fn archived(dir: &Path) -> Result<[Vec<Summary>; 2]> {
    let read = |file: &str, hash: &str| -> Result<Study> {
        let path = dir.join(file);
        ensure!(digest(&path)? == hash, "changed RankNet archive: {file}");
        Ok(serde_json::from_value(read_json(&path)?)?)
    };
    let order = read(ORDER, ORDER_SHA256)?;
    let full = read(FILE, AUDITED)?;
    ensure!(
        order.previous_sha256 == full.previous_sha256
            && order.current_sha256 != full.current_sha256
    );
    for (a, b) in order.cases.iter().zip(&full.cases) {
        ensure!(
            a.inputs == b.inputs
                && a.work == b.work
                && a.settings == b.settings
                && a.best == b.best
                && a.completed_epochs == b.completed_epochs
                && a.paused_sha256 == b.paused_sha256
                && a.resumed == b.resumed
                && b.checkpoint_losses
                    .first()
                    .is_some_and(|&(n, loss)| n == 3 && loss > 0.)
                && b.checkpoint_losses
                    .iter()
                    .all(|&(_, loss)| loss.is_finite() && loss >= 0.),
            "incompatible RankNet studies for {}",
            a.dataset
        );
    }
    Ok([summaries(&order)?, summaries(&full)?])
}

pub fn run(args: Args) -> Result<()> {
    if args.archive {
        for (label, cases) in ["Pair traversal only", "Traversal and deferred loss"]
            .into_iter()
            .zip(archived(Path::new("benchmarks/results"))?)
        {
            println!("{label}");
            print(cases);
        }
    } else {
        let dir = collect(args.previous.as_deref().context("missing --previous")?)?;
        let study = serde_json::from_value(read_json(&dir.join(FILE))?)?;
        print(summaries(&study)?);
    }
    Ok(())
}

fn print(cases: Vec<Summary>) {
    for s in cases {
        println!(
            "{} · {} rows, {} queries ({} sampled) · {} of {} unequal pairs per epoch · {} epochs",
            s.name, s.rows, s.queries, s.sampled, s.used, s.available, s.epochs
        );
        s.stats.print("fit");
    }
}
