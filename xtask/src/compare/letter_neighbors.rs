//! Exact letter retrieval. Check quality across seeds, then measure search
//! and preparation separately on the first declared model.
use super::{
    classifier_recipe, digest, read_json,
    report::median,
    save,
    trials::{self, Trial},
    valid_hash,
};
use crate::replay::timed;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(clap::Args)]
pub struct Args {
    /// Verify the published results offline without training or measuring.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-letter-neighbors.json";
const AUDITED: &str = "1ccc7b8bdc0fdebb3838b6d7089382e21113c209f66a70ecbf1c801c0b35ef9a";
const DATA: &str = "examples/letters";
const SEEDS: [u64; 3] = [42, 7, 123];
const SPACES: [&str; 2] = ["inputs", "embeddings"];
const SEARCH: [&str; 3] = ["single", "batch", "parallel"];
const PREPARE: [&str; 2] = ["full", "chunked"];
const TRAIN: usize = 12_136;
pub(super) const QUERIES: usize = 1_891;

#[derive(Serialize, Deserialize, PartialEq)]
pub(super) struct Report {
    pub model_content_sha256: String,
    train_sha256: String,
    validation_sha256: String,
    train_rows: usize,
    validation_rows: usize,
    width: usize,
    k: usize,
    catalog_sha256: String,
    queries_sha256: String,
    pairs_sha256: String,
    pub same_label_hits: [usize; 10],
    pub network_hits: Option<usize>,
    pub both_correct: Option<usize>,
    probabilities_sha256: Option<String>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Fit {
    pub seed: u64,
    pub epoch: u64,
    training_wall_seconds: f64,
    peak_at_exit_bytes: Option<u64>,
    pub inputs: Report,
    pub embeddings: Report,
}

#[derive(Serialize, Deserialize)]
struct Timing {
    threads: usize,
    prepare_seconds: f64,
    index_seconds: f64,
    search_seconds: f64,
    check_seconds: f64,
    total_seconds: f64,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: Trial,
    #[serde(flatten)]
    timing: Timing,
}

#[derive(Serialize, Deserialize)]
struct Case {
    space: String,
    search: Vec<Sample>,
    preparation: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    trainer_sha256: String,
    worker_sha256: String,
    recipe_sha256: String,
    fits: [Fit; 3],
    cases: [Case; 2],
}

struct Worker<'a> {
    bin: &'a Path,
    model: &'a Path,
}

impl Worker<'_> {
    fn sample(&self, space: &str, round: usize, label: &str) -> Result<(Report, Sample)> {
        // The search experiment fixes preparation at 512 rows. The preparation
        // experiment fixes the search at four threads, in a separate series.
        let (mode, prepare) = if SEARCH.contains(&label) {
            (label, "chunked")
        } else {
            ("parallel", label)
        };
        let mut cmd = Command::new(self.bin);
        cmd.arg(self.model)
            .args(["--space", space, "--mode", mode, "--prepare", prepare]);
        let mut job = timed(&cmd, None, 0)?;
        let mut result = job["result"].take();
        ensure!(result["space"] == space && result["mode"] == mode && result["prepare"] == prepare);
        let report = serde_json::from_value(result["report"].take())?;
        let sample = Sample {
            trial: Trial::new(round, label, &job)?,
            timing: serde_json::from_value(result)?,
        };
        Ok((report, sample))
    }

    fn measure(&self, space: &str, reference: &Report) -> Result<Case> {
        let series = |modes| -> Result<Vec<Sample>> {
            let mut samples = vec![];
            for (round, label) in trials::schedule(modes) {
                let (report, sample) = self.sample(space, round, label)?;
                ensure!(
                    report == *reference,
                    "{space} results changed in {label}, round {round}"
                );
                if round != 0 {
                    samples.push(sample);
                }
            }
            Ok(samples)
        };
        Ok(Case {
            space: space.into(),
            search: series(&SEARCH)?,
            preparation: series(&PREPARE)?,
        })
    }
}

fn fit(dir: &Path, trainer: &Path, bin: &Path, seed: u64) -> Result<Fit> {
    let config = dir.join(format!("classifier-{seed}.yaml"));
    fs::write(&config, classifier_recipe(Path::new(DATA), seed)?)?;
    let run = dir.join(seed.to_string());
    let mut command = Command::new(trainer);
    command
        .arg("train")
        .arg(config)
        .arg("--run")
        .arg(&run)
        .arg("--quiet");
    let job = timed(&command, None, 0)?;
    let train = &job["result"];
    save(&run.join("training.json"), train)?;
    let worker = Worker {
        bin,
        model: &run.join("best.safetensors"),
    };
    let inputs = worker.sample("inputs", 0, "parallel")?.0;
    let embeddings = worker.sample("embeddings", 0, "parallel")?.0;
    let best = &train["best"];
    let accuracy = best["metrics"]["accuracy"]
        .as_f64()
        .context("validation accuracy")?;
    ensure!(
        train["inputs"]["train"]["sha256"] == inputs.train_sha256
            && train["inputs"]["validation"]["sha256"] == inputs.validation_sha256
            && (accuracy * QUERIES as f64
                - embeddings.network_hits.context("network hits")? as f64)
                .abs()
                < 1e-9,
        "fit and search disagree for seed {seed}"
    );
    Ok(Fit {
        seed,
        epoch: best["epoch"].as_u64().context("selection epoch")?,
        training_wall_seconds: job["wall_seconds"].as_f64().context("fit time")?,
        peak_at_exit_bytes: job["peak_rss_bytes"].as_u64(),
        inputs,
        embeddings,
    })
}

fn measure() -> Result<PathBuf> {
    let trainer = crate::build("tabrivet", true)?;
    let bin = crate::artifact("letter_neighbors", &["--release", "--no-default-features"])?;
    let dir = crate::output_dir("letter-neighbors.")?;
    println!("Letter neighbors: {}", dir.display());
    let trainer_sha256 = digest(&trainer)?;
    let worker_sha256 = digest(&bin)?;
    let data = Path::new(DATA);
    let recipe_sha256 = digest(&data.join("classifier.yaml"))?;
    for file in ["train.csv", "validation.csv"] {
        fs::copy(data.join(file), dir.join(file))?;
    }
    let train = |seed| fit(&dir, &trainer, &bin, seed);
    let [a, b, c] = SEEDS;
    let fits = [train(a)?, train(b)?, train(c)?];
    let worker = Worker {
        bin: &bin,
        model: &dir.join(SEEDS[0].to_string()).join("best.safetensors"),
    };
    let cases = [
        worker.measure("inputs", &fits[0].inputs)?,
        worker.measure("embeddings", &fits[0].embeddings)?,
    ];
    ensure!(
        digest(&bin)? == worker_sha256 && digest(&trainer)? == trainer_sha256,
        "worker changed during measurement"
    );
    let study = Study {
        trainer_sha256,
        worker_sha256,
        recipe_sha256,
        fits,
        cases,
    };
    save(&dir.join(FILE), &serde_json::to_value(study)?)?;
    Ok(dir)
}

// Stage times are medians across fresh workers, in milliseconds. Peak is MiB.
#[derive(Serialize)]
pub(super) struct Measurement {
    pub mode: &'static str,
    pub prepare_ms: f64,
    pub index_ms: f64,
    pub search_ms: f64,
    pub check_ms: f64,
    pub wall_ms: f64,
    pub peak: Option<f64>,
    pub paired_search_ms: f64,
    pub faster: usize,
}

#[derive(Serialize)]
pub(super) struct Comparison {
    pub space: String,
    pub search: Vec<Measurement>,
    pub preparation: Vec<Measurement>,
}

fn summarize(samples: &[Sample], modes: &'static [&'static str]) -> Result<Vec<Measurement>> {
    let times = samples.iter().map(|s| s.trial.clone()).collect::<Vec<_>>();
    trials::check(&times, trials::schedule(modes))?;
    for sample in samples {
        let t = &sample.timing;
        let stages = [
            t.prepare_seconds,
            t.index_seconds,
            t.search_seconds,
            t.check_seconds,
        ];
        let serial = matches!(sample.trial.mode(), "single" | "batch");
        ensure!(
            t.threads == if serial { 1 } else { 4 }
                && stages.iter().all(|&s| s > 0.)
                && stages.iter().sum::<f64>() <= t.total_seconds + 1e-9
                && t.total_seconds <= sample.trial.wall_seconds(),
            "invalid timings or thread count in {}",
            sample.trial.mode()
        );
    }
    let values = |mode: &str, stage: fn(&Timing) -> f64| {
        samples
            .iter()
            .filter(|s| s.trial.mode() == mode)
            .map(|s| 1e3 * stage(&s.timing))
            .collect::<Vec<_>>()
    };
    let before = values(modes[0], |t| t.search_seconds);
    let mut result = vec![];
    for &mode in modes {
        let (wall_ms, peak) = trials::measurements(&times, mode).context("incomplete timings")?;
        let mut search = values(mode, |t| t.search_seconds);
        let mut changes = search
            .iter()
            .zip(&before)
            .map(|(b, a)| b - a)
            .collect::<Vec<_>>();
        result.push(Measurement {
            mode,
            prepare_ms: median(&mut values(mode, |t| t.prepare_seconds)),
            index_ms: median(&mut values(mode, |t| t.index_seconds)),
            search_ms: median(&mut search),
            check_ms: median(&mut values(mode, |t| t.check_seconds)),
            wall_ms,
            peak,
            paired_search_ms: median(&mut changes),
            faster: changes.iter().filter(|&&d| d < 0.).count(),
        });
    }
    Ok(result)
}

pub(super) fn comparisons(dir: &Path, archive: bool) -> Result<([Fit; 3], Vec<Comparison>)> {
    let path = dir.join(FILE);
    if archive {
        ensure!(
            digest(&path)? == AUDITED,
            "letter neighbor records differ from the audited run"
        );
    }
    let study: Study = serde_json::from_value(read_json(&path)?)?;
    let data = Path::new(DATA);
    let train = digest(&data.join("train.csv"))?;
    let validation = digest(&data.join("validation.csv"))?;
    ensure!(
        valid_hash(&study.trainer_sha256)
            && valid_hash(&study.worker_sha256)
            && digest(&data.join("classifier.yaml"))? == study.recipe_sha256
    );
    let base = &study.fits[0].inputs;
    for (fit, seed) in study.fits.iter().zip(SEEDS) {
        let x = &fit.inputs;
        let z = &fit.embeddings;
        ensure!(
            fit.seed == seed
                && fit.epoch > 0
                && fit.training_wall_seconds > 0.
                && fit.peak_at_exit_bytes != Some(0)
                && x.model_content_sha256 == z.model_content_sha256
                && x.catalog_sha256 == base.catalog_sha256
                && x.queries_sha256 == base.queries_sha256
                && x.pairs_sha256 == base.pairs_sha256
                && x.same_label_hits == base.same_label_hits,
            "unexpected model or standardized inputs for seed {seed}"
        );
        for (r, width) in [(x, 32), (z, 96)] {
            ensure!(
                r.train_sha256 == train
                    && r.validation_sha256 == validation
                    && (r.train_rows, r.validation_rows, r.width, r.k)
                        == (TRAIN, QUERIES, width, 10)
                    && [
                        &r.model_content_sha256,
                        &r.catalog_sha256,
                        &r.queries_sha256,
                        &r.pairs_sha256
                    ]
                    .iter()
                    .all(|h| valid_hash(h))
            );
            let mut previous = 0;
            for hits in r.same_label_hits {
                ensure!(
                    (previous..=previous + QUERIES).contains(&hits),
                    "invalid same-label hits"
                );
                previous = hits;
            }
        }
        ensure!(
            x.network_hits.is_none()
                && x.both_correct.is_none()
                && x.probabilities_sha256.is_none()
        );
        let network = z.network_hits.context("network count")?;
        let same = z.same_label_hits[0];
        let both = z.both_correct.context("joint count")?;
        ensure!(
            network <= QUERIES
                && both <= network.min(same)
                && network + same - both <= QUERIES
                && z.probabilities_sha256.as_deref().is_some_and(valid_hash)
        );
    }
    let mut comparisons = vec![];
    for (case, space) in study.cases.into_iter().zip(SPACES) {
        ensure!(case.space == space);
        comparisons.push(Comparison {
            space: case.space,
            search: summarize(&case.search, &SEARCH)?,
            preparation: summarize(&case.preparation, &PREPARE)?,
        });
    }
    Ok((study.fits, comparisons))
}

pub fn run(args: Args) -> Result<()> {
    let dir = if args.archive {
        "benchmarks/results".into()
    } else {
        measure()?
    };
    let (fits, comparisons) = comparisons(&dir, args.archive)?;
    println!("Validation · {QUERIES} queries · {TRAIN} training letters · higher is better");
    for fit in fits {
        println!(
            "Seed {} · epoch {} · nearest input {} · nearest embedding {} · network {} · train {:.2} s, peak {} MiB",
            fit.seed,
            fit.epoch,
            fit.inputs.same_label_hits[0],
            fit.embeddings.same_label_hits[0],
            fit.embeddings.network_hits.context("network count")?,
            fit.training_wall_seconds,
            trials::format_mib(fit.peak_at_exit_bytes.map(|n| n as f64 / 1_048_576.))
        );
    }
    println!("Seed 42 · median ms and peak RAM ↓ · full/chunked fix search at four threads");
    for c in comparisons {
        for t in c.search.iter().chain(&c.preparation) {
            println!(
                "{} {} · prepare {:.2}, index {:.2}, search {:.2}, check {:.2}, wall {:.2} · peak {} MiB",
                c.space,
                t.mode,
                t.prepare_ms,
                t.index_ms,
                t.search_ms,
                t.check_ms,
                t.wall_ms,
                trials::format_mib(t.peak)
            );
        }
        for t in &c.search[1..] {
            println!(
                "{} {} − single · paired search {:+.2} ms · faster {}/6",
                c.space, t.mode, t.paired_search_ms, t.faster
            );
        }
    }
    println!("Verified {}", dir.join(FILE).display());
    Ok(())
}
