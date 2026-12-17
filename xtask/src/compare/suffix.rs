//! Compare history counts with a neural classifier on the same validation
//! visitors. Reconstruct counts from training alone, even in archived mode.
pub(crate) mod exports;
mod measure;
mod quality;
pub(super) mod shortlists;

use super::{digest, read_json, report::median, trials, valid_hash};
use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use quality::{Data, Rule, Size};
pub(super) use quality::{Metrics, Outcome};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs,
    io::BufReader,
    path::{Path, PathBuf},
};

#[derive(clap::Args)]
pub struct Args {
    /// Rebuild validation scores from training counts and saved probabilities.
    #[arg(long)]
    archive: bool,
    /// Include the official XGBoost 3.4.1 library as a quality reference.
    #[arg(long, conflicts_with = "archive")]
    xgboost: Option<PathBuf>,
}

const DATA: &str = "examples/msnbc";
const FILE: &str = "native-suffix.json";
const TRACE: &str = "suffix.jsonl.gz";
const AUDITED: &str = "1992e33801b82dde5b37cec8352305011a70be868cea55db10fedd29fa9d99da";
const TRAIN: usize = 172_530;
const QUERIES: usize = 37_053;
const CLASSES: usize = 17;
const SEEDS: [u64; 3] = [42, 7, 123];
const MODES: [&str; 3] = ["network", "history", "blend"];
pub(super) const NAMES: [&str; 3] = ["Network", "History", "Blend"];
pub(super) const WEIGHTS: [f64; 6] = [0., 0.125, 0.25, 0.5, 0.75, 1.];
type Probabilities = [f64; CLASSES];

// Repeated visitors can produce identical scores. Key on the exact bits,
// never on the path: even identical paths can round differently in a batch.
#[derive(Serialize, Deserialize)]
struct Stream {
    values: Vec<Probabilities>,
    rows: Vec<usize>,
}

impl Stream {
    fn unpack(self) -> Result<Vec<Probabilities>> {
        ensure!(self.rows.len() == QUERIES && self.values.len() <= QUERIES);
        self.rows
            .into_iter()
            .map(|i| self.values.get(i).copied().context("invalid score index"))
            .collect()
    }
}

#[derive(Serialize, Deserialize)]
struct Trace {
    seed: u64,
    network: Stream,
    tree: Option<Stream>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Training {
    pub selected: Option<u64>,
    sha256: String,
    pub artifact_bytes: u64,
    pub wall_seconds: f64,
    pub fit_peak_bytes: Option<u64>,
    peak_at_exit_bytes: Option<u64>,
}

impl Training {
    fn check(&self, limit: Option<u64>) -> Result<()> {
        ensure!(
            valid_hash(&self.sha256)
                && self.artifact_bytes > 0
                && self.wall_seconds > 0.
                && self.fit_peak_bytes != Some(0)
                && self.peak_at_exit_bytes != Some(0)
                && match (self.selected, limit) {
                    (None, None) => true,
                    (Some(n), Some(max)) => (1..=max).contains(&n),
                    _ => false,
                },
            "invalid training record"
        );
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Fit {
    pub seed: u64,
    pub network: Training,
    pub tree: Option<Training>,
    pub tree_quality: Option<Outcome>,
    pub sweep: Vec<Outcome>,
}

#[derive(Serialize, Deserialize)]
struct Timing {
    #[serde(flatten)]
    trial: trials::Trial,
    load_seconds: f64,
    predict_seconds: f64,
    probabilities_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Study {
    cli_sha256: String,
    tree_worker_sha256: Option<String>,
    xgboost_3_4_1_sha256: Option<String>,
    inputs_sha256: Vec<String>,
    matrices_sha256: Vec<String>,
    trace_sha256: String,
    pub size: Size,
    pub grid: Vec<Rule>,
    pub rule: usize,
    pub history: Training,
    pub index_bytes: usize,
    pub fits: Vec<Fit>,
    weights: [f64; 6],
    pub weight: usize,
    batch_size: usize,
    threads: usize,
    timings: Vec<Timing>,
}

pub(super) struct Summary {
    pub name: &'static str,
    pub load_ms: f64,
    pub predict_ms: f64,
    pub wall_ms: f64,
    pub peak_mib: Option<f64>,
    pub paired_ms: f64,
    pub faster: usize,
    pub paired_peak_mib: Option<f64>,
}

impl Study {
    fn timing_hash(&self, mode: &str) -> Result<&str> {
        let candidates = &self.fits[0].sweep;
        let outcome = match mode {
            "network" => &candidates[0],
            "history" => &self.grid[self.rule].quality,
            "blend" => &candidates[self.weight],
            _ => anyhow::bail!("unknown prediction mode {mode}"),
        };
        Ok(&outcome.probabilities_sha256)
    }

    pub fn summary(&self) -> Result<Vec<Summary>> {
        let trials: Vec<_> = self.timings.iter().map(|s| s.trial.clone()).collect();
        trials::check(&trials, trials::schedule(&MODES))?;
        for s in &self.timings {
            ensure!(
                s.load_seconds > 0.
                    && s.predict_seconds > 0.
                    && s.load_seconds + s.predict_seconds <= s.trial.wall_seconds()
                    && s.probabilities_sha256 == self.timing_hash(s.trial.mode())?,
                "inconsistent timing or prediction stream"
            );
        }
        let samples = |mode: &str, get: fn(&Timing) -> f64| {
            self.timings
                .iter()
                .filter(|s| s.trial.mode() == mode)
                .map(|s| get(s) * 1e3)
                .collect::<Vec<_>>()
        };
        let network = samples("network", |s| s.predict_seconds);
        let mut result = vec![];
        for (mode, name) in MODES.into_iter().zip(NAMES) {
            let (wall_ms, peak_mib) =
                trials::measurements(&trials, mode).context("missing timings")?;
            let mut predict = samples(mode, |s| s.predict_seconds);
            let mut changes = predict
                .iter()
                .zip(&network)
                .map(|(x, base)| x - base)
                .collect::<Vec<_>>();
            result.push(Summary {
                name,
                wall_ms,
                peak_mib,
                load_ms: median(&mut samples(mode, |s| s.load_seconds)),
                predict_ms: median(&mut predict),
                paired_ms: median(&mut changes),
                faster: changes.iter().filter(|&&x| x < 0.).count(),
                paired_peak_mib: trials::paired_peak_mib(&trials, "network", mode)?,
            });
        }
        Ok(result)
    }
}

fn load(dir: &Path, archive: bool) -> Result<Study> {
    let record = dir.join(FILE);
    if archive {
        ensure!(
            digest(&record)? == AUDITED,
            "suffix archive differs from the audited run"
        );
    }
    let study: Study = serde_json::from_value(read_json(&record)?)?;
    let trees = study.xgboost_3_4_1_sha256.is_some();
    let trace = dir.join(TRACE);
    ensure!(
        (!archive || trees)
            && valid_hash(&study.cli_sha256)
            && study.tree_worker_sha256.is_some() == trees
            && study.tree_worker_sha256.as_deref().is_none_or(valid_hash)
            && study.xgboost_3_4_1_sha256.as_deref().is_none_or(valid_hash)
            && study.inputs_sha256 == quality::inputs()?
            && study.matrices_sha256.len() == if trees { 2 } else { 0 }
            && study.matrices_sha256.iter().all(|x| valid_hash(x))
            && digest(&trace)? == study.trace_sha256
            && study.batch_size == 512
            && study.threads == 4
            && study.weights == WEIGHTS
            && study.fits.len() == SEEDS.len()
    );
    Ok(study)
}

// Decode each stream just once when building both sets of figures.
fn predictions(
    dir: &Path,
    study: &Study,
    mut visit: impl FnMut(&Fit, Vec<Probabilities>, Option<Vec<Probabilities>>) -> Result<()>,
) -> Result<()> {
    let trees = study.xgboost_3_4_1_sha256.is_some();
    let reader = GzDecoder::new(BufReader::new(fs::File::open(dir.join(TRACE))?));
    let mut records =
        serde_json::Deserializer::from_reader(BufReader::new(reader)).into_iter::<Trace>();
    for (fit, seed) in study.fits.iter().zip(SEEDS) {
        let record = records.next().context("incomplete prediction trace")??;
        ensure!(
            record.seed == seed
                && fit.seed == seed
                && fit.tree.is_some() == trees
                && record.tree.is_some() == trees
                && fit.tree_quality.is_some() == trees
        );
        fit.network.check(Some(16))?;
        if let Some(tree) = &fit.tree {
            tree.check(Some(2000))?;
        }
        visit(
            fit,
            record.network.unpack()?,
            record.tree.map(Stream::unpack).transpose()?,
        )?;
    }
    ensure!(
        records.next().transpose()?.is_none(),
        "extra prediction trace"
    );
    Ok(())
}

pub(super) fn verify(dir: &Path, archive: bool) -> Result<(Study, Value)> {
    verify_with(dir, archive, None)
}

pub(super) fn verify_with(
    dir: &Path,
    archive: bool,
    mut sections: Option<&mut shortlists::Samples>,
) -> Result<(Study, Value)> {
    let study = load(dir, archive)?;
    let data = Data::read()?;
    let (grid, best, history) = data.grid()?;
    ensure!(study.rule == best && study.grid.len() == grid.len() && data.size == study.size);
    for (saved, actual) in study.grid.iter().zip(&grid) {
        ensure!(saved.order == actual.order && saved.strength == actual.strength);
        saved.quality.check(&actual.quality)?;
    }
    study.history.check(None)?;
    ensure!(
        study.index_bytes == data.size.packed_bytes(grid[best].order)
            && study.history.artifact_bytes > study.index_bytes as u64
    );
    predictions(dir, &study, |fit, network, tree| {
        let sweep = data.sweep(&network, &history)?;
        ensure!(sweep.len() == fit.sweep.len());
        for (actual, expected) in sweep.iter().zip(&fit.sweep) {
            actual.check(expected)?;
        }
        if let (Some(saved), Some(scores)) = (&fit.tree_quality, &tree) {
            saved.check(&data.score(scores, Some(&network), 1e-5)?)?;
        }
        if let Some(samples) = sections.as_deref_mut() {
            samples.add(fit, network, tree)?;
        }
        Ok(())
    })?;
    ensure!(study.choose_weight()? == study.weight);
    study.summary()?;
    Ok((study, data.examples()?))
}

pub fn run(args: Args) -> Result<()> {
    let dir = if args.archive {
        "benchmarks/results".into()
    } else {
        measure::run(args.xgboost.as_deref())?
    };
    let (study, _) = verify(&dir, args.archive)?;
    let selected = &study.grid[study.rule];
    println!(
        "MSNBC · {QUERIES} validation visitors · order {} · strength {} · {} table bytes · {} file bytes",
        selected.order, selected.strength, study.index_bytes, study.history.artifact_bytes
    );
    for (i, weight) in WEIGHTS.iter().enumerate() {
        println!(
            "History {:>5.1}% · mean log loss ↓ {:.8}{}",
            100. * weight,
            study.mean_loss(i),
            if i == study.weight {
                " · selected"
            } else {
                ""
            }
        );
    }
    for fit in &study.fits {
        let methods = [
            ("Network", &fit.sweep[0]),
            ("History", &selected.quality),
            ("Blend", &fit.sweep[study.weight]),
        ];
        for (name, outcome) in methods
            .into_iter()
            .chain(fit.tree_quality.iter().map(|q| ("XGBoost", q)))
        {
            for (group, m) in ["all", "stay", "switch"].into_iter().zip(outcome.groups) {
                println!(
                    "Seed {} · {name} · {group}: {} rows · top 1/3 hits ↑ {}/{} · log loss ↓ {:.6} · Brier ↓ {:.6}",
                    fit.seed, m.rows, m.hits[0], m.hits[1], m.log_loss, m.brier
                );
            }
        }
    }
    for s in study.summary()? {
        println!(
            "{} · load {:.2} ms · predict {:.2} ms · wall {:.2} ms · peak {} MiB · paired vs network {:+.2} ms / {} MiB · faster {}/6",
            s.name,
            s.load_ms,
            s.predict_ms,
            s.wall_ms,
            trials::format_mib(s.peak_mib),
            s.paired_ms,
            s.paired_peak_mib
                .map_or_else(|| "—".into(), |v| format!("{v:+.2}")),
            s.faster
        );
    }
    Ok(())
}
