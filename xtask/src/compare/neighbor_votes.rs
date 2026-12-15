//! Paired, fixed-rule probability comparisons. The compressed trace holds the
//! network probabilities, three training IDs and cosines, and optional tree
//! probabilities. Replay uses the original labels, never a stored correctness flag.
pub(crate) mod compact;
mod measure;

use super::{digest, fixtures, read_json, report::median, trials, valid_hash};
use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::BufReader,
    path::{Path, PathBuf},
};

#[derive(clap::Args)]
pub struct Args {
    /// Check all published predictions, metrics and timings without fitting.
    #[arg(long)]
    archive: bool,
    /// Also fit the official XGBoost 3.4.1 reference on the fitted inputs.
    #[arg(long, conflicts_with = "archive")]
    xgboost: Option<PathBuf>,
}

const FILE: &str = "native-neighbor-votes.json";
const RAW: &str = "neighbor-votes.jsonl.gz";
const AUDITED: &str = "335d64679a2d1e03f81a939cfa3ec4b8e559385ce94b8165c2c022a5f0443613";
const SEEDS: [u64; 3] = [42, 7, 123];
const MODES: [&str; 3] = ["network", "all", "selective"];
pub(super) const METHODS: [&str; 4] = ["Network", "All rows", "Below 95%", "XGBoost"];

#[derive(Clone, Copy)]
struct Dataset {
    name: &'static str,
    split: &'static str,
    train: usize,
    validation: usize,
    queries: usize,
    width: usize,
    classes: usize,
}

const SETS: [Dataset; 2] = [
    Dataset {
        name: "letters",
        split: "validation",
        train: 12_136,
        validation: 1_891,
        queries: 1_891,
        width: 32,
        classes: 26,
    },
    Dataset {
        name: "digits",
        split: "test",
        train: 3_054,
        validation: 769,
        queries: 1_797,
        width: 128,
        classes: 10,
    },
];

impl Dataset {
    fn source(self) -> PathBuf {
        Path::new("examples").join(self.name)
    }

    fn inputs(self) -> Result<Vec<String>> {
        let mut files = vec!["classifier.yaml", "train.csv", "validation.csv"];
        if self.split == "test" {
            files.push("test.csv");
        }
        files
            .iter()
            .map(|file| digest(&self.source().join(file)))
            .collect()
    }

    fn labels(self, split: &str) -> Result<Vec<usize>> {
        let bytes = fs::read(self.source().join(format!("{split}.csv")))?;
        let labels = fixtures::labels(&bytes, "class")?;
        let n = match split {
            "train" => self.train,
            "validation" => self.validation,
            _ => self.queries,
        };
        ensure!(
            labels.len() == n
                && labels
                    .iter()
                    .all(|&y| y == y as usize as f32 && (y as usize) < self.classes),
            "unexpected {} {split} labels",
            self.name
        );
        Ok(labels.into_iter().map(|x| x as usize).collect())
    }
}

#[derive(Serialize, Deserialize)]
struct Study {
    trainer_sha256: String,
    worker_sha256: String,
    tree_worker_sha256: Option<String>,
    xgboost_3_4_1_sha256: Option<String>,
    trace_sha256: String,
    cases: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Case {
    pub dataset: String,
    pub split: String,
    pub queries: usize,
    pub index_bytes: usize,
    inputs_sha256: Vec<String>,
    matrices_sha256: Vec<String>,
    pub fits: Vec<Fit>,
    timings: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Training {
    pub epoch: u64,
    pub sha256: String,
    pub wall_seconds: f64,
    pub peak_bytes: Option<u64>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Fit {
    pub seed: u64,
    pub network: Training,
    pub tree: Option<Training>,
    pub results: Vec<Outcome>,
}

#[derive(Serialize, Deserialize, Default)]
pub(super) struct Outcome {
    pub correct: usize,
    pub searched: usize,
    pub changed: usize,
    pub helped: usize,
    pub hurt: usize,
    pub brier: f64,
    pub log_loss: f64,
    predictions_sha256: String,
}

impl Outcome {
    fn matches(&self, other: &Self) -> bool {
        self.predictions_sha256 == other.predictions_sha256
            && self.correct == other.correct
            && self.changed == other.changed
            && self.helped == other.helped
            && self.hurt == other.hurt
            && self.searched == other.searched
            && (self.brier - other.brier).abs() < 1e-12
            && (self.log_loss - other.log_loss).abs() < 1e-12
    }
}

#[derive(Default)]
struct Scores {
    total: Outcome,
    hash: Sha256,
    rows: usize,
}

impl Scores {
    fn push(
        &mut self,
        p: &[f64],
        y: usize,
        top: usize,
        searched: bool,
        tolerance: f64,
    ) -> Result<usize> {
        ensure!(
            p.iter().all(|v| (0.0..=1.0).contains(v))
                && (p.iter().sum::<f64>() - 1.).abs() < tolerance
                && p[y] > 0.,
            "invalid probabilities or infinite log loss"
        );
        self.rows += 1;
        let best = winner(p);
        let r = &mut self.total;
        r.correct += usize::from(best == y);
        r.searched += usize::from(searched);
        r.changed += usize::from(best != top);
        r.helped += usize::from(best == y && top != y);
        r.hurt += usize::from(best != y && top == y);
        r.log_loss -= p[y].ln();
        for (i, &probability) in p.iter().enumerate() {
            r.brier += (probability - f64::from(i == y)).powi(2);
        }
        hash_row(&mut self.hash, best, p);
        Ok(best)
    }

    fn finish(self) -> Outcome {
        let mut r = self.total;
        r.brier /= self.rows as f64;
        r.log_loss /= self.rows as f64;
        r.predictions_sha256 = hex::encode(self.hash.finalize());
        r
    }
}

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: trials::Trial,
    load_seconds: f64,
    index_seconds: f64,
    predict_seconds: f64,
    predictions_sha256: String,
}

impl Sample {
    fn check(&self, has_index: bool, digest: &str) -> Result<()> {
        ensure!(
            self.load_seconds > 0.
                && self.predict_seconds > 0.
                && if has_index {
                    self.index_seconds > 0.
                } else {
                    self.index_seconds == 0.
                }
                && self.load_seconds + self.index_seconds + self.predict_seconds
                    <= self.trial.wall_seconds()
                && self.predictions_sha256 == digest,
            "inconsistent timing record"
        );
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Observation(pub Vec<f64>, pub [(usize, f64); 3], Option<Vec<f64>>);

fn read_hits<const K: usize>(set: Dataset, path: &Path) -> Result<Vec<[(usize, f64); K]>> {
    let mut reader = csv::Reader::from_path(path)?;
    let mut hits = reader.deserialize::<(usize, String, usize, usize, String, f64)>();
    let mut rows = vec![[(0, 0.); K]; set.queries];
    for (i, row) in rows.iter_mut().enumerate() {
        for (j, pair) in row.iter_mut().enumerate() {
            let (query, _, rank, index, _, cosine) = hits.next().context("short hit list")??;
            ensure!((query, rank) == (i, j + 1));
            *pair = (index, cosine);
        }
    }
    ensure!(hits.next().is_none());
    Ok(rows)
}

fn observations(
    set: Dataset,
    network: &Path,
    neighbors: &Path,
    tree: Option<&[f64]>,
) -> Result<Vec<Observation>> {
    let hits = read_hits(set, neighbors)?;
    let raw = fixtures::csv_predictions(network)?;
    let stride = set.classes + 1;
    ensure!(raw.len() == set.queries * stride && tree.is_none_or(|t| t.len() == raw.len()));
    let mut rows = Vec::with_capacity(set.queries);
    for (i, (row, pairs)) in raw.chunks_exact(stride).zip(hits).enumerate() {
        ensure!(row[0] == winner(&row[1..]) as f64);
        let probabilities = tree.map(|values| &values[i * stride..(i + 1) * stride]);
        ensure!(probabilities.is_none_or(|r| r[0] == winner(&r[1..]) as f64));
        rows.push(Observation(
            row[1..].to_vec(),
            pairs,
            probabilities.map(|r| r[1..].to_vec()),
        ));
    }
    Ok(rows)
}

// The lesson illustrates validation rows only. Keep these separate from the
// writer-held-out predictions, even though both use the same seed-42 model.
pub(super) fn lesson(dir: &Path) -> Result<Vec<Observation>> {
    let set = Dataset {
        split: "validation",
        queries: SETS[1].validation,
        ..SETS[1]
    };
    let network = dir.join("digit-network.csv");
    let neighbors = dir.join("digit-matches.csv");
    ensure!(
        digest(&network)? == "4cf5d2bd919a736811511495b22ac46464816708f78e09537671f3cb8980484c"
            && digest(&neighbors)?
                == "65e6bd0822ba1be4cae715852b4dd3cd9c788cb5607ea192f477dbacd938a249",
        "digit lesson predictions differ from the verified exports"
    );
    let rows = observations(set, &network, &neighbors, None)?;
    let scores = evaluate(set, false, &rows)?;
    ensure!(
        scores[0].correct == 758
            && scores[1].changed == 5
            && scores[1].correct == 760
            && scores[2].correct == 760
            && scores[2].searched == 48
    );
    Ok(rows)
}

fn winner(p: &[f64]) -> usize {
    (1..p.len()).fold(0, |a, b| if p[b] > p[a] { b } else { a })
}

fn hash_row(hash: &mut Sha256, class: usize, p: &[f64]) {
    hash.update((class as u64).to_le_bytes());
    for x in p {
        hash.update(x.to_le_bytes());
    }
}

fn check_hits(hits: &[(usize, f64)], train: usize) -> Result<()> {
    for (rank, &(idx, cosine)) in hits.iter().enumerate() {
        ensure!(
            idx < train
                && cosine.abs() <= 1. + 1e-12
                && hits[..rank]
                    .iter()
                    .all(|&(j, c)| idx != j && (c > cosine || (c == cosine && j < idx))),
            "invalid or unordered neighbor"
        );
    }
    Ok(())
}

fn blend(net: &[f64], votes: [usize; 3], mixed: &mut [f64]) {
    for (i, p) in mixed.iter_mut().enumerate() {
        let count = votes.iter().filter(|&&label| label == i).count();
        *p = (net[i] + count as f64 / 3.) / 2.;
    }
}

// Independently reconstruct both rules using only the archived evidence.
fn evaluate(set: Dataset, trees: bool, rows: &[Observation]) -> Result<Vec<Outcome>> {
    let labels = set.labels("train")?;
    let actual = set.labels(set.split)?;
    ensure!(rows.len() == actual.len());
    let methods = 3 + usize::from(trees);
    let mut scores: Vec<_> = (0..methods).map(|_| Scores::default()).collect();
    let mut mixed = vec![0.; set.classes];
    for (Observation(net, hits, tree), y) in rows.iter().zip(actual) {
        ensure!(net.len() == set.classes && tree.is_some() == trees);
        let top = winner(net);
        let routed = net[top] < 0.95;
        check_hits(hits, labels.len())?;
        blend(net, hits.map(|(id, _)| labels[id]), &mut mixed);
        let selective = if routed { &mixed } else { net };
        for (m, p) in [net, &mixed, selective].into_iter().chain(tree).enumerate() {
            ensure!(p.len() == set.classes);
            let searched = m == 1 || (m == 2 && routed);
            scores[m].push(p, y, top, searched, if m == 3 { 1e-5 } else { 1e-12 })?;
        }
    }
    Ok(scores.into_iter().map(Scores::finish).collect())
}

pub(super) struct Summary {
    pub method: &'static str,
    pub load_ms: f64,
    pub index_ms: f64,
    pub predict_ms: f64,
    pub wall_ms: f64,
    pub peak_mib: Option<f64>,
    pub paired_ms: f64,
    pub faster: usize,
}

impl Case {
    pub fn summary(&self) -> Result<Vec<Summary>> {
        summarize(&self.timings, &MODES, &METHODS, "all")
    }
}

fn summarize(
    timings: &[Sample],
    modes: &'static [&'static str],
    names: &[&'static str],
    base: &str,
) -> Result<Vec<Summary>> {
    let trials: Vec<_> = timings.iter().map(|s| s.trial.clone()).collect();
    trials::check(&trials, trials::schedule(modes))?;
    let samples = |mode: &str, get: fn(&Sample) -> f64| {
        timings
            .iter()
            .filter(|s| s.trial.mode() == mode)
            .map(|s| get(s) * 1e3)
            .collect::<Vec<_>>()
    };
    let full = samples(base, |s| s.predict_seconds);
    let mut summary = vec![];
    for (&method, &mode) in names.iter().zip(modes) {
        let (wall_ms, peak_mib) = trials::measurements(&trials, mode).context("missing trials")?;
        let mut predict = samples(mode, |s| s.predict_seconds);
        let mut delta: Vec<_> = predict.iter().zip(&full).map(|(a, b)| a - b).collect();
        summary.push(Summary {
            method,
            load_ms: median(&mut samples(mode, |s| s.load_seconds)),
            index_ms: median(&mut samples(mode, |s| s.index_seconds)),
            predict_ms: median(&mut predict),
            wall_ms,
            peak_mib,
            paired_ms: median(&mut delta),
            faster: delta.iter().filter(|&&d| d < 0.).count(),
        });
    }
    Ok(summary)
}

pub(super) fn verify(dir: &Path, archived: bool) -> Result<Vec<Case>> {
    let file = dir.join(FILE);
    if archived {
        ensure!(
            digest(&file)? == AUDITED,
            "neighbor vote archive differs from the audited run"
        );
    }
    let study: Study = serde_json::from_value(read_json(&file)?)?;
    let trees = study.xgboost_3_4_1_sha256.is_some();
    let trace = dir.join(RAW);
    ensure!(
        valid_hash(&study.trainer_sha256)
            && valid_hash(&study.worker_sha256)
            && trees == study.tree_worker_sha256.is_some()
            && study.tree_worker_sha256.as_deref().is_none_or(valid_hash)
            && study.xgboost_3_4_1_sha256.as_deref().is_none_or(valid_hash)
            && (!archived || trees)
            && digest(&trace)? == study.trace_sha256
            && study.cases.len() == SETS.len()
    );
    let stream = GzDecoder::new(BufReader::new(fs::File::open(trace)?));
    let mut records = serde_json::Deserializer::from_reader(stream).into_iter::<Observation>();
    for (case, set) in study.cases.iter().zip(SETS) {
        let inputs = set.inputs()?;
        ensure!(
            case.dataset == set.name
                && case.split == set.split
                && case.queries == set.queries
                && case.index_bytes == set.train * (96 * 4 + 9)
                && case.inputs_sha256 == inputs
                && case.matrices_sha256.len() == if trees { inputs.len() - 1 } else { 0 }
                && case.matrices_sha256.iter().all(|h| valid_hash(h))
                && case.fits.len() == SEEDS.len()
        );
        for (fit, seed) in case.fits.iter().zip(SEEDS) {
            ensure!(fit.seed == seed && fit.tree.is_some() == trees);
            for train in std::iter::once(&fit.network).chain(&fit.tree) {
                ensure!(
                    valid_hash(&train.sha256)
                        && train.wall_seconds > 0.
                        && train.epoch > 0
                        && train.peak_bytes != Some(0)
                );
            }
            ensure!(fit.network.epoch <= 40 && fit.tree.as_ref().is_none_or(|t| t.epoch <= 2000));
            let rows = records
                .by_ref()
                .take(set.queries)
                .collect::<serde_json::Result<Vec<_>>>()?;
            let results = evaluate(set, trees, &rows)?;
            ensure!(fit.results.len() == results.len());
            for (a, b) in fit.results.iter().zip(results) {
                ensure!(a.matches(&b), "wrong {} quality for seed {seed}", set.name);
            }
        }
        case.summary()?;
        for s in &case.timings {
            let m = MODES
                .iter()
                .position(|&mode| mode == s.trial.mode())
                .context("invalid mode")?;
            s.check(m != 0, &case.fits[0].results[m].predictions_sha256)?;
        }
    }
    ensure!(
        records.next().transpose()?.is_none(),
        "trailing predictions"
    );
    Ok(study.cases)
}

pub fn run(args: Args) -> Result<()> {
    let dir = if args.archive {
        "benchmarks/results".into()
    } else {
        measure::run(args.xgboost.as_deref())?
    };
    for case in verify(&dir, args.archive)? {
        println!(
            "{} · {} · {} queries · {} index bytes",
            case.dataset, case.split, case.queries, case.index_bytes
        );
        for fit in &case.fits {
            for (r, name) in fit.results.iter().zip(METHODS) {
                println!(
                    "Seed {} · {name}: {} correct ↑ · log loss ↓ {:.5} · Brier ↓ {:.5} · {} searched · {} fixed, {} lost, {} changed",
                    fit.seed,
                    r.correct,
                    r.log_loss,
                    r.brier,
                    r.searched,
                    r.helped,
                    r.hurt,
                    r.changed
                );
            }
        }
        for t in case.summary()? {
            println!(
                "{} · load {:.2}, index {:.2}, predict {:.2}, wall {:.2} ms ↓ · peak {} MiB ↓ · paired prediction change vs all {:+.2} ms ({}/6 faster)",
                t.method,
                t.load_ms,
                t.index_ms,
                t.predict_ms,
                t.wall_ms,
                trials::format_mib(t.peak_mib),
                t.paired_ms,
                t.faster
            );
        }
    }
    Ok(())
}
