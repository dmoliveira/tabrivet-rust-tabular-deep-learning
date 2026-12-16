//! Reuse the ensemble study's checked predictions. Run the same release
//! scorer on both populations, or verify an archive without the models.
mod jobs;
mod reference;

use super::{Case, Dataset, Engine, Plan, RESULTS, SEEDS, digest};
use crate::compare::{atlas, document, save, trials, valid_hash};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Command,
};

const PROTOCOL: &str = "f16a34e44b2de141add81818cb9aa1925902d9af5258c41733c01a64c05b890e";
const FILE: &str = "native-weighted-evaluation.json";
const AUDITED: &str = "4333aaea9d8f117f3b9fdf6c14113b9b8329a5e2dcbf6a8d28a0007cfc255678";
const WEIGHT: &str = "report_weight";
const MODES: [&str; 2] = ["rows", "equal"];
const COPIES: usize = 64;

#[derive(clap::Args)]
pub struct Args {
    /// Directory of the ensemble experiment with its nine original native checkpoints.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    ensemble: Option<PathBuf>,
    /// Recompute both populations from the published trace and check recorded costs.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include every CLI report, measurement and comparison.
    #[arg(long, requires = "archive", conflicts_with = "ensemble")]
    json: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Source {
    Csv,
    Model,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    dataset: Dataset,
    split: String,
    engine: Engine,
    #[serde(deserialize_with = "Option::deserialize")]
    seed: Option<u64>,
    source: Source,
    equal: bool,
    copies: usize,
    #[serde(deserialize_with = "Option::deserialize")]
    round: Option<usize>,
    input_sha256: String,
    // Prediction file SHA-256 or the native member's content digest.
    source_sha256: String,
}

struct Reference {
    job: Job,
    expected: Value,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    job: Job,
    process: atlas::Timing,
    #[serde(deserialize_with = "Option::deserialize")]
    peak_rss_mib: Option<f64>,
    report: Value,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    protocol_sha256: String,
    ensemble_sha256: String,
    cli_sha256: String,
    processes: Vec<Observation>,
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / 1_048_576.
}

impl Observation {
    fn check(&self, r: &Reference) -> Result<()> {
        ensure!(self.job == r.job, "changed input or schedule");
        self.process.check()?;
        ensure!(
            self.peak_rss_mib == self.process.peak_rss_bytes.map(mib),
            "wrong exit peak"
        );
        let mut actual = self.report.clone();
        let fields = actual.as_object_mut().context("expected a report")?;
        if self.job.source == Source::Csv || self.job.equal {
            let elapsed = fields
                .remove("elapsed_seconds")
                .and_then(|x| x.as_f64())
                .context("operation time")?;
            let peak: Option<u64> =
                serde_json::from_value(fields.remove("peak_rss_bytes").context("peak RSS")?)?;
            let rounded = peak.map(|bytes| (mib(bytes) * 100.).round_ties_even() / 100.);
            ensure!(
                elapsed > 0.
                    && elapsed <= self.process.wall_seconds
                    && peak != Some(0)
                    && peak
                        .zip(self.process.peak_rss_bytes)
                        .is_none_or(|(during, exit)| during <= exit)
                    && fields.remove("peak_rss_mib") == Some(json!(rounded)),
                "invalid CLI costs"
            );
        }
        let expected = r.expected.as_object().context("expected metrics")?;
        ensure!(fields.len() == expected.len(), "unexpected metrics");
        let tolerance = if self.job.copies == 1 { 1e-10 } else { 1e-6 };
        for (name, want) in expected {
            let got = fields
                .get(name)
                .with_context(|| format!("missing {name}"))?;
            let pass = if want.is_f64() {
                got.as_f64()
                    .is_some_and(|x| (x - want.as_f64().unwrap()).abs() <= tolerance)
            } else {
                got == want
            };
            ensure!(pass, "different {name}: {got} vs {want}");
        }
        Ok(())
    }
}

fn model(dir: &Path, j: &Job) -> Result<PathBuf> {
    let seed = j.seed.context("missing model seed")?;
    Ok(Case {
        dataset: j.dataset,
        engine: j.engine,
        seed,
        shared: false,
    }
    .model(dir))
}

fn measure(models: &Path) -> Result<PathBuf> {
    let out = crate::output_dir("weighted-evaluation.")?;
    println!("Saving weighted evaluation in {}", out.display());
    let refs = jobs::prepare(Some(&out))?;
    let cli = crate::artifact("tabrivet", &["--release", "--no-default-features"])?;
    let cli_sha256 = digest(&cli)?;
    let mut files = BTreeMap::new();
    let mut inputs = BTreeMap::new();
    for r in &refs {
        let j = &r.job;
        let input = jobs::input_path(&out, j.dataset, &j.split, j.copies);
        inputs.insert(input, j.input_sha256.clone());
        if r.job.source == Source::Model {
            let path = model(models, &r.job)?;
            if !files.contains_key(&path) {
                files.insert(path.clone(), digest(&path)?);
            }
        }
    }
    ensure!(files.len() == 9 && inputs.len() == 9);
    // Plain evaluate has no input or model identity in its JSON. Check
    // the exact files around the entire sequence, outside all measurements.
    for (path, hash) in &inputs {
        ensure!(digest(path)? == *hash, "different scoring input");
    }
    let mut processes = Vec::with_capacity(refs.len());
    for r in refs {
        let j = &r.job;
        let input = jobs::input_path(&out, j.dataset, &j.split, j.copies);
        let mut command = Command::new(&cli);
        match j.source {
            Source::Csv => {
                command
                    .arg("score-predictions")
                    .arg(&input)
                    .args(["--target", j.dataset.target(), "--scores"])
                    .arg(jobs::scores_path(&out, &j.source_sha256));
                if j.dataset.classes() == 0 {
                    command.args(["--prediction", "prediction"]);
                } else {
                    command
                        .arg("--classes")
                        .arg(j.dataset.classes().to_string());
                }
            }
            Source::Model => {
                command
                    .arg("evaluate")
                    .arg(model(models, j)?)
                    .arg(&input)
                    .args(["--threads", "1", "--batch-size", "512", "--device", "cpu"]);
            }
        }
        if j.equal {
            command.args(["--weight-column", WEIGHT]);
        }
        let (process, report) = atlas::worker(&command)?;
        let obs = Observation {
            job: j.clone(),
            peak_rss_mib: process.peak_rss_bytes.map(mib),
            process,
            report,
        };
        obs.check(&r).with_context(|| format!("{j:?}"))?;
        processes.push(obs);
    }
    for (path, hash) in files.into_iter().chain(inputs) {
        ensure!(
            digest(&path)? == hash,
            "{} changed during scoring",
            path.display()
        );
    }
    ensure!(digest(&cli)? == cli_sha256, "different scoring binary");
    let archive = Archive {
        version: 1,
        protocol_sha256: PROTOCOL.into(),
        ensemble_sha256: super::AUDITED.into(),
        cli_sha256,
        processes,
    };
    save(&out.join(FILE), &serde_json::to_value(archive)?)?;
    Ok(out)
}

#[derive(Serialize)]
struct Quality {
    dataset: Dataset,
    split: &'static str,
    engine: Engine,
    primary: &'static str,
    equal: bool,
    indices: [usize; 4],
    mean_of_scores: BTreeMap<&'static str, f64>,
}

// Compare the same two fitted seeds twice. Breaking a tie does not count
// as a reversal. Values are the original scores, never display roundings.
fn seed_reversals(records: &[Observation], quality: &[Quality]) -> Result<Vec<Value>> {
    let mut changes = vec![];
    for [rows, equal] in quality.as_chunks::<2>().0 {
        ensure!(
            !rows.equal
                && equal.equal
                && rows.dataset == equal.dataset
                && rows.engine == equal.engine
                && rows.split == equal.split
        );
        for &key in rows.mean_of_scores.keys() {
            let higher = matches!(key, "accuracy" | "macro_f1" | "r2");
            for (i, j) in [(0, 1), (0, 2), (1, 2)] {
                let scores = [rows, equal]
                    .map(|q| [i, j].map(|k| records[q.indices[k]].report[key].as_f64().unwrap()));
                let [a, b] = scores.map(|[x, y]| if higher { x - y } else { y - x });
                if a * b < 0. {
                    let seeds = [SEEDS[i], SEEDS[j]];
                    changes.push(json!({"dataset":rows.dataset, "split":rows.split,
                        "engine":rows.engine, "metric":key, "higher":higher, "seeds":seeds,
                        "rows":scores[0],"equal":scores[1],"winner_rows":seeds[usize::from(a < 0.)],
                        "winner_equal":seeds[usize::from(b < 0.)]}));
                }
            }
        }
    }
    Ok(changes)
}

fn summary(records: &[Observation]) -> Result<Value> {
    let mut quality = Vec::new();
    let mut costs = Vec::new();
    for dataset in super::DATASETS {
        for split in super::scoring_splits(true) {
            for engine in super::engines(true) {
                for equal in [false, true] {
                    let rows: Vec<_> = records
                        .iter()
                        .enumerate()
                        .filter(|(_, r)| {
                            let j = &r.job;
                            j.dataset == dataset
                                && j.split == split
                                && j.engine == engine
                                && j.source == Source::Csv
                                && j.equal == equal
                                && j.copies == 1
                        })
                        .collect();
                    ensure!(
                        rows.iter()
                            .map(|(_, r)| r.job.seed)
                            .eq(SEEDS.map(Some).into_iter().chain([None]))
                    );
                    let mut mean_of_scores = BTreeMap::new();
                    for key in if dataset == Dataset::Airfoil {
                        ["rmse", "mae", "r2"]
                    } else {
                        ["log_loss", "accuracy", "macro_f1"]
                    } {
                        let value = rows[..3]
                            .iter()
                            .map(|(_, r)| r.report[key].as_f64().unwrap())
                            .sum::<f64>()
                            / 3.;
                        mean_of_scores.insert(key, value);
                    }
                    let indices = std::array::from_fn(|i| rows[i].0);
                    quality.push(Quality {
                        dataset,
                        engine,
                        split,
                        primary: dataset.primary(),
                        equal,
                        indices,
                        mean_of_scores,
                    });
                }
            }
        }
        for source in [Source::Model, Source::Csv] {
            let mut pairs = Vec::new();
            for round in 1..=6 {
                let [row, equal] = [false, true].map(|equal| {
                    records
                        .iter()
                        .find(|r| {
                            let j = &r.job;
                            j.dataset == dataset
                                && j.source == source
                                && j.round == Some(round)
                                && j.equal == equal
                        })
                        .context("missing timing pair")
                });
                pairs.push([row?, equal?]);
            }
            let pairs: [[&Observation; 2]; 6] = pairs.try_into().ok().context("missing rounds")?;
            let metric = |read: fn(&Observation) -> Option<f64>| {
                let rows: Option<Vec<_>> = pairs
                    .iter()
                    .map(|&[a, b]| Some([read(a)?, read(b)?]))
                    .collect();
                rows.map(|v| trials::metric(v.try_into().unwrap(), false))
            };
            costs.push(
                json!({"dataset":dataset,"source":source,"rows":pairs[0][0].report["rows"],
                "wall_ms":metric(|r| Some(r.process.wall_seconds*1000.)),
                "operation_ms":metric(|r| r.report["elapsed_seconds"].as_f64().map(|x|x*1000.)),
                "peak_bytes":metric(|r| r.process.peak_rss_bytes.map(|b| b as f64)),
                "peak_mib":metric(|r| r.peak_rss_mib)}),
            );
        }
    }
    let reversals = seed_reversals(records, &quality)?;
    Ok(json!({"quality":quality,"seed_reversals":reversals,"costs":costs}))
}

pub(in crate::compare) fn verified(root: &Path) -> Result<Value> {
    let path = root.join(FILE);
    if root == Path::new(RESULTS) {
        ensure!(
            digest(&path)? == AUDITED,
            "changed weighted evaluation archive"
        );
    }
    let archive: Archive = document(&path)?;
    let refs = jobs::prepare(None)?;
    ensure!(
        archive.version == 1
            && archive.protocol_sha256 == PROTOCOL
            && archive.ensemble_sha256 == super::AUDITED
            && valid_hash(&archive.cli_sha256)
            && archive.processes.len() == refs.len(),
        "changed weighted evaluation study"
    );
    for (obs, r) in archive.processes.iter().zip(&refs) {
        obs.check(r).with_context(|| format!("{:?}", r.job))?;
    }
    let mut result = summary(&archive.processes)?;
    result["archive"] = serde_json::to_value(archive)?;
    Ok(result)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => measure(&args.ensemble.context("missing --ensemble")?)?,
    };
    let result = verified(&dir)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(());
    }
    println!(
        "Rows vs equal groups · seed 42 / mean score / score of mean · RMSE (dB) or log loss ↓"
    );
    for q in result["quality"].as_array().unwrap() {
        let key = q["primary"].as_str().unwrap();
        let scores = |i: usize| {
            let index = q["indices"][i].as_u64().unwrap() as usize;
            result["archive"]["processes"][index]["report"][key]
                .as_f64()
                .unwrap()
        };
        let mode = MODES[usize::from(q["equal"] == true)];
        println!(
            "{} · {} · {} · {mode} · {key} {:.6} / {:.6} / {:.6}",
            q["dataset"].as_str().unwrap(),
            q["split"].as_str().unwrap(),
            q["engine"].as_str().unwrap(),
            scores(0),
            q["mean_of_scores"][key].as_f64().unwrap(),
            scores(3)
        );
    }
    for r in result["seed_reversals"].as_array().unwrap() {
        println!(
            "{} · {} · {} · {} {} · winning seed {} → {}",
            r["dataset"].as_str().unwrap(),
            r["split"].as_str().unwrap(),
            r["engine"].as_str().unwrap(),
            r["metric"].as_str().unwrap(),
            if r["higher"] == true { "↑" } else { "↓" },
            r["winner_rows"],
            r["winner_equal"]
        );
    }
    println!("Validation ×64 · rows → equal · medians and median change over six pairs");
    for c in result["costs"].as_array().unwrap() {
        let show = |metric: &str, key: &str| {
            c[metric][key]
                .as_f64()
                .map_or_else(|| "—".into(), |x| format!("{x:.3}"))
        };
        println!(
            "{} · {} · {} rows · wall ms ↓ {} → {} (paired Δ {}) · peak MiB ↓ {} → {} (paired Δ {})",
            c["dataset"].as_str().unwrap(),
            c["source"].as_str().unwrap(),
            c["rows"],
            show("wall_ms", "previous"),
            show("wall_ms", "current"),
            show("wall_ms", "paired_delta"),
            show("peak_mib", "previous"),
            show("peak_mib", "current"),
            show("peak_mib", "paired_delta")
        );
    }
    Ok(())
}
