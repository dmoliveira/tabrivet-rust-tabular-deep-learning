//! Every call ranks one complete validation query. Preserve all durations
//! and replay every candidate score and selected index outside the timer.
use super::{super::Worker, CALLS, Case, Dataset, Method, Plan, Study, digest, methods, trace};
use crate::{
    compare::{
        atlas::{Timing, worker},
        stats::summarize,
    },
    install::sha256,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fs, io::Read, path::Path};

fn count(d: Dataset) -> usize {
    if d == Dataset::Restaurants { 28 } else { 128 }
}

pub(super) fn prefix(dir: &Path, d: Dataset, write: bool) -> Result<String> {
    let mut groups = vec![0; count(d) * 4];
    fs::File::open(dir.join("validation.groups"))?.read_exact(&mut groups)?;
    let rows: usize = groups
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&n| u32::from_le_bytes(n) as usize)
        .sum();
    ensure!((count(d)..=count(d) * 294).contains(&rows));
    let mut x = vec![0; rows * d.width() * 4];
    fs::File::open(dir.join("input.f32"))?.read_exact(&mut x)?;
    for (name, bytes) in [("prefix.groups", &groups), ("prefix.f32", &x)] {
        let path = dir.join(name);
        if write {
            fs::write(&path, bytes)?;
        }
        ensure!(fs::read(path)? == *bytes, "different query prefix");
    }
    sha256(groups.as_slice().chain(x.as_slice()))
}

fn schedule(d: Dataset, trees: bool) -> Vec<(usize, Case)> {
    let mut list: Vec<_> = methods(trees).collect();
    let mut cases = Vec::new();
    for round in 1..=3 {
        for &method in &list {
            cases.push((
                round,
                Case {
                    dataset: d,
                    method,
                    seed: 42,
                },
            ));
        }
        list.rotate_left(1);
    }
    cases
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Samples {
    round: usize,
    case: Case,
    model_sha256: String,
    prefix_sha256: String,
    warmup: usize,
    queries: usize,
    process: Timing,
    load_ns: u64,
    first_ns: u64,
    wall_ns: u64,
    ns: Vec<u64>,
    predictions: Vec<f64>,
}

pub(super) fn run(
    root: &Path,
    study: &Study,
    native: &Worker,
    tree: Option<&Worker>,
) -> Result<String> {
    let file = root.join(CALLS);
    let mut writer = trace::Writer::new(&file)?;
    for ex in &study.experiments {
        let d = ex.dataset;
        let dir = root.join(d.key());
        let queries = count(d);
        for (round, case) in schedule(d, study.trees()) {
            let mut cmd = if case.method == Method::XGBoost {
                let mut cmd = tree.context("missing XGBoost")?.command();
                cmd.arg("time");
                cmd
            } else {
                let mut cmd = native.command();
                cmd.arg("--transformed");
                cmd
            };
            let model = case.model(root);
            let model_sha256 = digest(&model)?;
            ensure!(model_sha256 == ex.fit(case.method, 42)?.model_sha256);
            let (process, mut reply) = worker(
                cmd.arg(model)
                    .arg(dir.join("prefix.f32"))
                    .args([d.width(), queries, 0, 1, 256, 4096].map(|n| n.to_string()))
                    .arg("--groups")
                    .arg(dir.join("prefix.groups")),
            )?;
            writer.line(&Samples {
                case,
                round,
                model_sha256,
                prefix_sha256: ex.prefix_sha256.clone(),
                queries,
                warmup: 256,
                process,
                load_ns: reply["load_ns"].as_u64().context("missing load time")?,
                first_ns: reply["first_ns"]
                    .as_u64()
                    .context("missing first request")?,
                wall_ns: reply["wall_ns"].as_u64().context("missing request time")?,
                ns: serde_json::from_value(reply["ns"].take())?,
                predictions: serde_json::from_value(reply["predictions"].take())?,
            })?;
        }
    }
    writer.finish(&file)
}

#[derive(Clone, Copy, Serialize)]
pub(in crate::compare) struct Trial {
    #[serde(skip)]
    pub case: Case,
    pub peak: Option<u64>,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub rate: f64,
}

pub(super) fn verify(root: &Path, study: &Study, scores: &[trace::Scores]) -> Result<Vec<Trial>> {
    let mut reader = trace::Reader::open(&root.join(CALLS), &study.calls_sha256)?;
    let mut trials = Vec::new();
    for (ex, score) in study.experiments.iter().zip(scores) {
        for (round, case) in schedule(ex.dataset, study.trees()) {
            let mut s: Samples = reader.next(None)?;
            s.process.check()?;
            ensure!(
                s.round == round
                    && s.case == case
                    && s.model_sha256 == ex.fit(case.method, 42)?.model_sha256
                    && s.prefix_sha256 == ex.prefix_sha256
                    && s.warmup == 256
                    && s.queries == count(ex.dataset)
                    && s.load_ns > 0
                    && s.first_ns > 0
                    && s.ns.len() == 4096
                    && !s.ns.contains(&0)
                    && (s.wall_ns as f64 + s.load_ns as f64 + s.first_ns as f64)
                        <= s.process.wall_seconds * 1e9,
                "timing or schedule mismatch for {case:?}"
            );
            let reference = score
                .replies
                .get(&case.name())
                .context("missing validation prefix")?;
            ensure!(
                &s.predictions == reference,
                "serving prefix differs from validation for {case:?}"
            );
            let m = summarize(&mut s.ns, 1, s.wall_ns)?;
            trials.push(Trial {
                case,
                peak: s.process.peak_rss_bytes,
                p50: m["p50_us"],
                p95: m["p95_us"],
                p99: m["p99_us"],
                rate: m["calls_per_second"],
            });
        }
    }
    reader.finish()?;
    Ok(trials)
}
