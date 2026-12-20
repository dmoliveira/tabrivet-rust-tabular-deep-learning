//! Paired retail sweeps. Each worker constructs and evaluates all five
//! graphs. Only the way it obtains the four smaller graphs may change.
use super::{
    digest, read_json,
    report::median,
    save,
    trials::{self, Trial},
    valid_hash,
};
use crate::replay::timed;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

#[derive(clap::Args)]
pub struct Args {
    /// Also measure a larger prepared catalog, e.g. data/shopping/retail-full.
    #[arg(long, conflicts_with = "archive", value_parser = crate::datasets::input_path())]
    expanded: Option<PathBuf>,
    /// Read the two recorded catalogs without loading any workers.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-graph-sweep.json";
const MODES: &[&str] = &["rebuild", "reuse"];
const METHODS: [&str; 2] = ["cosine", "votes"];
const LIMITS: [u32; 5] = [50, 20, 10, 5, 1];

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: Trial,
    graph_seconds: [f64; 5],
    total_seconds: f64,
}

#[derive(Serialize, Deserialize)]
struct Case {
    catalog_sha256: String,
    events_sha256: String,
    report: Value,
    trials: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    worker_sha256: String,
    cases: Vec<Case>,
}

fn measure(bin: &Path, dir: &Path, method: &str) -> Result<Case> {
    let identity = || -> Result<_> {
        Ok((
            digest(&dir.join("catalog.csv"))?,
            digest(&dir.join("events.csv"))?,
        ))
    };
    let hashes = identity()?;
    let mut control = None;
    let mut samples = Vec::new();
    for (round, mode) in trials::schedule(MODES) {
        let mut cmd = Command::new(bin);
        cmd.arg("--data")
            .arg(dir)
            .args(["--method", method, "--strategy", mode, "--json"]);
        let mut job = timed(&cmd, None, 0)?;
        let mut report = job["result"].take();
        let fields = report.as_object_mut().context("missing sweep report")?;
        let mut take = |key: &str| fields.remove(key).with_context(|| format!("missing {key}"));
        ensure!(take("strategy")? == mode, "wrong sweep strategy");
        let sample = Sample {
            trial: Trial::new(round, mode, &job)?,
            graph_seconds: serde_json::from_value(take("graph_seconds")?)?,
            total_seconds: serde_json::from_value(take("total_seconds")?)?,
        };
        take("peak_rss_bytes")?;
        take("peak_rss_mib")?;
        ensure!(
            report == *control.get_or_insert_with(|| report.clone()),
            "{method} {mode} changed a graph, pool or validation report in round {round}"
        );
        if round > 0 {
            samples.push(sample);
        }
    }
    ensure!(
        identity()? == hashes,
        "catalog or events changed during sweep"
    );
    Ok(Case {
        catalog_sha256: hashes.0,
        events_sha256: hashes.1,
        report: control.context("missing control")?,
        trials: samples,
    })
}

pub(super) struct Comparison {
    pub report: Value,
    pub graph_ms: [f64; 2],
    pub wall_ms: [f64; 2],
    pub peak_mib: [Option<f64>; 2],
    pub change_ms: f64,
    pub faster: usize,
}

impl Case {
    fn check(&self, method: &str) -> Result<()> {
        let r = &self.report;
        let steps = r["steps"].as_array().context("missing graph steps")?;
        ensure!(
            r["method"] == method
                && r["validation_days"] == json!([243, 304])
                && r["pool"] == 50
                && steps.len() == LIMITS.len()
                && valid_hash(&self.catalog_sha256)
                && valid_hash(&self.events_sha256),
            "invalid graph sweep"
        );
        let width = r["history"]["columns"]
            .as_u64()
            .context("missing catalog size")?;
        ensure!(
            (1..=u64::from(u32::MAX)).contains(&width),
            "invalid catalog size"
        );
        let mut previous = u64::MAX;
        for (step, limit) in steps.iter().zip(LIMITS) {
            let edges = step["graph"]["nonzero"]
                .as_u64()
                .context("missing edge count")?;
            ensure!(
                step["links"] == limit
                    && edges <= previous
                    && edges <= width * u64::from(limit)
                    && step["graph"]["rows"] == width
                    && step["graph"]["columns"] == width
                    && step["candidates"]["columns"] == width
                    && step["candidates"]["rows"] == r["history"]["rows"]
                    && step["candidates"]["nonzero"] == step["validation"]["rows"]
                    && step["validation"]["at_k"][0]["k"] == 10
                    && step["validation"]["at_k"][1]["k"] == 50
                    && ["graph_sha256", "candidates_sha256"]
                        .iter()
                        .all(|k| step[k].as_str().is_some_and(valid_hash)),
                "unexpected {method} graph or pool at {limit} links"
            );
            previous = edges;
        }
        Ok(())
    }

    fn summary(self) -> Result<Comparison> {
        let times: Vec<_> = self.trials.iter().map(|s| s.trial.clone()).collect();
        trials::check(&times, trials::schedule(MODES))?;
        let mut graph = [Vec::new(), Vec::new()];
        for (sample, (_, mode)) in self.trials.iter().zip(trials::schedule(MODES).skip(2)) {
            let total = sample.graph_seconds.iter().sum::<f64>();
            ensure!(
                sample.graph_seconds.iter().all(|&t| t > 0.)
                    && total <= sample.total_seconds
                    && sample.total_seconds <= sample.trial.wall_seconds(),
                "invalid sweep duration"
            );
            graph[usize::from(mode == "reuse")].push(1000. * total);
        }
        let (a, peak_a) = trials::measurements(&times, MODES[0]).context("missing rebuild")?;
        let (b, peak_b) = trials::measurements(&times, MODES[1]).context("missing reuse")?;
        let (change_ms, faster) = trials::paired_ms(&times, MODES[0], MODES[1])?;
        Ok(Comparison {
            report: self.report,
            graph_ms: graph.map(|mut values| median(&mut values)),
            wall_ms: [a, b],
            peak_mib: [peak_a, peak_b],
            change_ms,
            faster,
        })
    }
}

pub(super) fn comparisons(dir: &Path, archive: bool) -> Result<Vec<Comparison>> {
    let study: Study = serde_json::from_value(read_json(&dir.join(FILE))?)?;
    ensure!(
        valid_hash(&study.worker_sha256) && matches!(study.cases.len(), 2 | 4),
        "missing graph sweep worker or cases"
    );
    for pair in study.cases.as_chunks::<2>().0 {
        ensure!(
            pair[0].catalog_sha256 == pair[1].catalog_sha256
                && pair[0].events_sha256 == pair[1].events_sha256
                && pair[0].report["history"] == pair[1].report["history"],
            "different graph inputs"
        );
        for (case, method) in pair.iter().zip(METHODS) {
            case.check(method)?;
        }
        // Both methods draw links from the same nonempty buyer intersections.
        // They can choose different neighbors but store the same number.
        for (i, limit) in LIMITS.iter().enumerate() {
            ensure!(
                pair[0].report["steps"][i]["graph"] == pair[1].report["steps"][i]["graph"],
                "different graph storage at {limit} links"
            );
        }
    }
    if archive {
        let old = read_json(&dir.join("native-peer-votes.json"))?;
        ensure!(study.cases.len() == 4, "missing second catalog");
        // The independent sort-and-sum check covered all 20 graphs, pools and
        // reports. Pin just those outputs, independent of timing and key layout.
        let reports: Vec<_> = study.cases.iter().map(|case| &case.report).collect();
        ensure!(
            crate::install::sha256(serde_json::to_vec(&reports)?.as_slice())?
                == "8702374dc5f5ff929e231a662e7225deba45673fdd9b0e14cfb2e248ce914893",
            "graph sweep outputs differ from the audited reports"
        );
        for (i, case) in study.cases.iter().enumerate() {
            let prev = &old["retail"][i / 2];
            let baseline = &prev["outputs"][["sparse", "votes"][i % 2]];
            let report = &case.report;
            ensure!(
                prev["catalog_sha256"] == case.catalog_sha256
                    && prev["events_sha256"] == case.events_sha256
                    && report["history"] == baseline["history"]
                    && [
                        "graph",
                        "candidates",
                        "graph_sha256",
                        "candidates_sha256",
                        "validation",
                        "exposure"
                    ]
                    .iter()
                    .all(|k| report["steps"][0][k] == baseline[k]),
                "50-link control changed"
            );
        }
    }
    study.cases.into_iter().map(Case::summary).collect()
}

pub fn run(args: Args) -> Result<()> {
    let dir = if args.archive {
        "benchmarks/results".into()
    } else {
        let bin = crate::artifact("graph_sweep", &["--release", "--no-default-features"])?;
        let worker_sha256 = digest(&bin)?;
        let mut cases = Vec::new();
        for data in [Some(Path::new("examples/retail")), args.expanded.as_deref()]
            .into_iter()
            .flatten()
        {
            for method in METHODS {
                cases.push(measure(&bin, data, method)?);
            }
        }
        ensure!(worker_sha256 == digest(&bin)?, "sweep worker changed");
        let out = crate::output_dir("graph-sweep.")?;
        save(
            &out.join(FILE),
            &serde_json::to_value(Study {
                worker_sha256,
                cases,
            })?,
        )?;
        out
    };
    for c in comparisons(&dir, args.archive)? {
        let data = c.report;
        println!(
            "{} products · {} · rebuild → reuse",
            data["history"]["columns"],
            data["method"].as_str().context("method")?
        );
        println!(
            "Graph ms ↓ {:.3} → {:.3} · wall ms ↓ {:.3} → {:.3} · paired {:+.3} ms · faster {}/6 · peak MiB ↓ {} → {}",
            c.graph_ms[0],
            c.graph_ms[1],
            c.wall_ms[0],
            c.wall_ms[1],
            c.change_ms,
            c.faster,
            trials::format_mib(c.peak_mib[0]),
            trials::format_mib(c.peak_mib[1])
        );
        println!("Links   CSR bytes ↓   Recall@50 ↑   NDCG@10 ↑   Distinct@10");
        for step in data["steps"].as_array().context("steps")? {
            println!(
                "{:>5} {:>13} {:>12.2}% {:>11.5} {:>13}",
                step["links"].as_u64().context("links")?,
                step["graph"]["sparse_bytes"].as_u64().context("storage")?,
                100. * step["validation"]["at_k"][1]["recall"]
                    .as_f64()
                    .context("recall")?,
                step["validation"]["ndcg_at_10"].as_f64().context("NDCG")?,
                step["exposure"][0]["distinct_items"]
                    .as_u64()
                    .context("exposure")?
            );
        }
    }
    println!("Verified {}", dir.display());
    Ok(())
}
