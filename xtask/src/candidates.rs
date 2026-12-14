//! Matched retrieval study. Each score layout runs once in each position.
use crate::{artifact, install::sha256, output_dir, ram_mib, replay::timed};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs::File, path::Path, process::Command};

const METHODS: [&str; 3] = ["dense", "stream", "sparse"];

#[derive(Serialize, Deserialize)]
pub struct Study {
    pub catalog_sha256: String,
    pub events_sha256: String,
    pub worker_sha256: String,
    pub results: Vec<Retrieval>,
}

#[derive(Serialize, Deserialize)]
pub struct Retrieval {
    pub report: Value,
    trials: Vec<Trial>,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    round: usize,
    method: String,
    search_seconds: f64,
    total_seconds: f64,
    wall_seconds: f64,
    peak_rss_bytes: Option<u64>,
    peak_at_exit_bytes: Option<u64>,
}

pub struct Median {
    pub method: &'static str,
    pub search_seconds: f64,
    pub wall_seconds: f64,
    pub peak_bytes: Option<u64>,
}

impl Retrieval {
    pub fn medians(&self) -> Result<Vec<Median>> {
        ensure!(
            self.trials.len() == 9,
            "expected three rounds of three methods"
        );
        for (i, t) in self.trials.iter().enumerate() {
            ensure!(
                t.round == i / 3 + 1
                    && t.method == METHODS[(i / 3 + i) % 3]
                    && t.search_seconds > 0.
                    && t.search_seconds <= t.total_seconds
                    && t.total_seconds <= t.wall_seconds
                    && t.peak_at_exit_bytes != Some(0)
                    && t.peak_rss_bytes != Some(0),
                "invalid candidate trial {i}"
            );
        }
        let mut summaries = Vec::new();
        for method in METHODS {
            let rows = self.trials.iter().filter(|r| r.method == method);
            let median = |f: fn(&Trial) -> f64| {
                let mut values = rows.clone().map(f).collect::<Vec<_>>();
                values.sort_unstable_by(f64::total_cmp);
                values[1]
            };
            // Use the same counter for all three rounds, even if a reading is missing.
            let peak = |f: fn(&Trial) -> Option<u64>| {
                let mut values = rows.clone().map(f).collect::<Option<Vec<_>>>()?;
                values.sort_unstable();
                Some(values[1])
            };
            summaries.push(Median {
                method,
                search_seconds: median(|t| t.search_seconds),
                wall_seconds: median(|t| t.wall_seconds),
                peak_bytes: peak(|t| t.peak_at_exit_bytes).or_else(|| peak(|t| t.peak_rss_bytes)),
            });
        }
        Ok(summaries)
    }
}

pub fn run(data: &Path) -> Result<()> {
    let inputs = || -> Result<_> {
        Ok((
            sha256(File::open(data.join("catalog.csv"))?)?,
            sha256(File::open(data.join("events.csv"))?)?,
        ))
    };
    let (catalog_sha256, events_sha256) = inputs()?;
    let bin = artifact("candidates", &["--release", "--no-default-features"])?;
    let mut study = Study {
        catalog_sha256,
        events_sha256,
        worker_sha256: sha256(File::open(&bin)?)?,
        results: Vec::new(),
    };
    for k in [10, 50] {
        let mut reference = None;
        let mut trials = Vec::new();
        for round in 0..3 {
            let mut order = METHODS;
            order.rotate_left(round);
            for method in order {
                let mut cmd = Command::new(&bin);
                cmd.arg("--data")
                    .arg(data)
                    .args(["--method", method, "--top-k", &k.to_string()]);
                let mut job = timed(&cmd, None, 0)?;
                let mut output = job["result"].take();
                let report = output.as_object_mut().context("missing candidate report")?;
                ensure!(
                    report["method"] == method && report["top_k"] == k,
                    "wrong candidate job"
                );
                trials.push(Trial {
                    round: round + 1,
                    method: method.into(),
                    search_seconds: report["search_seconds"]
                        .as_f64()
                        .context("missing retrieval time")?,
                    total_seconds: report["total_seconds"]
                        .as_f64()
                        .context("missing total time")?,
                    wall_seconds: job["wall_seconds"].as_f64().context("missing wall time")?,
                    peak_rss_bytes: report["peak_rss_bytes"].as_u64(),
                    peak_at_exit_bytes: if cfg!(any(target_os = "macos", target_os = "linux")) {
                        job["peak_rss_bytes"].as_u64()
                    } else {
                        None
                    },
                });
                for key in [
                    "method",
                    "search_seconds",
                    "total_seconds",
                    "peak_rss_bytes",
                    "peak_rss_mib",
                ] {
                    report.remove(key);
                }
                ensure!(
                    reference.get_or_insert_with(|| output.clone()) == &output,
                    "candidate IDs, scores or validation counts changed for {method} at {k}"
                );
            }
        }
        let result = Retrieval {
            report: reference.context("missing candidates")?,
            trials,
        };
        let report = &result.report;
        println!(
            "Top {k} · {} products · {} candidates · recall ↑ {:.2}%",
            report["items"]["rows"],
            report["candidates"]["nonzero"],
            100. * report["validation"]["recall"]
                .as_f64()
                .context("missing recall")?
        );
        for m in result.medians()? {
            println!(
                "{:>6} · search {:.2} ms · wall {:.2} ms · peak {}",
                m.method,
                1000. * m.search_seconds,
                1000. * m.wall_seconds,
                ram_mib(&json!(m.peak_bytes))
            );
        }
        study.results.push(result);
    }
    let (catalog, events) = inputs()?;
    ensure!(
        catalog == study.catalog_sha256
            && events == study.events_sha256
            && sha256(File::open(&bin)?)? == study.worker_sha256,
        "candidate inputs or worker changed"
    );
    let path = output_dir("candidates.")?.join("study.json");
    serde_json::to_writer_pretty(File::create_new(&path)?, &study)?;
    println!(
        "Matched all IDs and scores across 18 processes. Trials: {}",
        path.display()
    );
    Ok(())
}
