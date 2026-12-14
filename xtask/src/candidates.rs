//! Matched retail studies. Rotate the order of fresh worker processes each round.
use crate::{artifact, install::sha256, output_dir, ram_mib, replay::timed};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs::File, path::Path, process::Command};

const SEARCH: &[&str] = &["dense", "stream", "sparse"];
const RANK: &[&str] = &["csv", "direct", "sparse"];
const GRAPH: &[&str] = &["dense", "sparse"];
const HYBRID: &[&str] = &["text", "buyers", "hybrid"];
const INDEX: &[&str] = &["matrices", "serial", "parallel"];

#[derive(Clone, Copy)]
pub enum Job<'a> {
    Search,
    Rank(&'a Path),
    Graph,
    Hybrid,
    Index,
}

fn rounds(methods: &[&str]) -> usize {
    match methods {
        GRAPH => 5,
        INDEX => 9,
        _ => 3,
    }
}

#[derive(Serialize, Deserialize)]
pub struct Study {
    pub catalog_sha256: String,
    pub events_sha256: String,
    pub worker_sha256: String,
    pub results: Vec<Comparison>,
}

#[derive(Serialize, Deserialize)]
pub struct Comparison {
    pub report: Value,
    trials: Vec<Trial>,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    round: usize,
    method: String,
    #[serde(flatten)]
    step: Step,
    total_seconds: f64,
    wall_seconds: f64,
    peak_rss_bytes: Option<u64>,
    peak_at_exit_bytes: Option<u64>,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(untagged)]
enum Step {
    Search { search_seconds: f64 },
    Rank { rank_seconds: f64, csv_bytes: u64 },
    Graph { graph_seconds: f64 },
    Retrieve { retrieve_seconds: f64 },
    Index(IndexTimes),
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct IndexTimes {
    threads: usize,
    build_seconds: f64,
    first_seconds: f64,
    reused_seconds: [f64; 3],
}

impl IndexTimes {
    fn reused(self) -> f64 {
        let mut times = self.reused_seconds;
        times.sort_unstable_by(f64::total_cmp);
        times[1]
    }
}

impl Step {
    fn methods(self) -> &'static [&'static str] {
        match self {
            Self::Search { .. } => SEARCH,
            Self::Rank { .. } => RANK,
            Self::Graph { .. } => GRAPH,
            Self::Retrieve { .. } => HYBRID,
            Self::Index(_) => INDEX,
        }
    }

    fn seconds(self) -> f64 {
        match self {
            Self::Search { search_seconds } => search_seconds,
            Self::Rank { rank_seconds, .. } => rank_seconds,
            Self::Graph { graph_seconds } => graph_seconds,
            Self::Retrieve { retrieve_seconds } => retrieve_seconds,
            Self::Index(i) => i.build_seconds + i.first_seconds,
        }
    }
}

pub struct Median {
    pub method: &'static str,
    pub step_seconds: f64,
    pub wall_seconds: f64,
    pub peak_bytes: Option<u64>,
    pub csv_bytes: u64,
    pub index: Option<IndexMedian>,
}

pub struct IndexMedian {
    pub build_seconds: f64,
    pub first_seconds: f64,
    pub reused_seconds: f64,
}

impl Comparison {
    /// Published charts and the interactive manual both use exit peaks.
    /// A missing OS counter should not silently become a zero in the browser.
    pub fn published_medians(&self) -> Result<Vec<Median>> {
        ensure!(
            self.trials.iter().all(|t| t.peak_at_exit_bytes.is_some()),
            "published comparison needs exit RAM for each trial"
        );
        self.medians()
    }

    pub fn medians(&self) -> Result<Vec<Median>> {
        let first = self.trials.first().context("missing retail trials")?.step;
        let methods = first.methods();
        let n = methods.len();
        let rounds = rounds(methods);
        ensure!(
            self.trials.len() == rounds * n,
            "expected {rounds} rounds of {n} methods"
        );
        let csv_bytes = match first {
            Step::Rank { csv_bytes, .. } => {
                ensure!(csv_bytes > 0, "missing CSV byte count");
                csv_bytes
            }
            _ => 0,
        };
        for (i, t) in self.trials.iter().enumerate() {
            if let Step::Index(m) = t.step {
                ensure!(
                    m.threads == if t.method == "parallel" { 4 } else { 1 }
                        && m.build_seconds > 0.
                        && m.first_seconds > 0.
                        && m.reused_seconds.iter().all(|&v| v > 0.)
                        && t.step.seconds() + m.reused_seconds.iter().sum::<f64>()
                            <= t.total_seconds,
                    "invalid index timings or thread count at trial {i}"
                );
            }
            if let Step::Rank {
                csv_bytes: bytes, ..
            } = t.step
            {
                ensure!(
                    bytes == if t.method == "csv" { csv_bytes } else { 0 },
                    "inconsistent CSV footprint"
                );
            }
            ensure!(
                t.step.methods() == methods
                    && t.round == i / n + 1
                    && t.method == methods[(i / n + i) % n]
                    && t.step.seconds() > 0.
                    && t.step.seconds() <= t.total_seconds
                    && t.total_seconds <= t.wall_seconds
                    && t.peak_at_exit_bytes != Some(0)
                    && t.peak_rss_bytes != Some(0),
                "invalid candidate trial {i}"
            );
        }
        let mut summaries = Vec::new();
        for &method in methods {
            let rows = self.trials.iter().filter(|r| r.method == method);
            let median = |f: fn(&Trial) -> f64| {
                let mut values = rows.clone().map(f).collect::<Vec<_>>();
                values.sort_unstable_by(f64::total_cmp);
                values[rounds / 2]
            };
            // Use the same counter for all rounds, even if a reading is missing.
            let peak = |f: fn(&Trial) -> Option<u64>| {
                let mut values = rows.clone().map(f).collect::<Option<Vec<_>>>()?;
                values.sort_unstable();
                Some(values[rounds / 2])
            };
            let index = if methods == INDEX {
                let stat = |f: fn(IndexTimes) -> f64| {
                    let mut v: Vec<_> = rows
                        .clone()
                        .map(|t| match t.step {
                            Step::Index(m) => f(m),
                            _ => unreachable!("checked method set"),
                        })
                        .collect();
                    v.sort_unstable_by(f64::total_cmp);
                    v[rounds / 2]
                };
                Some(IndexMedian {
                    build_seconds: stat(|m| m.build_seconds),
                    first_seconds: stat(|m| m.first_seconds),
                    reused_seconds: stat(IndexTimes::reused),
                })
            } else {
                None
            };
            summaries.push(Median {
                method,
                step_seconds: median(|t| t.step.seconds()),
                wall_seconds: median(|t| t.wall_seconds),
                peak_bytes: peak(|t| t.peak_at_exit_bytes).or_else(|| peak(|t| t.peak_rss_bytes)),
                csv_bytes: if method == "csv" { csv_bytes } else { 0 },
                index,
            });
        }
        Ok(summaries)
    }
}

/// Compare the hybrid with each individual source at identical per-shopper
/// lengths. Keep this extra evaluation out of the wall-time and RSS trials.
fn matched_lengths(bin: &Path, data: &Path, report: &Value) -> Result<Value> {
    let output = Command::new(bin)
        .arg("--data")
        .arg(data)
        .arg("--start")
        .arg(report["start"].to_string())
        .arg("--match-lengths")
        .stderr(std::process::Stdio::inherit())
        .output()?;
    ensure!(output.status.success(), "failed length control");
    let mut check: Value = serde_json::from_slice(&output.stdout)?;
    let outcomes = &report["outcomes"];
    ensure!(
        check["window_sha256"] == report["window_sha256"] && check["outcome"] == outcomes["hybrid"],
        "length control used different inputs or rankings"
    );
    for source in ["text", "buyers"] {
        let reference = &outcomes[source];
        ensure!(
            reference["candidates_sha256"]
                .as_str()
                .is_some_and(|s| s.len() == 64)
                && outcomes["hybrid"]["inputs"][source] == reference["candidates_sha256"],
            "fusion did not receive the same {source} list"
        );
        for i in 0..2 {
            let actual = &check["controls"][source];
            let expected = &reference["quality"];
            ensure!(
                actual["ranking"]["at_k"][i]["returned"]
                    == expected["ranking"]["at_k"][i]["returned"]
                    && ["k", "returned", "lists_shorter_than_k"]
                        .iter()
                        .all(|&k| actual["exposure"][i][k] == expected["exposure"][i][k]),
                "different {source} list lengths"
            );
        }
    }
    Ok(check["controls"].take())
}

pub fn run(data: &Path, task: Job<'_>) -> Result<()> {
    let inputs = || -> Result<_> {
        Ok((
            sha256(File::open(data.join("catalog.csv"))?)?,
            sha256(File::open(data.join("events.csv"))?)?,
        ))
    };
    let (catalog_sha256, events_sha256) = inputs()?;
    let (example, methods, step, flag, field) = match task {
        Job::Search => ("candidates", SEARCH, "search", "--top-k", "top_k"),
        Job::Rank(_) => ("rerank", RANK, "rank", "--pool", "pool"),
        Job::Graph => ("related", GRAPH, "graph", "--neighbors", "neighbors"),
        Job::Hybrid => ("hybrid", HYBRID, "retrieve", "--start", "start"),
        Job::Index => ("index", INDEX, "build + first", "--start", "start"),
    };
    let ranking = matches!(task, Job::Rank(_));
    let hybrid = matches!(task, Job::Hybrid);
    let bin = artifact(example, &["--release", "--no-default-features"])?;
    let mut study = Study {
        catalog_sha256,
        events_sha256,
        worker_sha256: sha256(File::open(&bin)?)?,
        results: Vec::new(),
    };
    let cases: &[Option<usize>] = match task {
        Job::Hybrid => &[Some(121), Some(182), Some(243)],
        Job::Index => &[Some(243)],
        Job::Rank(_) => &[Some(10), Some(50), None],
        _ => &[Some(10), Some(50)],
    };
    for &k in cases {
        let mut reference = None;
        let mut outcomes = serde_json::Map::new();
        let mut trials = Vec::new();
        for round in 0..rounds(methods) {
            for position in 0..methods.len() {
                let method = methods[(position + round) % methods.len()];
                let mut cmd = Command::new(&bin);
                cmd.arg("--data").arg(data).args(["--method", method]);
                if let Job::Rank(path) = task {
                    cmd.arg(path);
                }
                if let Some(k) = k {
                    cmd.arg(flag).arg(k.to_string());
                }
                let mut job = timed(&cmd, None, 0)?;
                let mut output = job["result"].take();
                let timing: Step =
                    serde_json::from_value(output.clone()).context("missing step timing")?;
                let report = output.as_object_mut().context("missing candidate report")?;
                ensure!(
                    report["method"] == method
                        && timing.methods() == methods
                        && report.get(field) == Some(&json!(k)),
                    "wrong candidate job"
                );
                trials.push(Trial {
                    round: round + 1,
                    method: method.into(),
                    step: timing,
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
                    "rank_seconds",
                    "graph_seconds",
                    "retrieve_seconds",
                    "threads",
                    "build_seconds",
                    "first_seconds",
                    "reused_seconds",
                    "csv_bytes",
                    "total_seconds",
                    "peak_rss_bytes",
                    "peak_rss_mib",
                ] {
                    report.remove(key);
                }
                // Hybrid studies change the retrieval rule itself. The window
                // must match across methods, and each method must reproduce
                // its own IDs, scores, coverage and relevance in every round.
                if hybrid {
                    ensure!(
                        report.remove("controls") == Some(Value::Null),
                        "unexpected control in trial"
                    );
                    let outcome = report
                        .remove("outcome")
                        .context("missing retrieval outcome")?;
                    if let Some(expected) = outcomes.get(method) {
                        ensure!(expected == &outcome, "{method} changed at day {k:?}");
                    } else {
                        outcomes.insert(method.to_owned(), outcome);
                    }
                }
                ensure!(
                    reference.get_or_insert_with(|| output.clone()) == &output,
                    "IDs, scores or validation counts changed for {method} at {k:?}"
                );
            }
        }
        let mut report = reference.context("missing candidates")?;
        if hybrid {
            report["outcomes"] = Value::Object(outcomes);
            report["controls"] = matched_lengths(&bin, data, &report)?;
        }
        let result = Comparison { report, trials };
        let report = &result.report;
        if hybrid {
            println!(
                "Days {}..{} · {} histories · up to 50 candidates each",
                report["start"], report["end"], report["history"]["rows"]
            );
        } else if matches!(task, Job::Index) {
            let q = &report["quality"]["ranking"]["at_k"];
            println!(
                "{} shoppers · {} candidates · {} index bytes · recall@50 ↑ {:.2}% · NDCG@10 ↑ {:.4}",
                report["history"]["rows"],
                report["candidates"]["nonzero"],
                report["index_bytes"],
                100. * q[1]["recall"].as_f64().context("missing recall")?,
                q[0]["ndcg"].as_f64().context("missing NDCG")?
            );
        } else if matches!(task, Job::Graph) {
            let metrics = &report["validation"]["at_k"];
            println!(
                "{} neighbors · {} links · {} candidates · recall@10 ↑ {:.2}% · recall@50 ↑ {:.2}%",
                report["neighbors"],
                report["graph"]["nonzero"],
                report["candidates"]["nonzero"],
                100. * metrics[0]["recall"].as_f64().context("missing recall@10")?,
                100. * metrics[1]["recall"].as_f64().context("missing recall@50")?,
            );
        } else if ranking {
            let scores = &report["validation"]["at_k"][0];
            let pool = k.map_or_else(|| "all".into(), |n| n.to_string());
            println!(
                "Pool {pool} · {} network rows · recall@10 ↑ {:.2}% · NDCG@10 ↑ {:.4}",
                report["network_rows"],
                100. * scores["recall"].as_f64().context("missing recall")?,
                scores["ndcg"].as_f64().context("missing NDCG")?,
            );
        } else {
            println!(
                "Top {} · {} products · {} candidates · recall ↑ {:.2}%",
                report["top_k"],
                report["items"]["rows"],
                report["candidates"]["nonzero"],
                100. * report["validation"]["recall"]
                    .as_f64()
                    .context("missing recall")?
            );
        }
        for m in result.medians()? {
            if let Some(i) = &m.index {
                println!(
                    "{:>8} · build {:.2} ms · first {:.2} ms · reused {:.2} ms",
                    m.method,
                    1000. * i.build_seconds,
                    1000. * i.first_seconds,
                    1000. * i.reused_seconds
                );
            }
            if hybrid {
                let q = &report["outcomes"][m.method]["quality"];
                let scores = &q["ranking"]["at_k"];
                println!(
                    "{:>6} · recall@50 ↑ {:.2}% · NDCG@10 ↑ {:.4} · catalog@10 {:.2}%",
                    m.method,
                    100. * scores[1]["recall"].as_f64().context("missing recall")?,
                    scores[0]["ndcg"].as_f64().context("missing NDCG")?,
                    100. * q["exposure"][0]["catalog_coverage"]
                        .as_f64()
                        .context("missing coverage")?
                );
            }
            let files = if ranking {
                format!(" · CSV {} bytes", m.csv_bytes)
            } else {
                String::new()
            };
            println!(
                "{:>6} · {step} {:.2} ms · wall {:.2} ms · peak {}{files}",
                m.method,
                1000. * m.step_seconds,
                1000. * m.wall_seconds,
                ram_mib(&json!(m.peak_bytes))
            );
        }
        if hybrid {
            let matched = |source: &str| {
                report["controls"][source]["ranking"]["at_k"][1]["recall"]
                    .as_f64()
                    .context("missing matched recall")
            };
            println!(
                "Hybrid recall@50 ↑ at each shopper’s actual list length · text {:.2}% · buyers {:.2}%",
                100. * matched("text")?,
                100. * matched("buyers")?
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
    if ranking {
        let first = &study.results[0].report;
        ensure!(
            study.results.iter().all(|r| {
                [
                    "model_content_sha256",
                    "batch_size",
                    "products",
                    "validation_days",
                ]
                .iter()
                .all(|&key| r.report[key] == first[key])
            }),
            "model or ranking settings changed"
        );
    }
    let path = output_dir(&format!("{example}."))?.join("study.json");
    serde_json::to_writer_pretty(File::create_new(&path)?, &study)?;
    println!(
        "{} across {} timed processes. Trials: {}",
        if hybrid {
            "Matched windows, fusion inputs and repeated outputs"
        } else {
            "Matched all IDs and scores"
        },
        study.results.iter().map(|r| r.trials.len()).sum::<usize>(),
        path.display()
    );
    Ok(())
}
