//! Pick a repeat weight on two early windows. Compare the same grid with
//! and without caching scores. Reserved slots are a separate quality check.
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
    /// Also measure a prepared larger catalog, e.g. data/shopping/retail-full.
    #[arg(long, conflicts_with = "archive", value_parser = crate::datasets::input_path())]
    expanded: Option<PathBuf>,
    /// Check the recorded comparison without training or downloading data.
    #[arg(long)]
    archive: bool,
}

const FILE: &str = "native-repeats.json";
const MODES: &[&str] = &["fused", "cached"];
const WEIGHTS: [f32; 5] = [0., 0.1, 0.25, 0.5, 1.];
pub(super) const LABELS: [&str; 7] = [
    "Votes", "+ 0.1", "+ 0.25", "+ 0.5", "+ 1", "History", "1 in 3",
];

#[derive(Serialize, Deserialize)]
struct Sample {
    #[serde(flatten)]
    trial: Trial,
    retrieval_seconds: [f64; 3],
    total_seconds: f64,
}

#[derive(Serialize, Deserialize)]
struct Case {
    catalog_sha256: String,
    events_sha256: String,
    report: Value,
    cached_bytes: [u64; 3],
    trials: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    worker_sha256: String,
    cases: Vec<Case>,
}

fn measure(bin: &Path, dir: &Path) -> Result<Case> {
    let inputs = || -> Result<_> {
        Ok((
            digest(&dir.join("catalog.csv"))?,
            digest(&dir.join("events.csv"))?,
        ))
    };
    let hashes = inputs()?;
    let worker = |mode: &str| {
        let mut cmd = Command::new(bin);
        cmd.arg("--data")
            .arg(dir)
            .args(["--strategy", mode, "--json"]);
        cmd
    };
    let mut reference = None;
    let mut cached_bytes = None;
    let mut samples = vec![];
    for (round, mode) in trials::schedule(MODES) {
        let mut job = timed(&worker(mode), None, 0)?;
        let mut result = job["result"].take();
        ensure!(
            result["strategy"] == mode && result["reserved"].is_null(),
            "unexpected policy"
        );
        let report = result["study"].take();
        ensure!(
            !report.is_null() && *reference.get_or_insert_with(|| report.clone()) == report,
            "different scores, order or report in {mode} round {round}"
        );
        let sizes: [u64; 3] = serde_json::from_value(result["cached_bytes"].take())?;
        if mode == "cached" {
            ensure!(
                sizes == *cached_bytes.get_or_insert(sizes),
                "different cached product sizes"
            );
        } else {
            ensure!(sizes == [0; 3], "unexpected cached product");
        }
        if round > 0 {
            samples.push(Sample {
                trial: Trial::new(round, mode, &job)?,
                retrieval_seconds: serde_json::from_value(result["retrieval_seconds"].take())?,
                total_seconds: serde_json::from_value(result["total_seconds"].take())?,
            });
        }
    }
    let mut extra = super::invoke(worker("fused").args(["--reserve-every", "3"]))?;
    ensure!(
        extra["study"] == reference.context("missing control")? && extra["reserve_every"] == 3,
        "reserved slots changed weight selection or retrieval"
    );
    ensure!(hashes == inputs()?, "repeat study inputs changed");
    let mut report = extra["study"].take();
    report["reserve_every"] = extra["reserve_every"].take();
    report["reserved"] = extra["reserved"].take();
    Ok(Case {
        catalog_sha256: hashes.0,
        events_sha256: hashes.1,
        report,
        cached_bytes: cached_bytes.context("missing product sizes")?,
        trials: samples,
    })
}

pub(super) struct Comparison {
    pub report: Value,
    pub retrieval_ms: [f64; 2],
    pub wall_ms: [f64; 2],
    pub peak_mib: [Option<f64>; 2],
    pub cached_bytes: [u64; 3],
    pub paired_ms: f64,
    pub faster: usize,
}

impl Comparison {
    pub fn outcomes(&self) -> impl Iterator<Item = &Value> {
        self.report["windows"][2]["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| &r["outcome"])
            .chain([&self.report["reserved"]])
    }
}

fn validate(report: &Value) -> Result<()> {
    let windows = report["windows"].as_array().context("missing windows")?;
    ensure!(
        windows.len() == 3
            && report["links"] == 20
            && report["pool"] == 50
            && report["reserve_every"] == 3,
        "unexpected repeat settings"
    );
    let mut means = [0.; 6];
    let count = |v: &Value| v.as_u64().context("missing repeat count");
    for (i, (window, start)) in windows.iter().zip([121, 182, 243]).enumerate() {
        let rows = window["rows"].as_array().context("missing rows")?;
        ensure!(
            rows.len() == 6
                && window["days"] == json!([start, start + 61])
                && ["window_sha256", "graph_sha256"]
                    .iter()
                    .all(|k| window[k].as_str().is_some_and(valid_hash)),
            "incomplete repeat window {start}"
        );
        for (j, row) in rows.iter().enumerate() {
            ensure!(
                row["weight"] == json!(WEIGHTS.get(j))
                    && row.get("weight").is_some()
                    && row["candidates_sha256"].as_str().is_some_and(valid_hash),
                "unexpected grid"
            );
            if i < 2 {
                means[j] += ranking(&row["outcome"])["at_k"][1]["recall"]
                    .as_f64()
                    .context("missing recall")?
                    / 2.;
            }
        }
        for outcome in rows
            .iter()
            .map(|r| &r["outcome"])
            .chain((i == 2).then_some(&report["reserved"]))
        {
            let r = &outcome["report"];
            let scores = ranking(outcome);
            let c = &outcome["vs_votes_at_50"];
            let buyers = count(&scores["groups"])?
                .checked_sub(count(&scores["skipped_zero_gain"])?)
                .context("wrong buyer count")?;
            let primary = &rows[0]["outcome"]["report"];
            ensure!(
                outcome["ranked_sha256"].as_str().is_some_and(valid_hash)
                    && r["repeat_positives"] == primary["repeat_positives"]
                    && r["new_positives"] == primary["new_positives"]
                    && count(&r["repeat_positives"])?.checked_add(count(&r["new_positives"])?)
                        == Some(count(&scores["positive_rows"])?)
                    && count(&c["lost_all_new"])?
                        <= count(&primary["at_k"][1]["groups_with_new_hit"])?
                    && ["up", "same", "down"].iter().try_fold(0u64, |n, k| n
                        .checked_add(count(&c[k])?)
                        .context("buyer overflow"))?
                        == buyers,
                "inconsistent repeat outcomes"
            );
            for (j, k) in [10, 50].into_iter().enumerate() {
                let s = &r["at_k"][j];
                ensure!(
                    s["k"] == k
                        && scores["at_k"][j]["k"] == k
                        && count(&s["repeat_hits"])?.checked_add(count(&s["new_hits"])?)
                            == Some(count(&scores["at_k"][j]["hits"])?)
                        && count(&s["repeat_hits"])? <= count(&r["repeat_positives"])?
                        && count(&s["new_hits"])? <= count(&r["new_positives"])?,
                    "hits do not partition at {k}"
                );
            }
        }
    }
    let best = (1..WEIGHTS.len()).fold(
        0,
        |prior, j| if means[j] > means[prior] { j } else { prior },
    );
    ensure!(
        report["early_recall"] == json!(means) && report["chosen_weight"] == json!(WEIGHTS[best]),
        "selection must use only the two early windows"
    );
    Ok(())
}

fn ranking(outcome: &Value) -> &Value {
    &outcome["report"]["recommendations"]["ranking"]
}

impl Case {
    fn summary(self) -> Result<Comparison> {
        validate(&self.report)?;
        ensure!(
            self.cached_bytes
                .iter()
                .all(|&n| (1..=64 << 20).contains(&n)),
            "invalid cache sizes"
        );
        let times: Vec<_> = self.trials.iter().map(|s| s.trial.clone()).collect();
        trials::check(&times, trials::schedule(MODES))?;
        let mut retrieval = [vec![], vec![]];
        for (s, (_, mode)) in self.trials.iter().zip(trials::schedule(MODES).skip(2)) {
            let seconds = s.retrieval_seconds.iter().sum::<f64>();
            ensure!(
                s.retrieval_seconds.iter().all(|&t| t > 0.)
                    && seconds <= s.total_seconds
                    && s.total_seconds <= s.trial.wall_seconds(),
                "invalid repeat timing"
            );
            retrieval[usize::from(mode == "cached")].push(1000. * seconds);
        }
        let (a, peak_a) = trials::measurements(&times, MODES[0]).context("missing fused")?;
        let (b, peak_b) = trials::measurements(&times, MODES[1]).context("missing cached")?;
        let (paired_ms, faster) = trials::paired_ms(&times, MODES[0], MODES[1])?;
        Ok(Comparison {
            report: self.report,
            retrieval_ms: retrieval.map(|mut v| median(&mut v)),
            wall_ms: [a, b],
            peak_mib: [peak_a, peak_b],
            cached_bytes: self.cached_bytes,
            paired_ms,
            faster,
        })
    }
}

pub(super) fn comparisons(dir: &Path, archive: bool) -> Result<Vec<Comparison>> {
    let study: Study = serde_json::from_value(read_json(&dir.join(FILE))?)?;
    ensure!(
        valid_hash(&study.worker_sha256) && (1..=2).contains(&study.cases.len()),
        "invalid repeat study"
    );
    if archive {
        let hybrid = read_json(&dir.join("native-hybrid.json"))?;
        let sweep = read_json(&dir.join("native-graph-sweep.json"))?;
        ensure!(study.cases.len() == 2, "missing repeat catalog");
        // Independent full sorts checked scores and ordered IDs separately,
        // including reserved slots. Do not bind these controls to noisy times.
        let reports: Vec<_> = study.cases.iter().map(|case| &case.report).collect();
        ensure!(
            crate::install::sha256(serde_json::to_vec(&reports)?.as_slice())?
                == "a62528f1d2c910494b1ae76b90882a75de1f36c195623ab8b6d01c84d5f2fe7f",
            "repeat outputs differ from the audited reports"
        );
        for (i, case) in study.cases.iter().enumerate() {
            let prior = &hybrid["studies"][i];
            ensure!(
                prior["catalog_sha256"] == case.catalog_sha256
                    && prior["events_sha256"] == case.events_sha256,
                "changed catalog or purchases"
            );
            for j in 0..3 {
                let window = &case.report["windows"][j];
                let control = &prior["results"][j]["report"];
                ensure!(
                    window["window_sha256"] == control["window_sha256"]
                        && window["history"] == control["history"],
                    "changed shoppers, history or targets"
                );
            }
            let votes = &sweep["cases"][2 * i + 1]["report"]["steps"][1];
            let last = &case.report["windows"][2];
            let plain = &last["rows"][0];
            let scores = &plain["outcome"]["report"]["recommendations"];
            ensure!(
                votes["links"] == 20
                    && last["graph_sha256"] == votes["graph_sha256"]
                    && plain["candidates_sha256"] == votes["candidates_sha256"]
                    && scores["ranking"] == votes["validation"]
                    && scores["exposure"] == votes["exposure"],
                "changed plain votes"
            );
        }
    }
    study.cases.into_iter().map(Case::summary).collect()
}

pub fn run(args: Args) -> Result<()> {
    let dir = if args.archive {
        "benchmarks/results".into()
    } else {
        let bin = crate::artifact("repeats", &["--release", "--no-default-features"])?;
        let worker_sha256 = digest(&bin)?;
        let mut cases = vec![measure(&bin, Path::new("examples/retail"))?];
        if let Some(other) = args.expanded {
            cases.push(measure(&bin, &other)?);
        }
        ensure!(digest(&bin)? == worker_sha256, "repeat worker changed");
        let out = crate::output_dir("repeats.")?;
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
        println!(
            "{} products · selected bonus {} · reserve every third slot for unseen items in the last row",
            c.report["windows"][2]["history"]["columns"], c.report["chosen_weight"]
        );
        println!(
            "Policy    Recall@50 ↑  NDCG@10 ↑   New hits@10 ↑  New hits@50 ↑   Lost all new@50 ↓"
        );
        for (label, o) in LABELS.iter().zip(c.outcomes()) {
            let r = ranking(o);
            let d = &o["report"]["at_k"];
            println!(
                "{label:<9} {:>10.2}% {:>10.5} {:>15} {:>14} {:>19}",
                100. * r["at_k"][1]["recall"].as_f64().context("recall")?,
                r["ndcg_at_10"].as_f64().context("NDCG")?,
                d[0]["new_hits"].as_u64().context("hits")?,
                d[1]["new_hits"].as_u64().context("hits")?,
                o["vs_votes_at_50"]["lost_all_new"]
                    .as_u64()
                    .context("lost")?
            );
        }
        println!(
            "Fused → cached · retrieval ms ↓ {:.2} → {:.2} · wall ms ↓ {:.2} → {:.2} · paired {:+.2} ms · faster {}/6 · peak MiB ↓ {} → {}",
            c.retrieval_ms[0],
            c.retrieval_ms[1],
            c.wall_ms[0],
            c.wall_ms[1],
            c.paired_ms,
            c.faster,
            trials::format_mib(c.peak_mib[0]),
            trials::format_mib(c.peak_mib[1])
        );
        println!("Full product bytes by window: {:?}", c.cached_bytes);
    }
    println!("Verified {}", dir.display());
    Ok(())
}
