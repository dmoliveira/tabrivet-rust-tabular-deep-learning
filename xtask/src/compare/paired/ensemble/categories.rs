//! One full validation sweep per case and build. Check the layout against
//! the owned answer separately from the change in input scratch.
#[cfg(test)]
mod tests;

use super::{RESULTS, digest, scratch::Args, sha256};
use crate::compare::{
    calls::{Events, builds, json_digest},
    invoke, read_json, valid_hash,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const FILE: &str = "shared-categories.json.gz";
const AUDITED: &str = "9a7552240cf0eae7c823d7b6432f0017331d66dc80bac61229b52b158a5b9cb1";
const BUILD: &str = "cab47606b46e789fae9a549801461284c6cce376ea96a262998b004fd19db833";
const PLAN: &[u8] = include_bytes!("../../../../../benchmarks/shared-categories-protocol.md");
const PROTOCOL: &str = "b90a13290d8616f41165c2ddf5805df9283d7cff8609da488b3287d3e02dd4a5";
const VALIDATION: &str = "369d165e4a8e075339684aa051f6e77fb3228d5b49fc4a53e1d534d71f01d73d";
const LAYOUTS: [(u64, u64); 3] = [(128, 134), (256, 262), (4096, 4096)];
const ROWS: u64 = 30_946;
const REQUESTS: [(&str, u64, &str); 13] = [
    ("row", 1, "mean"),
    ("rows", 1, "mean"),
    ("rows", 32, "mean"),
    ("rows", 512, "mean"),
    ("row", 1, "top"),
    ("rows", 1, "top"),
    ("rows", 32, "top"),
    ("rows", 512, "top"),
    ("rows", 1, "member"),
    ("rows", 32, "member"),
    ("rows", 512, "member"),
    ("dense", 32, "mean"),
    ("csr", 32, "mean"),
];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    route: String,
    batch: u64,
    output: String,
    calls: u64,
    events: Events,
    max_answer_bytes: u64,
}

impl Case {
    // Each row owns two f64 probabilities or one (class, probability).
    // Only batches also keep an outer Vec, one allocation per call.
    fn check_heap(&self, published_scratch: Option<(u64, u64)>) -> Result<()> {
        let outer = match (self.route.as_str(), self.output.as_str()) {
            ("row", _) => 0,
            (_, "top") => 24,
            _ => 32,
        };
        let owned = (16 + outer) * ROWS;
        let largest = (16 + outer) * self.batch;
        let allocations = ROWS + self.calls * u64::from(outer != 0);
        let e = self.events;
        ensure!(
            e.allocations == e.frees
                && e.allocated_bytes == e.freed_bytes
                && e.allocations >= allocations
                && e.reallocations <= e.allocated_bytes
                && e.allocated_bytes <= (1 << 43)
                && self.max_answer_bytes >= largest
                && self.max_answer_bytes.is_multiple_of(8)
                && e.allocated_bytes
                    .checked_sub(owned)
                    .and_then(|n| n.checked_sub(self.max_answer_bytes - largest))
                    .is_some_and(|n| n >= e.allocations - allocations),
            "unbalanced counters or insufficient heap for the answer"
        );
        if let Some((buffers, columns)) = published_scratch {
            ensure!(
                e.reallocations == 0
                    && e.allocations == allocations + buffers
                    && e.allocated_bytes == owned + buffers * 4 * columns
                    && self.max_answer_bytes == largest,
                "published counts disagree with the 64-bit layout"
            );
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    plan_sha256: String,
    worker_sha256: String,
    model_sha256: String,
    content_sha256: String,
    validation_sha256: String,
    csv_sha256: Value,
    buckets: u64,
    columns: u64,
    rows: u64,
    quality: Value,
    #[serde(deserialize_with = "Option::deserialize")]
    peak_rss_bytes: Option<u64>,
    cases: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    workers: [String; 2],
    probes: [[Probe; 3]; 2],
    binding: String,
}

impl Probe {
    fn identity(&self, worker: &str, layout: (u64, u64)) -> Result<Value> {
        ensure!(
            (self.buckets, self.columns) == layout
                && self.rows == ROWS
                && self.worker_sha256 == worker
                && self.plan_sha256 == PROTOCOL
                && self.validation_sha256 == VALIDATION
                && valid_hash(&self.content_sha256)
                && valid_hash(&self.model_sha256)
                && self.peak_rss_bytes != Some(0)
                && self.csv_sha256.as_object().is_some_and(|o| o.len() == 3)
                && self.quality.as_object().is_some_and(|o| o.len() == 2)
                && self.cases.len() == REQUESTS.len(),
            "wrong model, worker, source or pass count"
        );
        for output in ["mean", "top", "member"] {
            ensure!(
                self.csv_sha256[output].as_str().is_some_and(valid_hash),
                "missing reference"
            );
            if output != "top" {
                let score = &self.quality[output];
                ensure!(
                    score["hits"].as_u64().is_some_and(|v| v <= ROWS)
                        && score["log_loss"]
                            .as_f64()
                            .is_some_and(|v| v >= 0. && v.is_finite()),
                    "invalid validation score"
                );
            }
        }
        Ok(
            json!({"buckets":self.buckets,"columns":self.columns,"model_sha256":self.model_sha256,
            "content_sha256":self.content_sha256,"csv_sha256":self.csv_sha256,"quality":self.quality}),
        )
    }
}

impl Study {
    fn binding(&self) -> Result<String> {
        json_digest(&(&self.workers, &self.probes))
    }

    fn analyze(&self, published: bool) -> Result<Value> {
        ensure!(
            sha256(PLAN)? == PROTOCOL
                && self.workers.iter().all(|h| valid_hash(h))
                && !self.workers[0].eq_ignore_ascii_case(&self.workers[1])
                && self.binding == self.binding()?,
            "changed protocol, binaries or measurements"
        );
        let mut inputs = Vec::new();
        let mut cases = Vec::new();
        let (mut calls, mut removed, mut controls) = (0, 0, 0);
        let mut primary = None;
        for (i, (buckets, columns)) in LAYOUTS.into_iter().enumerate() {
            let pair = self.probes.each_ref().map(|side| &side[i]);
            let mut identity = pair[0].identity(&self.workers[0], (buckets, columns))?;
            ensure!(
                identity == pair[1].identity(&self.workers[1], (buckets, columns))?,
                "different models or answers for {buckets} buckets"
            );
            identity["peak_rss_bytes"] = json!(pair.map(|p| p.peak_rss_bytes));
            inputs.push(identity);
            for (j, (route, batch, output)) in REQUESTS.into_iter().enumerate() {
                let n = ROWS.div_ceil(batch);
                let affected = columns > 256 && matches!(route, "row" | "rows");
                let group = pair.map(|p| &p.cases[j]);
                for (side, c) in group.iter().enumerate() {
                    ensure!(
                        c.route == route && c.batch == batch && c.output == output && c.calls == n,
                        "invalid {buckets} {route} {batch} {output} pass"
                    );
                    let buffers = if affected && side == 0 { n } else { 0 };
                    c.check_heap(published.then_some((buffers, columns)))
                        .with_context(|| {
                            format!("{buckets} {route} {batch} {output} build {side}")
                        })?;
                }
                let bytes = group.map(|c| c.events.allocated_bytes);
                let requests = group.map(|c| c.events.allocations + c.events.reallocations);
                let resizes = group.map(|c| c.events.reallocations);
                let answer = group.map(|c| c.max_answer_bytes);
                if answer[0] == answer[1] && resizes == [0; 2] {
                    if affected {
                        removed += usize::from(
                            bytes[0] == bytes[1] + n * columns * 4
                                && requests[0] == requests[1] + n,
                        );
                    } else {
                        controls += usize::from(group[0].events == group[1].events);
                    }
                }
                if buckets == 256 && route == "row" && output == "mean" {
                    primary = Some((
                        cases.len(),
                        bytes[1] <= bytes[0] / 10 && requests[1] <= requests[0] / 2,
                    ));
                }
                calls += n;
                cases.push(json!({"buckets":buckets,"columns":columns,"route":route,"batch":batch,
                    "output":output,"calls":n,"rows":ROWS,"affected":affected,"allocated_bytes":bytes,
                    "requests":requests,"resizes":resizes,"max_answer_bytes":answer}));
            }
        }
        let (index, enough) = primary.context("missing primary")?;
        Ok(
            json!({"published":published,"workers":self.workers,"binding":self.binding,"validation_sha256":VALIDATION,
            "inputs":inputs,"cases":cases,"primary":cases[index],"calls":calls,"rows":cases.len() as u64 * ROWS,
            "removed":removed,"controls":controls,"qualified":enough && removed == 22 && controls == 17}),
        )
    }
}

fn collect(root: &Path, bins: [&Path; 2]) -> Result<PathBuf> {
    let hashes = || -> Result<_> { Ok([digest(bins[0])?, digest(bins[1])?]) };
    let workers = hashes()?;
    ensure!(
        workers[0] != workers[1],
        "expected two different executables"
    );
    let probe = |bin: &Path, buckets: u64| -> Result<Probe> {
        let record = invoke(
            Command::new(bin)
                .env("RAYON_NUM_THREADS", "1")
                .arg(root)
                .arg(buckets.to_string()),
        )?;
        let p: Probe = serde_json::from_value(record)?;
        let dir = root.join(buckets.to_string());
        ensure!(
            p.model_sha256 == digest(&dir.join("best.safetensors"))?
                && p.validation_sha256 == digest(&root.join("validation.csv"))?,
            "model or validation file changed"
        );
        for output in ["mean", "member", "top"] {
            ensure!(
                p.csv_sha256[output] == digest(&dir.join(format!("{output}.csv")))?,
                "changed reference: {buckets} {output}"
            );
        }
        Ok(p)
    };
    let run =
        |bin: &Path| -> Result<_> { Ok([probe(bin, 128)?, probe(bin, 256)?, probe(bin, 4096)?]) };
    let probes = [run(bins[0])?, run(bins[1])?];
    ensure!(hashes()? == workers, "changed worker");
    let mut study = Study {
        workers,
        probes,
        binding: String::new(),
    };
    study.binding = study.binding()?;
    let dir = crate::output_dir("shared-categories.")?;
    builds::save(&dir.join(FILE), &study)?;
    println!("Saved six process reports in {}", dir.display());
    Ok(dir)
}

pub(in crate::compare) fn verified(dir: &Path) -> Result<Value> {
    let study: Study = builds::read_bounded(dir, FILE, AUDITED, 128 << 10)?;
    let published = dir == Path::new(RESULTS);
    let mut report = study.analyze(published)?;
    if published {
        let path = dir.join("shared-categories-build.json");
        ensure!(digest(&path)? == BUILD, "changed build receipt");
        let build = read_json(&path)?;
        ensure!(
            build["workers"] == report["workers"]
                && build["plan_sha256"] == PROTOCOL
                && build["archive_sha256"] == AUDITED
                && build["validation_sha256"] == VALIDATION
                && build["binding"] == study.binding,
            "incorrect build receipt"
        );
        for (i, input) in report["inputs"].as_array().unwrap().iter().enumerate() {
            let fit = &build["fits"][i];
            ensure!(
                fit["csv"] == input["csv_sha256"]
                    && fit["model_sha256"] == input["model_sha256"]
                    && fit["content_sha256"] == input["content_sha256"]
                    && fit["columns"] == input["columns"]
                    && fit["buckets"] == input["buckets"],
                "changed fit or CLI reference"
            );
            for output in ["mean", "member"] {
                let score = &input["quality"][output];
                ensure!(
                    score["hits"] == fit[output]["hits"]
                        && (score["log_loss"].as_f64().unwrap()
                            - fit[output]["log_loss"].as_f64().context("missing loss")?)
                        .abs()
                            < 1e-12,
                    "different validation results"
                );
            }
        }
        report["build"] = build;
    }
    Ok(report)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect(
            args.models.as_deref().context("missing models")?,
            [
                args.previous
                    .as_deref()
                    .context("missing original worker")?,
                args.current.as_deref().context("missing new worker")?,
            ],
        )?,
    };
    let report = verified(&dir)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let primary = &report["primary"];
        println!(
            "{} calls · {} rows per build · one buffer removed in {}/22 · unchanged controls {}/17",
            report["calls"], report["rows"], report["removed"], report["controls"]
        );
        println!(
            "256 buckets · Direct mean · bytes ↓ {} → {} · requests ↓ {} → {} · qualified: {}",
            primary["allocated_bytes"][0],
            primary["allocated_bytes"][1],
            primary["requests"][0],
            primary["requests"][1],
            report["qualified"]
        );
    }
    Ok(())
}
