//! One process per case. Verify the exact published workload before
//! comparing round-level tails. The replay needs no CSVs or worker.
mod summary;
#[path = "../../../../benchmarks/native/requests/trace.rs"]
mod trace;

use crate::{
    artifact,
    compare::{digest, document, valid_hash},
    output_dir,
    replay::timed,
};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, read::MultiGzDecoder, write::GzEncoder};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
};
use trace::Trace;

const TRACE: &str = "arrivals.jsonl.gz";
const MANIFEST: &str = "study.json";

#[derive(clap::Args)]
pub(crate) struct Args {
    /// Bundled Retail or the prepared Retail-full catalog.
    #[arg(default_value = "examples/retail", value_parser = crate::datasets::input_path())]
    directory: PathBuf,
    /// Microseconds between scheduled arrivals, including under load.
    #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(1..=1000))]
    interval_us: u32,
    /// Maximum waiting requests, excluding active callers.
    #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..=4096))]
    capacity: u32,
    /// Inclusive deadline from scheduled arrival. Drops always miss.
    #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(1..))]
    deadline_us: u32,
    /// Save the measurements in a new directory instead of runs/request-queue.*.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Verify saved timestamps and rescore the deadline offline.
    #[arg(long, conflicts_with_all = ["directory", "interval_us", "capacity", "output"])]
    from_run: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    catalog_sha256: String,
    events_sha256: String,
    worker_sha256: String,
    samples_sha256: String,
    interval_us: u32,
    capacity: u32,
    report: Value,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Trial {
    round: usize,
    peak_rss_bytes: Option<u64>,
    trace: Trace,
}

fn schedule() -> impl Iterator<Item = (usize, usize)> {
    (1..=4).flat_map(|r| {
        let order = if r % 2 == 1 { [1, 4] } else { [4, 1] };
        order.map(move |callers| (r, callers))
    })
}

fn reference(catalog: &str, events: &str) -> Result<Value> {
    let studies = super::archived(Path::new("benchmarks/results"))?;
    let study = studies
        .into_iter()
        .find(|study| study.catalog_sha256 == catalog && study.events_sha256 == events)
        .context("expected the Retail or Retail-full request inputs")?;
    Ok(study.report)
}

// The published study predates MAP. Check both new metrics and compare
// every historical field, including the hashes of ranked IDs and scores.
fn verify_report(current: &Value, archived: &Value) -> Result<()> {
    let mut comparable = current.clone();
    let cutoffs = comparable
        .pointer_mut("/quality/ranking/at_k")
        .and_then(Value::as_array_mut)
        .context("missing ranking cutoffs")?;
    ensure!(cutoffs.len() == 2, "expected two ranking cutoffs");
    for cutoff in cutoffs {
        let map = cutoff
            .as_object_mut()
            .context("missing ranking cutoff")?
            .remove("map")
            .context("missing MAP")?;
        ensure!(
            map.as_f64().is_some_and(|v| (0.0..=1.).contains(&v)),
            "invalid MAP"
        );
    }
    ensure!(
        comparable == *archived,
        "changed queries, graph, scores or labels"
    );
    Ok(())
}

fn measure(args: &Args) -> Result<PathBuf> {
    let data = &args.directory;
    let inputs = || -> Result<_> {
        Ok((
            digest(&data.join("catalog.csv"))?,
            digest(&data.join("events.csv"))?,
        ))
    };
    let (catalog_sha256, events_sha256) = inputs()?;
    let archived = reference(&catalog_sha256, &events_sha256)?;
    let mut report = None;
    let bin = artifact("requests", &["--release", "--no-default-features"])?;
    let worker_sha256 = digest(&bin)?;
    let out = if let Some(path) = &args.output {
        fs::create_dir(path)?;
        path.clone()
    } else {
        output_dir("request-queue.")?
    };
    println!("Saving request timestamps to {}", out.display());
    let samples = out.join(TRACE);
    let mut raw = GzEncoder::new(
        BufWriter::new(File::create_new(&samples)?),
        Compression::fast(),
    );
    for (round, callers) in schedule() {
        let method = if callers == 1 { "parallel" } else { "serial" };
        let mut cmd = Command::new(&bin);
        cmd.arg("--data").arg(data).args([
            "--method",
            method,
            "--batch",
            "4",
            "--interval-us",
            &args.interval_us.to_string(),
            "--capacity",
            &args.capacity.to_string(),
        ]);
        let mut job = timed(&cmd, None, 0)?;
        let current = job["result"]["report"].take();
        if let Some(expected) = &report {
            ensure!(expected == &current, "worker result changed during study");
        } else {
            verify_report(&current, &archived)?;
            report = Some(current);
        }
        let trace: Trace = serde_json::from_value(job["result"]["trace"].take())?;
        ensure!(
            trace.callers == callers
                && trace.threads_per_call == 4 / callers
                && trace.interval_us == args.interval_us
                && trace.capacity == args.capacity,
            "wrong worker settings"
        );
        let trial = Trial {
            round,
            peak_rss_bytes: job["peak_rss_bytes"].as_u64(),
            trace,
        };
        serde_json::to_writer(&mut raw, &trial)?;
        raw.write_all(b"\n")?;
    }
    raw.finish()?.flush()?;
    let (catalog, events) = inputs()?;
    ensure!(
        catalog == catalog_sha256 && events == events_sha256 && digest(&bin)? == worker_sha256,
        "worker or input files changed"
    );
    let study = Study {
        catalog_sha256,
        events_sha256,
        worker_sha256,
        samples_sha256: digest(&samples)?,
        interval_us: args.interval_us,
        capacity: args.capacity,
        report: report.context("empty schedule")?,
    };
    serde_json::to_writer_pretty(File::create_new(out.join(MANIFEST))?, &study)?;
    Ok(out)
}

pub(crate) fn run(args: Args) -> Result<()> {
    let dir = match args.from_run {
        Some(dir) => dir,
        None => measure(&args)?,
    };
    let study: Study = document(dir.join(MANIFEST))?;
    let samples = dir.join(TRACE);
    ensure!(
        valid_hash(&study.worker_sha256)
            && digest(&samples)? == study.samples_sha256
            && (1..=1000).contains(&study.interval_us)
            && (1..=4096).contains(&study.capacity),
        "changed request evidence"
    );
    verify_report(
        &study.report,
        &reference(&study.catalog_sha256, &study.events_sha256)?,
    )?;
    let rows = study.report["queries"]["rows"]
        .as_u64()
        .context("missing shoppers")?;
    let mut raw = BufReader::new(MultiGzDecoder::new(File::open(samples)?)).lines();
    let mut results = Vec::new();
    for (round, callers) in schedule() {
        let trial: Trial = serde_json::from_str(&raw.next().context("missing trial")??)?;
        let t = &trial.trace;
        ensure!(
            trial.round == round
                && t.callers == callers
                && t.threads_per_call == 4 / callers
                && t.interval_us == study.interval_us
                && t.capacity == study.capacity
                && t.calls.len() as u64 == rows * 32 / 4
                && trial.peak_rss_bytes != Some(0),
            "incorrect trial or coverage at round {round}, {callers} callers"
        );
        results.push((
            round,
            callers,
            trial.peak_rss_bytes,
            summary::summarize(t, args.deadline_us)?,
        ));
    }
    ensure!(raw.next().is_none(), "extra request trials");
    println!(
        "{rows} shoppers · 32 passes · 4 shoppers/request · 4 search threads · capacity {} · deadline {} µs",
        study.capacity, args.deadline_us
    );
    println!(
        "round callers offered/s completed/s done drops late misses/offered submit-p99 queue-p99 wait-p99 service-p99 end-p50 end-p95 end-p99 peak-MiB (times in µs)"
    );
    for (round, callers, peak, s) in results {
        let memory = peak.map_or("n/a".into(), |bytes| {
            format!("{:.2}", bytes as f64 / 1048576.)
        });
        println!("{round} {callers} {s} {memory}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_map_is_new_since_the_archived_study() -> Result<()> {
        let archived =
            json!({"quality":{"ranking":{"at_k":[{"k":10},{"k":50}]}}, "candidates_sha256":"abc"});
        let mut current = archived.clone();
        assert!(verify_report(&Value::Null, &archived).is_err());
        assert!(verify_report(&current, &archived).is_err());
        for i in 0..2 {
            current["quality"]["ranking"]["at_k"][i]["map"] = json!(0.37);
        }
        verify_report(&current, &archived)?;
        let mut other = current.clone();
        other["candidates_sha256"] = json!("def");
        assert!(verify_report(&other, &archived).is_err());
        current["quality"]["ranking"]["at_k"][1]["map"] = json!(1.01);
        assert!(verify_report(&current, &archived).is_err());
        Ok(())
    }
}
