//! Alternate the order of paired scans, with one fresh CLI per measurement.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{fs, path::Path, process::Command};

#[derive(Deserialize, Serialize)]
pub struct Trial {
    round: u8,
    pairs: usize,
    elapsed_seconds: f64,
    peak_rss_bytes: Option<u64>,
    wall_seconds: f64,
    peak_at_exit_bytes: Option<u64>,
}

pub struct Median {
    pub wall_seconds: f64,
    pub peak_at_exit_bytes: Option<u64>,
    peak_rss_bytes: Option<u64>,
}

/// Require all three rounds on both sides. Report process time and peak RSS
/// independently: the slowest trial need not be the largest.
pub fn medians(trials: &[Trial], pairs: usize) -> Result<[Median; 2]> {
    ensure!(
        pairs > 0 && trials.len() == 6,
        "expected three paired scans"
    );
    let summarize = |count| -> Result<Median> {
        let group = trials
            .iter()
            .filter(|t| t.pairs == count)
            .collect::<Vec<_>>();
        ensure!(
            (1..=3).all(|i| group.iter().any(|t| t.round == i)),
            "missing scan round"
        );
        let mut wall = Vec::new();
        for trial in &group {
            ensure!(
                trial.elapsed_seconds > 0.
                    && trial.wall_seconds >= trial.elapsed_seconds
                    && trial.peak_at_exit_bytes != Some(0)
                    && trial.peak_rss_bytes != Some(0),
                "inconsistent scan timing or RAM"
            );
            wall.push(trial.wall_seconds);
        }
        let median_peak = |measure: fn(&Trial) -> Option<u64>| {
            let mut values = group
                .iter()
                .map(|t| measure(t))
                .collect::<Option<Vec<_>>>()?;
            values.sort_unstable();
            Some(values[1])
        };
        wall.sort_unstable_by(f64::total_cmp);
        Ok(Median {
            wall_seconds: wall[1],
            peak_at_exit_bytes: median_peak(|t| t.peak_at_exit_bytes),
            peak_rss_bytes: median_peak(|t| t.peak_rss_bytes),
        })
    };
    Ok([summarize(0)?, summarize(pairs)?])
}

pub fn run(config: &Path, correlate: &str) -> Result<()> {
    let n = correlate.split(',').count();
    ensure!((2..=32).contains(&n), "choose 2..32 numeric columns");
    let pairs = n * (n - 1) / 2;
    let bin = super::build("tabrivet", true)?;
    let invoke = |verb: &str, extra: bool| {
        let mut cmd = Command::new(&bin);
        cmd.arg(verb).arg(config);
        if extra {
            cmd.args(["--correlate", correlate]);
        }
        super::replay::timed(&cmd, None, 0)
    };
    let check = invoke("check", false)?;
    let inputs = &check["result"]["inputs"];
    let dir = super::output_dir("scan.")?;
    println!("Scan outputs: {}", dir.display());
    let mut reference = None;
    let mut correlations = None;
    let mut trials = Vec::new();
    for round in 1..=3 {
        for extra in [round == 2, round != 2] {
            let mut job = invoke("describe", extra)?;
            let mut output = job["result"].take();
            let report = output.as_object_mut().context("missing report")?;
            let count = if extra { pairs } else { 0 };
            let trial = Trial {
                round,
                pairs: count,
                elapsed_seconds: report["elapsed_seconds"]
                    .as_f64()
                    .context("missing timer")?,
                peak_rss_bytes: report["peak_rss_bytes"].as_u64(),
                wall_seconds: job["wall_seconds"].as_f64().context("missing wall time")?,
                // The supervisor falls back to the CLI's own peak on other OSes.
                peak_at_exit_bytes: if cfg!(any(target_os = "macos", target_os = "linux")) {
                    job["peak_rss_bytes"].as_u64()
                } else {
                    None
                },
            };
            trials.push(trial);
            let values = report.remove("correlations").context("missing pair list")?;
            ensure!(
                values.as_array().is_some_and(|v| v.len() == count),
                "unexpected correlation count"
            );
            if extra {
                ensure!(
                    correlations.get_or_insert_with(|| values.clone()) == &values,
                    "training correlations changed"
                );
            }
            for field in ["peak_rss_bytes", "peak_rss_mib", "elapsed_seconds"] {
                report.remove(field);
            }
            ensure!(
                report["train"] == inputs["train"]
                    && report["comparison"]["sha256"] == inputs["validation"]["sha256"]
                    && report["comparison"]["rows"] == inputs["validation"]["rows"],
                "input splits differ from check"
            );
            ensure!(
                reference.get_or_insert_with(|| report.clone()) == report,
                "input summaries changed across scans"
            );
        }
    }
    let mut report = reference.context("missing summary")?;
    report.insert(
        "correlations".into(),
        correlations.context("missing correlations")?,
    );
    let timings = json!({
        "train": report["train"], "comparison": report["comparison"],
        "correlations": report["correlations"], "trials": trials
    });
    let rows = report["train"]["rows"]
        .as_u64()
        .context("missing training rows")?
        + report["comparison"]["rows"]
            .as_u64()
            .context("missing comparison rows")?;
    for (count, result) in [0, pairs].into_iter().zip(medians(&trials, pairs)?) {
        let seconds = result.wall_seconds;
        let (scope, bytes) = match result.peak_at_exit_bytes {
            Some(peak) => ("process", Some(peak)),
            None => ("CLI before output", result.peak_rss_bytes),
        };
        let ram = super::ram_mib(&json!(bytes));
        println!(
            "{count} pairs · median wall {seconds:.6} s · {:.0} rows/s · median peak ({scope}) {ram}",
            rows as f64 / seconds
        );
    }
    fs::write(
        dir.join("description.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    fs::write(dir.join("scan.json"), serde_json::to_vec_pretty(&timings)?)?;
    Ok(())
}
