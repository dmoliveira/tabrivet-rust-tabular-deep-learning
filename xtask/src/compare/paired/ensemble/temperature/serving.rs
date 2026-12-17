//! One excluded warm-up pair followed by six balanced Raw / Scaled pairs.
//! The attempt ledger includes interrupted prefixes, not just the kept runs.
use super::{Record, Run, Timing, digest, sha256};
use crate::compare::{
    atlas::worker,
    calls::Guard,
    schedule,
    trials::{costs, metric},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub(super) const BATCHES: [usize; 2] = [1, 32];
pub(super) const PASSES: usize = 32;
pub(super) const FIRST: [bool; 7] = [false, false, true, false, true, false, true];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Workload {
    rounds: Vec<Vec<schedule::Attempt<Sample>>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    serial: usize,
    scaled: bool,
    input_sha256: String,
    model_sha256: String,
    #[serde(deserialize_with = "Option::deserialize")]
    sidecar_sha256: Option<String>,
    process: Timing,
    report: Value,
}

pub(super) fn log(dir: &Path, batch: usize, round: usize) -> PathBuf {
    dir.join(format!("serve-{batch}-{round}.jsonl"))
}

pub(super) fn measure(run: &Run, root: &Path, case: &Record, batch: usize) -> Result<Workload> {
    let dir = case.folder(root);
    let model = dir.join("best.safetensors");
    let sidecar = dir.join("temperature.json");
    let input = dir
        .parent()
        .context("model directory")?
        .join("validation.csv");
    let mut serial = 0;
    let mut rounds = Vec::new();
    for (round, first) in FIRST.into_iter().enumerate() {
        let attempts = schedule::collect::<_, 2>(&log(&dir, batch, round), true, round, |i| {
            serial += 1;
            let scaled = first ^ (i == 1);
            let mut cmd = run.cli.command();
            cmd.arg("benchmark")
                .arg(&model)
                .arg(&input)
                .args(["--threads", "1", "--device", "cpu", "--batch-size"])
                .arg(batch.to_string())
                .arg("--passes")
                .arg(PASSES.to_string());
            if scaled {
                cmd.arg("--temperature").arg(&sidecar);
            }
            let input_sha256 = digest(&input)?;
            let model_sha256 = digest(&model)?;
            let sidecar_sha256 = scaled.then(|| digest(&sidecar)).transpose()?;
            let (process, report) = worker(&cmd)?;
            Ok(Sample {
                serial,
                scaled,
                input_sha256,
                model_sha256,
                sidecar_sha256,
                process,
                report,
            })
        })?;
        rounds.push(attempts);
    }
    Ok(Workload { rounds })
}

struct Reference<'a> {
    case: &'a Record,
    input: &'a str,
    rows_per_pass: usize,
    batch: usize,
    sidecar: String,
    bytes: usize,
}

// Nearest rank: at least n - ceil(n*p) + 1 batches took at least
// the p-th percentile. Charge disjoint intervals exactly once.
fn minimum_us(n: usize, p50: f64, p95: f64, p99: f64) -> f64 {
    let rank = |p: usize| (n * p).div_ceil(100);
    (rank(95) - rank(50)) as f64 * p50
        + (rank(99) - rank(95)) as f64 * p95
        + (n + 1 - rank(99)) as f64 * p99
}

impl Reference<'_> {
    fn check(&self, sample: &Sample, serial: usize, scaled: bool) -> Result<()> {
        let report = &sample.report;
        let t = &report["timings"];
        let rows = self.rows_per_pass * PASSES;
        let batches = self.rows_per_pass.div_ceil(self.batch) * PASSES;
        let (seconds, _) = costs::check_cost(
            &sample.process,
            &json!({
                "elapsed_seconds":t["seconds"],"peak_rss_bytes":t["peak_rss_bytes"],"peak_rss_mib":t["peak_rss_mib"]
            }),
        )?;
        let number = |v: &Value| v.as_f64().context("missing measurement");
        let load = number(&report["load_us"])?;
        let first = number(&t["first_batch_us"])?;
        let p50 = number(&t["p50_us"])?;
        let p95 = number(&t["p95_us"])?;
        let p99 = number(&t["p99_us"])?;
        let rate = number(&t["rows_per_second"])?;
        let mut expected = json!({"engine":"rust","device":"cpu","threads":1,
            "model_bytes":self.case.training.model_bytes,"load_us":load,
            "timings":{"batch_size":self.batch,"passes":PASSES,"rows":rows,"batches":batches,
                "first_batch_us":first,"p50_us":p50,"p95_us":p95,"p99_us":p99,
                "seconds":seconds,"rows_per_second":rate,"timing_spill_bytes":0,
                "peak_rss_bytes":t["peak_rss_bytes"],"peak_rss_mib":t["peak_rss_mib"]}});
        if scaled {
            expected["temperature"] = json!(self.case.temperature.parameters.temperature);
            expected["temperature_bytes"] = json!(self.bytes);
        }
        ensure!(
            sample.serial == serial
                && sample.scaled == scaled
                && self.input == sample.input_sha256
                && sample.model_sha256 == self.case.training.model_sha256
                && sample.sidecar_sha256.as_ref() == scaled.then_some(&self.sidecar)
                && *report == expected
                && load > 0.
                && first > 0.
                && p50 > 0.
                && p50 <= p95
                && p95 <= p99
                && [p50, p95, p99]
                    .iter()
                    .all(|&us| (us * 1000.).round() / 1000. == us)
                && minimum_us(batches, p50, p95, p99) <= seconds * 1e6
                && seconds + (load + first) * 1e-6 <= sample.process.wall_seconds
                && (rate * seconds - rows as f64).abs() < 1e-8,
            "inconsistent benchmark observation {serial}"
        );
        Ok(())
    }
}

impl Workload {
    pub fn verify(
        &self,
        case: &Record,
        selection: &Value,
        batch: usize,
        local: Option<&Path>,
    ) -> Result<Value> {
        let bytes = serde_json::to_vec_pretty(&case.temperature)?;
        let reference = Reference {
            case,
            input: selection["sha256"].as_str().context("selection digest")?,
            rows_per_pass: serde_json::from_value(selection["rows"].clone())?,
            batch,
            sidecar: sha256(bytes.as_slice())?,
            bytes: bytes.len(),
        };
        ensure!(self.rounds.len() == FIRST.len(), "missing or extra rounds");
        let (mut serial, mut waits, mut rejected) = (0, 0usize, 0);
        let mut pairs = Vec::new();
        for (round, (attempts, first)) in self.rounds.iter().zip(FIRST).enumerate() {
            if let Some(root) = local {
                let text = fs::read_to_string(log(&case.folder(root), batch, round))?;
                let mut lines = text.lines();
                for attempt in attempts {
                    let line = lines.next().context("truncated benchmark log")?;
                    ensure!(
                        serde_json::to_string(&json!(attempt))? == line,
                        "changed benchmark log"
                    );
                }
                ensure!(
                    lines.next().is_none() && text.ends_with('\n'),
                    "invalid ledger ending"
                );
            }
            let kept = schedule::audit(attempts, true, round, 2, |i, s| {
                serial += 1;
                reference.check(s, serial, first ^ (i == 1))
            })?;
            let rejected_seconds = attempts[..attempts.len() - 1]
                .iter()
                .flat_map(|attempt| attempt.samples.iter().flatten())
                .map(|sample| sample.process.wall_seconds)
                .sum::<f64>();
            ensure!(
                rejected_seconds + (kept.waits as f64) < Guard::SLOT_SECONDS as f64,
                "retry exceeded guard timeout"
            );
            waits = waits.checked_add(kept.waits).context("wait overflow")?;
            rejected += kept.discarded_commands;
            if round > 0 {
                let a = usize::from(first);
                pairs.push([kept.samples[a], kept.samples[1 - a]]);
            }
        }
        let pairs: [[&Sample; 2]; 6] = pairs.try_into().ok().context("missing pair")?;
        let timing = |key: &str, higher: bool| {
            metric(
                pairs.map(|p| p.map(|s| s.report["timings"][key].as_f64().unwrap())),
                higher,
            )
        };
        let p99 = timing("p99_us", false);
        let rate = timing("rows_per_second", true);
        let load = metric(
            pairs.map(|p| p.map(|s| s.report["load_us"].as_f64().unwrap())),
            false,
        );
        let wall = metric(
            pairs.map(|p| p.map(|s| s.process.wall_seconds * 1000.)),
            false,
        );
        let peak = pairs
            .iter()
            .flatten()
            .all(|s| s.process.peak_rss_bytes.is_some())
            .then(|| {
                metric(
                    pairs.map(|p| p.map(|s| s.process.peak_rss_bytes.unwrap() as f64 / 1_048_576.)),
                    false,
                )
            });
        Ok(
            json!({"dataset":case.dataset,"batch_size":batch,"seed":case.seed,"rows_per_pass":reference.rows_per_pass,
            "waits":waits,"discarded_commands":rejected,"measured_pairs":pairs.len(),
            "p50_us":timing("p50_us",false),"p95_us":timing("p95_us",false),"p99_us":p99,
            "rows_per_second":rate,"load_us":load,"wall_ms":wall,"peak_mib":peak,
            "flags":{"p99":p99.paired_delta > p99.previous * 0.05,
                "throughput":rate.paired_delta < -rate.previous * 0.05,
                "peak":peak.as_ref().map(|p|p.paired_delta > 1.)}}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_budget_counts_a_short_final_batch_and_the_rank_itself() {
        // With 384 batches, nearest ranks 192, 365 and 381 each start
        // a new interval. The slowest four all count toward p99.
        assert_eq!(minimum_us(384, 1., 10., 100.), 173. + 160. + 400.);
        assert_eq!(minimum_us(1, 5., 5., 5.), 5.);
    }
}
