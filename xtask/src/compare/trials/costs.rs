//! Cost boundaries shared by paired CLI comparisons. One arm may need
//! several sequential processes to produce the same set of answers.
use crate::compare::{atlas::Timing, trials::metric};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

pub(in crate::compare) fn check_cost(
    process: &Timing,
    report: &Value,
) -> Result<(f64, Option<u64>)> {
    process.check()?;
    let elapsed = report["elapsed_seconds"].as_f64().context("elapsed time")?;
    let peak: Option<u64> = serde_json::from_value(
        report
            .get("peak_rss_bytes")
            .context("missing peak")?
            .clone(),
    )?;
    let mib = peak.map(|b| (b as f64 * 100. / 1_048_576.).round_ties_even() / 100.);
    ensure!(
        elapsed > 0.
            && elapsed <= process.wall_seconds
            && peak != Some(0)
            && report.get("peak_rss_mib") == Some(&json!(mib))
            && peak.zip(process.peak_rss_bytes).is_none_or(|(x, y)| x <= y),
        "invalid CLI costs"
    );
    Ok((elapsed, peak))
}

pub(in crate::compare) fn without_cost(mut report: Value) -> Result<Value> {
    let fields = report.as_object_mut().context("missing report")?;
    for name in ["elapsed_seconds", "peak_rss_bytes", "peak_rss_mib"] {
        fields.remove(name).context("missing CLI cost")?;
    }
    Ok(report)
}

#[derive(Default)]
pub(in crate::compare) struct Costs {
    wall: [[f64; 2]; 6],
    operation: [[f64; 2]; 6],
    peak: [[f64; 2]; 6],
    missing: bool,
}

impl Costs {
    /// Callers verify the complete schedule before using the summaries.
    pub(in crate::compare) fn add(
        &mut self,
        round: usize,
        arm: usize,
        process: &Timing,
        report: &Value,
    ) -> Result<()> {
        let (seconds, _) = check_cost(process, report)?;
        if round > 0 {
            let i = round - 1;
            self.wall[i][arm] += process.wall_seconds * 1e3;
            self.operation[i][arm] += seconds * 1e3;
            if let Some(bytes) = process.peak_rss_bytes {
                self.peak[i][arm] = self.peak[i][arm].max(bytes as f64);
            } else {
                self.missing = true;
            }
        }
        Ok(())
    }

    pub(in crate::compare) fn summary(self, modes: &[&str; 2]) -> Value {
        json!({"modes":modes,
            "wall_ms":metric(self.wall,false),"operation_ms":metric(self.operation,false),
            "peak_bytes":(!self.missing).then(|| metric(self.peak,false)),
            "peak_mib":(!self.missing).then(|| metric(self.peak.map(|p|p.map(|v|v/1_048_576.)),false))})
    }
}

pub(in crate::compare) fn print_costs(cost: &Value) {
    for name in ["wall_ms", "operation_ms", "peak_bytes", "peak_mib"] {
        let v = &cost[name];
        if v.is_null() {
            println!("{name} ↓ unavailable");
        } else {
            println!(
                "{name} ↓ {:.3} → {:.3} · paired Δ {:+.3} · {}/6 lower",
                v["previous"].as_f64().unwrap(),
                v["current"].as_f64().unwrap(),
                v["paired_delta"].as_f64().unwrap(),
                v["wins"]
            );
        }
    }
}
