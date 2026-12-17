//! Compute rates from the number of *actual* rows, including the short
//! final batch. The two clocks have different jobs and never share samples.
use super::{Request, SIDES, Study, calls, ledger};
use crate::compare::trials::metric;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

impl Request {
    fn report(&self, summary: &calls::Summary, guard: Value) -> Result<Value> {
        let rows = self.rows * self.passes;
        let mut stats = summary.request_costs("calls_per_second");
        stats["rows_per_second"] = json!(metric(
            summary
                .rounds
                .map(|r| r.map(|s| rows as f64 * 1e9 / s.elapsed_ns as f64)),
            true
        ));
        let p99 = summary.latency_ns[0][2];
        stats["p99_change_percent"] = json!((p99 > 0.).then(|| 100. * summary.p99_delta_ns / p99));
        let criteria = calls::criteria(&summary.rounds, 10);
        let mut item = serde_json::to_value(self)?;
        item["guard"] = guard;
        item["metrics"] = stats;
        item["warm_passed"] = criteria.faster.into();
        item["qualified"] = criteria.met().into();
        Ok(item)
    }
}

impl Study {
    pub(super) fn analyze(&self, local: Option<&Path>) -> Result<Value> {
        let (manifest, work) = self.lock.check(&self.binding, local)?;
        ensure!(
            self.runs.len() == work.len(),
            "missing or extra timing case"
        );
        let mut primary = None;
        let mut workloads = Vec::with_capacity(work.len());
        let (mut calls, mut rows) = (0, 0);
        for (i, (w, run)) in work.iter().zip(&self.runs).enumerate() {
            run.check_binding(
                &self.lock.plan,
                &self.binding,
                &self.lock.probes[i],
                local.map(|dir| ledger(dir, i)),
            )?;
            let count = w.calls_per_pass * w.passes;
            let (summary, guard) = run.attempts.verify(&SIDES, count, [None; 2])?;
            if w.dataset == super::Dataset::Spam
                && w.route == "dense"
                && w.batch == 1
                && w.scaled
                && w.k == 0
            {
                primary = Some(i);
            }
            workloads.push(w.report(&summary, guard)?);
            calls += 12 * count;
            rows += 12 * w.passes * w.rows;
        }
        ensure!(
            (calls, rows) == (9_871_872, 22_960_128),
            "changed protocol totals"
        );
        let primary = primary.context("missing primary comparison")?;
        let flagged = |name: &str| {
            workloads
                .iter()
                .filter(|w| w["metrics"]["flags"][name] == true)
                .count()
        };
        let decision = json!({
            "primary":primary, "primary_passed":workloads[primary]["qualified"],
            "qualified":workloads.iter().filter(|w|w["qualified"]==true).count(),
            "warm_flags":flagged("warm"), "p99_flags":flagged("p99"), "peak_flags":flagged("peak"),
            "peak_unavailable":workloads.iter().filter(|w|w["metrics"]["peak_mib"].is_null()).count(),
        });
        Ok(json!({
            "plan":self.lock.plan,"workers":self.lock.workers, "binding":self.binding,
            "fixtures":manifest, "measured_calls_per_clock":calls,"measured_rows_per_clock":rows,
            "decision":decision,"workloads":workloads,
        }))
    }
}

pub(super) fn print(report: &Value) -> Result<()> {
    println!("Before → Reuse · 6 measured pairs per clock · peak through process exit");
    for (i, w) in report["workloads"]
        .as_array()
        .context("workloads")?
        .iter()
        .enumerate()
    {
        println!(
            "{i:02} · {} {} {} × {} k={} · qualified: {}",
            w["dataset"].as_str().context("dataset")?,
            w["route"].as_str().context("route")?,
            if w["scaled"] == true { "Scaled" } else { "Raw" },
            w["batch"],
            w["k"],
            w["qualified"]
        );
        let stats = &w["metrics"];
        calls::print_costs(stats, "call", "calls_per_second")?;
        let rate = &stats["rows_per_second"];
        println!(
            "    rows/s ↑ {:.1} → {:.1} · paired Δ {:+.1}",
            rate["previous"].as_f64().context("rate")?,
            rate["current"].as_f64().context("rate")?,
            rate["paired_delta"].as_f64().context("paired rate")?
        );
    }
    println!("Scaled Spambase · Dense 1 · {}", report["decision"]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compare::calls::Ledger;

    #[test]
    fn short_final_batch_and_inclusive_paired_thresholds() -> Result<()> {
        let request = Request {
            dataset: super::super::Dataset::Spam,
            rows: 425,
            route: "csr",
            batch: 32,
            scaled: true,
            k: 1,
            passes: 128,
            calls_per_pass: 14,
            csv_sha256: String::new(),
            model: 1,
        };
        let count = 14 * 128;
        let mut ledger = vec![];
        for histogram in [false, true] {
            for round in 0..=6 {
                let samples = SIDES.map(|mode| {
                    // Exactly five wins, -10% warm, +5% p99, +1 MiB peak.
                    let reuse = mode == "reuse";
                    let elapsed = if reuse && round != 5 {
                        900_000
                    } else {
                        1_000_000
                    };
                    let bins = if histogram {
                        vec![[if reuse { 105 } else { 100 }, count]]
                    } else {
                        vec![]
                    };
                    json!({"trial":{"round":round, "mode":mode, "wall_seconds":0.1,
                            "peak_at_exit_bytes":if reuse {3 << 20} else {2 << 20}},
                        "timing":{"load_ns":10, "first_ns":5, "setup_ns":null, "buffer_bytes":null,
                            "calls":count, "elapsed_ns":elapsed, "bins":bins}})
                });
                let [a, b] = samples;
                ledger.push(
                    json!({"round":round,"histogram":histogram,"busy":[],"accepted":true,
                    "waits":0, "samples":if round != 0 && round % 2 == 0 {[b,a]} else {[a,b]}}),
                );
            }
        }
        let replay = |data: &[Value]| -> Result<Value> {
            let ledger: Ledger = serde_json::from_value(json!(data))?;
            let (summary, guard) = ledger.verify(&SIDES, count, [None; 2])?;
            request.report(&summary, guard)
        };
        let r = replay(&ledger)?;
        assert_eq!(r["qualified"], true);
        assert_eq!(r["metrics"]["rows_per_second"]["previous"], 54_400_000.);
        assert_eq!(r["metrics"]["warm_ns"]["wins"], 5);
        assert_eq!(r["metrics"]["p99_change_percent"], 5.);
        for (idx, key, value) in [
            (1, "/samples/1/trial/peak_at_exit_bytes", Value::Null),
            (1, "/samples/1/timing/elapsed_ns", json!(1_000_000)),
        ] {
            let mut changed = ledger.clone();
            *changed[idx].pointer_mut(key).unwrap() = value;
            assert_eq!(replay(&changed)?["qualified"], false);
        }
        for idx in [8, 10, 12, 13] {
            let reuse = if idx == 13 { 0 } else { 1 };
            ledger[idx]["samples"][reuse]["timing"]["bins"][0][0] = json!(106);
        }
        let failed = replay(&ledger)?;
        assert_eq!(failed["metrics"]["flags"]["p99"], true);
        assert_eq!(failed["qualified"], false);
        Ok(())
    }
}
