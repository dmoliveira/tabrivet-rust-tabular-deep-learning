//! Compute rates from the number of *actual* rows, including the short
//! final batch. The two clocks have different jobs and never share samples.
use super::{BoundLedger, Experiment, Request, Study, calls, ledger};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

impl Request {
    fn report(&self, summary: &calls::Summary, guard: Value) -> Result<Value> {
        Ok(summary.batch_report(serde_json::to_value(self)?, self.rows * self.passes, guard))
    }

    pub(super) fn replay(
        &self,
        experiment: Experiment,
        run: &BoundLedger,
        pair: &[Value; 2],
    ) -> Result<Value> {
        let sides = experiment.sides();
        if experiment == Experiment::Residual {
            run.attempts.check_outputs(sides, pair.each_ref())?;
        }
        let count = self.calls_per_pass * self.passes;
        let (summary, guard) = run.attempts.verify(sides, count, [None; 2])?;
        self.report(&summary, guard)
    }
}

impl Study {
    pub(super) fn analyze(&self, experiment: Experiment, local: Option<&Path>) -> Result<Value> {
        let (manifest, work) = self.lock.check(experiment, &self.binding, local)?;
        let indices = experiment.indices();
        ensure!(
            self.runs.len() == indices.len(),
            "missing or extra timing case"
        );
        let mut primary = None;
        let mut workloads = Vec::with_capacity(indices.len());
        let (mut calls, mut rows) = (0, 0);
        for (i, (index, run)) in indices.into_iter().zip(&self.runs).enumerate() {
            let w = &work[index];
            let pair = &self.lock.probes[index];
            run.check_binding(
                &self.lock.plan,
                &self.binding,
                pair,
                local.map(|dir| ledger(dir, i)),
            )?;
            if experiment.primary(w) {
                primary = Some(i);
            }
            workloads.push(w.replay(experiment, run, pair)?);
            calls += 12 * w.calls_per_pass * w.passes;
            rows += 12 * w.passes * w.rows;
        }
        ensure!(
            (calls, rows) == experiment.totals(),
            "changed protocol totals"
        );
        let primary = primary.context("missing primary comparison")?;
        let decision = experiment.decision(&workloads, primary);
        let mut report = json!({
            "plan":self.lock.plan,"workers":self.lock.workers, "binding":self.binding,
            "fixtures":manifest, "measured_calls_per_clock":calls,"measured_rows_per_clock":rows,
            "decision":decision,"workloads":workloads,
        });
        if let Some(heap) = &self.lock.heap {
            report["heap"] = heap.owned_report(&self.lock.probes)?;
        }
        Ok(report)
    }
}

pub(super) fn print(experiment: Experiment, report: &Value) -> Result<()> {
    let (title, primary) = match experiment {
        Experiment::Reuse => ("Before → Reuse", "Dense 1"),
        Experiment::Residual => ("Generic → Fixed", "Rows 32 · top 1"),
    };
    println!("{title} · 6 measured pairs per clock · peak through process exit");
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
        calls::print_batch(w)?;
    }
    println!("Scaled Spambase · {primary} · {}", report["decision"]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::SIDES;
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
