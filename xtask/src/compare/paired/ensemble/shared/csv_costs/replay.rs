use super::*;
use crate::compare::{
    calls::Guard,
    report::median,
    trials::{self, metric},
};

impl Reference {
    pub(super) fn requests(&self, workers: &builds::Workers<String>) -> Result<[String; 2]> {
        let [a, b] = [0, 1].map(|i| {
            let key = (&self.job, &workers.calls[i], &workers.alloc[i]);
            sha256(serde_json::to_vec(&key)?.as_slice())
        });
        Ok([a?, b?])
    }

    pub(super) fn check_probes(&self, pair: &[Probe; 2]) -> Result<[u64; 2]> {
        let job = &self.job;
        ensure!(
            pair[0].result == pair[1].result,
            "different CSV results across builds"
        );
        let mut expected = self.result.clone();
        if !job.export {
            // Cross-platform libm can differ in the last digits. The probes
            // and all timed summaries on the same host must agree exactly.
            let loss = |r: &Value| r["metrics"]["log_loss"].as_f64().context("missing loss");
            let actual = loss(&pair[0].result)?;
            let reference = loss(&expected)?;
            ensure!(
                (actual - reference).abs() <= (reference * 1e-13).max(2e-15),
                "changed loss"
            );
            expected["metrics"]["log_loss"] = json!(actual);
        }
        let mut requests = [0; 2];
        for (i, p) in pair.iter().enumerate() {
            let e = p.events;
            ensure!(
                p.input_sha256 == job.input_sha256
                    && p.member_sha256 == job.member_sha256
                    && p.stream == (job.mode == "stream")
                    && p.batch_size == 512
                    && p.result == expected
                    && e.allocations > 0
                    && e.allocations == e.frees
                    && e.allocated_bytes > 0
                    && e.allocated_bytes == e.freed_bytes,
                "mismatched probe or unbalanced counters"
            );
            requests[i] = e
                .allocations
                .checked_add(e.reallocations)
                .context("request count overflow")?;
        }
        Ok(requests)
    }

    pub(super) fn check_sample(
        &self,
        sample: &Sample,
        result: &Value,
        serial: usize,
        arm: usize,
        request: &str,
    ) -> Result<f64> {
        let job = &self.job;
        let (elapsed, _) = costs::check_cost(&sample.process, &sample.report)?;
        let load = sample.report["load_seconds"]
            .as_f64()
            .context("load time")?;
        let key = if job.export {
            "predict_seconds"
        } else {
            "evaluate_seconds"
        };
        let operation = sample.report[key].as_f64().context("operation time")?;
        let mut expected = result.clone();
        for (k, value) in [
            ("load_seconds", json!(load)),
            (key, json!(operation)),
            ("member_sha256", json!(job.member_sha256)),
            ("stream", json!(job.mode == "stream")),
            ("batch_size", json!(512)),
            ("threads", json!(1)),
        ] {
            expected[k] = value;
        }
        if job.export {
            expected["output"] = json!(format!("{serial}.csv"));
        }
        ensure!(
            sample.serial == serial
                && sample.side == SIDES[arm]
                && sample.request_sha256 == request
                && load > 0.
                && operation > 0.
                && load + operation <= elapsed
                && costs::without_cost(sample.report.clone())? == expected,
            "wrong request, result or timing for process {serial}"
        );
        Ok(operation * 1e3)
    }

    pub(super) fn replay(&self, w: &Workload, hashes: &builds::Workers<String>) -> Result<Value> {
        ensure!(self.job == w.job, "changed job");
        let counts = self.check_probes(&w.probes)?;
        let bytes = w.probes.each_ref().map(|p| p.events.allocated_bytes);
        let requests = self.requests(hashes)?;
        let mut operation = [[0.; 2]; 6];
        let mut wall = [[0.; 2]; 6];
        let mut peak = [[0.; 2]; 6];
        let mut complete = true;
        let mut waits = 0usize;
        let mut serial = 0;
        let mut round = 0;
        let schedule = trials::schedule(&SIDES).collect::<Vec<_>>();
        for attempt in &w.attempts {
            let pair = schedule
                .as_chunks::<2>()
                .0
                .get(round)
                .context("extra timing pair")?;
            ensure!(
                attempt.round == round
                    && !attempt.histogram
                    && attempt.accepted == attempt.busy.is_empty()
                    && attempt.busy.iter().all(|s| Guard::detects(s))
                    && attempt.samples[0].is_some()
                    && (!attempt.accepted || attempt.samples[1].is_some()),
                "incomplete pair or unjustified retry"
            );
            waits = waits.checked_add(attempt.waits).context("wait overflow")?;
            for (sample, &(_, side)) in attempt.samples.iter().flatten().zip(pair) {
                let arm = usize::from(side == SIDES[1]);
                let ms =
                    self.check_sample(sample, &w.probes[arm].result, serial, arm, &requests[arm])?;
                serial += 1;
                if attempt.accepted && round > 0 {
                    operation[round - 1][arm] = ms;
                    wall[round - 1][arm] = sample.process.wall_seconds * 1e3;
                    if let Some(n) = sample.process.peak_rss_bytes {
                        peak[round - 1][arm] = n as f64;
                    } else {
                        complete = false;
                    }
                }
            }
            round += usize::from(attempt.accepted);
        }
        ensure!(round == 7, "incomplete timing schedule");
        let mut changes = operation.map(|[a, b]| 100. * (b - a) / a);
        ensure!(changes.iter().all(|p| p.is_finite()));
        let percent = median(&mut changes);
        let operation = metric(operation, false);
        let peak_bytes = complete.then(|| metric(peak, false));
        let peak_mib = complete.then(|| metric(peak.map(|p| p.map(|n| n / 1_048_576.)), false));
        let minimum = if w.job.mode == "resident" {
            2 * w.job.rows as u64
        } else {
            0
        };
        let heap_ok = counts[0]
            .checked_sub(counts[1])
            .is_some_and(|saved| saved >= minimum)
            && bytes[1] <= bytes[0];
        Ok(json!({
            "job":w.job, "requests":counts, "allocated_bytes":bytes, "heap_ok":heap_ok,
            "result":w.probes[0].result, "operation_ms":operation, "wall_ms":metric(wall, false),
            "peak_bytes":peak_bytes, "peak_mib":peak_mib, "paired_percent":percent,
            "faster":percent <= -5. && operation.wins >= 5, "time_flag":percent > 5.,
            "peak_flag":peak_mib.map(|m| m.paired_delta > 1.),
            "checked_processes":serial, "waits":waits, "rejected_attempts":w.attempts.len()-round
        }))
    }
}

impl Archive {
    pub(super) fn verify(&self, refs: &[Reference], local: Option<&Path>) -> Result<Value> {
        self.workers.check()?;
        ensure!(
            self.protocol_sha256 == PROTOCOL
                && self.probe_sha256 == PROBE
                && self.reference_sha256 == super::super::AUDITED
                && self.workloads.len() == refs.len(),
            "changed CSV study"
        );
        let mut results = vec![];
        for (index, (r, w)) in refs.iter().zip(&self.workloads).enumerate() {
            if let Some(dir) = local {
                let path = measure::ledger(dir, index);
                ensure!(
                    json!(measure::attempts(&path)?) == json!(w.attempts),
                    "changed attempt ledger"
                );
            }
            results.push(
                r.replay(w, &self.workers)
                    .with_context(|| format!("workload {index}"))?,
            );
        }
        Ok(
            json!({"workers":self.workers, "workloads":results, "primary":results[10],
            "adopt":results.iter().all(|w| w["heap_ok"] == true)}),
        )
    }
}
