//! Retain each CLI report and verify the balanced schedule before pairing.
use super::{
    AUDITED, Archive, Comparison, Dataset, Experiment, MODES, Method, PLAN, Quality, sha256,
};
use crate::compare::{
    atlas::Timing,
    trials::{
        self,
        costs::{Costs, check_cost},
    },
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Series {
    dataset: Dataset,
    method: Method,
    input_sha256: String,
    runs: Vec<Run>,
    binding_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Run {
    pub round: usize,
    pub mode: String,
    pub process: Timing,
    pub report: Value,
}

pub(super) fn members(ex: &Experiment, mode: &str) -> Result<Vec<String>> {
    ex.paired(ex.selected)?
        .iter()
        .take(if mode == MODES[0] { 1 } else { 3 })
        .map(|f| f.content_sha256.clone().context("missing native digest"))
        .collect()
}

impl Run {
    fn check(&self, ex: &Experiment, expected: &Quality) -> Result<[f64; 2]> {
        let cli = &self.report;
        let (elapsed, _) = check_cost(&self.process, cli)?;
        let load = cli["load_seconds"].as_f64().context("missing load time")?;
        let evaluate = cli["evaluate_seconds"]
            .as_f64()
            .context("missing evaluation time")?;
        ensure!(
            load > 0.
                && evaluate > 0.
                && load + evaluate <= elapsed + 1e-9
                && cli["member_sha256"] == json!(members(ex, &self.mode)?)
                && cli["stream"] == (self.mode == MODES[2])
                && cli["batch_size"] == 512
                && cli["threads"] == 1
                && cli["rows"] == expected.rows,
            "changed mode, model, batch size, thread count or operation times"
        );
        let metrics = &cli["metrics"];
        let actual: Quality = serde_json::from_value(metrics.clone())?;
        expected.check(&actual)?;
        ensure!(
            metrics["kind"] == "ranking"
                && metrics["ndcg_at_10"] == actual.at_k[3].ndcg
                && metrics["mrr_at_10"] == actual.at_k[3].mrr,
            "changed summary metrics"
        );
        Ok([load * 1e3, evaluate * 1e3])
    }
}

impl Series {
    pub(super) fn new(archive: &Archive, ex: &Experiment, runs: Vec<Run>) -> Result<Self> {
        let mut series = Self {
            dataset: ex.dataset,
            method: ex.selected,
            input_sha256: ex.inputs["validation"].csv_sha256.clone(),
            runs,
            binding_sha256: String::new(),
        };
        series.binding_sha256 = series.binding(archive)?;
        Ok(series)
    }

    fn binding(&self, archive: &Archive) -> Result<String> {
        let bytes = serde_json::to_vec(&json!([
            PLAN,
            AUDITED,
            archive.cli_sha256,
            archive.trace_sha256,
            self.dataset,
            self.method,
            self.input_sha256,
            self.runs
        ]))?;
        sha256(bytes.as_slice())
    }

    pub(super) fn check(
        &self,
        archive: &Archive,
        ex: &Experiment,
        q: &Comparison,
    ) -> Result<Value> {
        ensure!(
            self.dataset == ex.dataset
                && self.method == ex.selected
                && self.input_sha256 == ex.inputs["validation"].csv_sha256
                && self.binding_sha256 == self.binding(archive)?
                && self.runs.len() == 7 * MODES.len()
                && self
                    .runs
                    .iter()
                    .zip(trials::schedule(&MODES))
                    .all(|(r, (round, mode))| r.round == round && r.mode == mode),
            "changed serving inputs, timing record or process order"
        );
        let mut costs = [Costs::default(), Costs::default()];
        let mut load = [[[0.; 2]; 6]; 2];
        let mut evaluate = load;
        for run in &self.runs {
            let expected = if run.mode == MODES[0] {
                &q.single
            } else {
                &q.mean
            };
            let [load_ms, evaluate_ms] = run.check(ex, expected)?;
            for (i, pair) in MODES.windows(2).enumerate() {
                if let Some(arm) = pair.iter().position(|&mode| mode == run.mode) {
                    costs[i].add(run.round, arm, &run.process, &run.report)?;
                    if run.round != 0 {
                        load[i][run.round - 1][arm] = load_ms;
                        evaluate[i][run.round - 1][arm] = evaluate_ms;
                    }
                }
            }
        }
        let mut result = json!({"dataset":self.dataset, "method":self.method});
        for (i, cost) in costs.into_iter().enumerate() {
            let mut summary = cost.summary(&[MODES[i], MODES[i + 1]]);
            summary["load_ms"] = json!(trials::metric(load[i], false));
            summary["evaluate_ms"] = json!(trials::metric(evaluate[i], false));
            result[["resident_vs_single", "stream_vs_resident"][i]] = summary;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compare::{document, paired::ranking};
    use std::path::Path;

    // Use the archived reports for valid process-level examples. The replay
    // also checks them against independently sorted lists, outside this test.
    #[test]
    fn reject_rebound_member_schedule_metrics_and_costs() -> Result<()> {
        let root = Path::new("..").join(ranking::RESULTS);
        let study: ranking::Study = document(root.join(ranking::FILE))?;
        let ex = &study.experiments[0];
        let mut archive: Archive = document(root.join(super::super::FILE))?;
        let series = archive.serving.remove(0);
        let quality = |i: usize| -> Result<Quality> {
            Ok(serde_json::from_value(
                series.runs[i].report["metrics"].clone(),
            )?)
        };
        let q = Comparison {
            dataset: ex.dataset,
            method: ex.selected,
            split: "validation".into(),
            model_bytes: ex.paired(ex.selected)?.map(|f| f.model_bytes),
            single: quality(0)?,
            mean: quality(1)?,
            single_reversed: quality(0)?,
            mean_reversed: quality(1)?,
        };
        let check = |mut s: Series| -> Result<Value> {
            s.binding_sha256 = s.binding(&archive)?;
            s.check(&archive, ex, &q)
        };
        let original = series.check(&archive, ex, &q)?;
        let copy = || serde_json::from_value::<Series>(json!(series)).unwrap();
        let mut edited = copy();
        edited.runs[0].process.wall_seconds += 2.;
        assert!(edited.check(&archive, ex, &q).is_err());
        // Round zero still has to pass output checks but never enters a median.
        assert_eq!(check(edited)?, original);
        for i in 0..7 {
            let mut s = copy();
            match i {
                0 => s.runs.swap(1, 2),
                1 => s.runs[1].report["member_sha256"]
                    .as_array_mut()
                    .unwrap()
                    .reverse(),
                2 => s.runs[2].report["stream"] = json!(false),
                3 => s.runs[3].report["metrics"]["at_k"][2]["map"] = json!(2.),
                4 => s.runs[4].report["load_seconds"] = s.runs[4].report["elapsed_seconds"].clone(),
                5 => s.runs[5].report["metrics"]["positive_rows"] = json!(0),
                _ => {
                    s.runs.pop();
                }
            }
            assert!(check(s).is_err(), "change {i} accepted");
        }
        let mut missing = copy();
        missing.runs[3].process.peak_rss_bytes = None;
        let summary = check(missing)?;
        assert!(summary["resident_vs_single"]["peak_mib"].is_null());
        assert_eq!(
            summary["stream_vs_resident"],
            original["stream_vs_resident"]
        );
        Ok(())
    }
}
