//! Check input IDs, partition hashes, model assignments and costs before
//! computing any seed means. Never mix old tree and new native timings.
use super::{
    super::{self as folds, partition::Audit},
    Archive, FILE, K, Observation, PLAN, Predictions, RESULTS, SEED, SEEDS, SELECTION, SOURCES,
    TRACE, Table, design, digest, metrics, model, recipe, records, reference, sha256,
};
use crate::compare::{document, paired::valid_hash, report::median};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

pub(super) fn check_cost(
    process: &crate::compare::atlas::Timing,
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

fn exit_costs(rows: &[Observation], split_bytes: usize, selection_bytes: u64) -> Result<Value> {
    let mut operations = vec![];
    let mut wall = vec![];
    let mut rss = vec![];
    let mut internal = vec![];
    for r in rows {
        let (elapsed, peak) = check_cost(&r.process, &r.report)?;
        wall.push(r.process.wall_seconds * 1e3);
        operations.push(elapsed * 1e3);
        if let Some(bytes) = r.process.peak_rss_bytes {
            rss.push(bytes)
        }
        if let Some(bytes) = peak {
            internal.push(bytes);
        }
    }
    rss.sort_unstable();
    let bytes = (rss.len() == SEEDS.len()).then(|| rss[1]);
    internal.sort_unstable();
    let pre_report = (internal.len() == SEEDS.len()).then(|| internal[1]);
    Ok(
        json!({"wall_ms":median(&mut wall),"operation_ms":median(&mut operations),
        "peak_bytes":bytes,"peak_mib":bytes.map(|b|b as f64/1_048_576.),
        "pre_report_bytes":pre_report,"pre_report_mib":pre_report.map(|b|b as f64/1_048_576.),
        "split_bytes":split_bytes,"selection_bytes":selection_bytes}),
    )
}

pub(super) fn selection(name: &str, fit: &Value, history: &[f64]) -> Result<()> {
    let super::Design {
        epochs, patience, ..
    } = design(name);
    ensure!(!history.is_empty() && history.len() <= epochs);
    let mut best = 0;
    let cost = |v: f64| if name == "motion" { v } else { 1. - v };
    for (i, &score) in history.iter().enumerate() {
        ensure!(score >= 0. && (name == "motion" || score <= 1.) && i - best <= patience);
        if cost(score) < cost(history[best]) {
            best = i;
        }
    }
    ensure!(
        fit["best_epoch"] == best + 1
            && fit["completed_epochs"] == history.len()
            && history.len() == epochs.min(best + 1 + patience)
            && fit["selection"][metrics::fields(name)[0]] == history[best],
        "expected earliest best on the fixed selection set"
    );
    Ok(())
}

#[derive(Default)]
struct Motion {
    old: BTreeMap<(u64, usize), Vec<f64>>,
    changed_epochs: usize,
    changed_models: usize,
    changed_classes: usize,
    changed_values: usize,
    max_delta: f64,
}

impl Motion {
    fn compare(
        &mut self,
        reference: &Value,
        seed: u64,
        id: usize,
        fit: &Value,
        values: &[f64],
    ) -> Result<()> {
        let prev = self
            .old
            .remove(&(seed, id))
            .context("missing Motion predictions")?;
        ensure!(prev.len() == values.len());
        for (i, (&a, &b)) in prev.iter().zip(values).enumerate() {
            if i % 7 == 0 {
                self.changed_classes += usize::from(a != b);
            } else {
                self.changed_values += usize::from(a != b);
                self.max_delta = self.max_delta.max((a - b).abs());
            }
        }
        self.changed_epochs += usize::from(fit["best_epoch"] != reference["epoch"]);
        self.changed_models += usize::from(fit["content_sha256"] != reference["content_sha256"]);
        Ok(())
    }
}

impl Observation {
    fn check_inputs(&self, index: usize, seed: u64, audit: &Audit) -> Result<()> {
        let source = SOURCES[index];
        let (rows, groups) = [(288, 8), (238, 28), (1390, 4)][index];
        let r = &self.report;
        ensure!(
            self.dataset == source.name
                && self.seed == seed
                && self.recipe_sha256 == sha256(recipe(source, seed)?.as_bytes())?
                && r["group"] == source.id
                && r["training_seed"] == seed
                && r["split_seed"] == SEED
                && r["source"] == audit.preview["input"]
                && r["selection"] == json!({"rows":rows,"groups":groups,"sha256":SELECTION[index]})
                && r["folds"].as_array().is_some_and(|f| f.len() == K)
                && r.get("weighted").is_none(),
            "changed group, schedule or inputs"
        );
        for (id, expected) in audit.folds.iter().enumerate() {
            let f = &r["folds"][id];
            let counts = &expected.grouped;
            ensure!(
                f["fold"] == id
                    && f["model"] == model(id)
                    && f["content_sha256"].as_str().is_some_and(valid_hash)
                    && f["train"]
                        == json!({"rows":counts.train_rows,"groups":counts.train_ids,"sha256":expected.train_sha256})
                    && f["outer"]
                        == json!({"rows":counts.held_rows,"groups":counts.held_ids,"sha256":expected.validation_sha256})
                    && f["selection"]["rows"] == rows
                    && f["selection"]["kind"] == f["metrics"]["kind"]
                    && f.get("weighted").is_none(),
                "changed fold {id}"
            );
        }
        Ok(())
    }
}

fn summary(dataset: &str, engine: &str, scores: &[Value]) -> Result<Value> {
    let avg = |field: &str| {
        metrics::mean(
            dataset,
            &scores.iter().map(|s| s[field].clone()).collect::<Vec<_>>(),
        )
    };
    ensure!(scores.len() == SEEDS.len());
    let pooled = avg("pooled")?;
    let equal = avg("equal_fold")?;
    let mut delta = json!({});
    for &field in metrics::fields(dataset) {
        delta[field] = (equal[field].as_f64().unwrap() - pooled[field].as_f64().unwrap()).into();
    }
    Ok(json!({"dataset":dataset,"engine":engine,"seeds":scores,
        "pooled":pooled,"equal_fold":equal,"delta":delta}))
}

/// Both chart sets can use the same verified traversal of the historical trace.
pub(in crate::compare) fn verified(root: &Path) -> Result<(Value, folds::Study)> {
    verified_with(root, |_, _, _| Ok(()))
}

pub(super) fn verified_with(
    root: &Path,
    mut visit: impl FnMut(&Table, &Observation, &[Vec<f64>]) -> Result<()>,
) -> Result<(Value, folds::Study)> {
    let reference = reference()?;
    let file = root.join(FILE);
    if root == Path::new(RESULTS) {
        ensure!(
            digest(&file)? == super::AUDITED,
            "changed published cross-validation run"
        );
    }
    let archive: Archive = document(file)?;
    ensure!(
        archive.version == 1
            && archive.protocol_sha256 == PLAN
            && archive.folds_sha256 == folds::AUDITED
            && valid_hash(&archive.cli_sha256)
            && archive.processes.len() == SOURCES.len() * SEEDS.len(),
        "changed cross-validation archive"
    );
    let mut motion = Motion::default();
    let old = folds::verified_with(Path::new(RESULTS), |id, r| {
        if r.method == "TabRivet" {
            motion
                .old
                .insert((r.seed, id), r.predictions["test"].clone());
        }
    })?;
    let mut records =
        records::Reader::<{ 1 << 20 }>::open(&root.join(TRACE), &archive.trace_sha256)?;
    let mut summaries = Vec::new();
    for (i, source) in SOURCES.into_iter().enumerate() {
        let (table, audit) = Table::read(source)?;
        let name = source.name;
        let mut bytes = 0;
        for id in 0..K {
            let [train, held] = table.csvs(&table.grouped, id)?;
            bytes += train.len() + held.len();
        }
        let selection_bytes = Path::new("examples")
            .join(name)
            .join("validation.csv")
            .metadata()?
            .len();
        let processes = &archive.processes[i * SEEDS.len()..(i + 1) * SEEDS.len()];
        let mut seeds = Vec::new();
        for (j, row) in processes.iter().enumerate() {
            row.check_inputs(i, SEEDS[j], &audit)?;
            let mut predictions = Vec::new();
            let r = &row.report;
            let binding = row.binding(&archive.cli_sha256)?;
            for (id, hash) in row.exports.iter().enumerate() {
                let item: Predictions = records.next(Some(hash))?;
                let fit = &r["folds"][id];
                ensure!(
                    item.seed == row.seed
                        && item.fold == id
                        && item.dataset == name
                        && item.process_sha256 == binding,
                    "export not bound to its original worker, timing, model, fold and inputs"
                );
                selection(name, fit, &item.selection_history)?;
                if name == "motion" {
                    let original = &reference["datasets"][K + id]["fits"][j]["TabRivet"];
                    motion.compare(original, row.seed, id, fit, &item.values)?;
                }
                predictions.push(item.values);
            }
            metrics::verify(name, &table, &predictions, r)
                .with_context(|| format!("{name} seed {}", row.seed))?;
            visit(&table, row, &predictions)?;
            seeds.push(json!({"seed":row.seed,"pooled":r["pooled"],"equal_fold":r["equal_fold"]}));
        }
        let mut result = summary(name, "TabRivet", &seeds)?;
        result["cost"] = exit_costs(processes, bytes, selection_bytes)?;
        summaries.push(result);
    }
    records.finish()?;
    ensure!(motion.old.is_empty());
    let mut previous = vec![];
    for method in ["TabRivet", "XGBoost"] {
        let mut seeds = vec![];
        for (j, r) in old.outcomes("people", method)?.iter().enumerate() {
            let scores = (0..K)
                .map(|i| reference["datasets"][K + i]["fits"][j][method]["scores"]["test"].clone())
                .collect::<Vec<_>>();
            seeds.push(json!({"seed":r.seed,"pooled":r.score,"equal_fold":metrics::mean("motion",&scores)?,"folds":scores}));
        }
        previous.push(summary("motion", method, &seeds)?);
    }
    let comparison = json!({"changed_epochs":motion.changed_epochs,"changed_models":motion.changed_models,
        "changed_classes":motion.changed_classes,"changed_probabilities":motion.changed_values,
        "max_probability_delta":motion.max_delta});
    Ok((
        json!({"archive":archive,"summaries":summaries,"previous_motion":previous,"motion_comparison":comparison}),
        old,
    ))
}

#[test]
fn ties_keep_the_earliest_epoch_and_do_not_reset_patience() {
    let mut fit = json!({"best_epoch":2, "completed_epochs":6,"selection":{"ndcg_at_10":0.8}});
    let scores = [0.6, 0.8, 0.8, 0.7, 0.6, 0.8];
    selection("cars", &fit, &scores).unwrap();
    fit["best_epoch"] = 3.into();
    assert!(selection("cars", &fit, &scores).is_err());
    fit["completed_epochs"] = 7.into();
    assert!(selection("cars", &fit, &[0.6, 0.8, 0.8, 0.7, 0.6, 0.8, 0.7]).is_err());
}
