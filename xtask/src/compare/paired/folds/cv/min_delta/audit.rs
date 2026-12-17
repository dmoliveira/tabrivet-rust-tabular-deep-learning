//! Rebuild historical and new outputs without running a model. The old
//! study supplies the split, fold order, curves and all unchanged predictions.
use super::{
    super::{Table, jobs::without_cost, metrics, out_of_fold::reconstruct},
    Case, Forecast, K, PLAN, Published, SEEDS, SOURCES, curves_hash, pair,
};
use crate::compare::valid_hash;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

/// Only a different selection can change the model, outer scores or
/// secondary selection scores. All counts and identities stay fixed.
fn check_margin(
    name: &str,
    original: &Value,
    report: &Value,
    plan: &[Forecast],
    curves: &[Vec<f64>],
) -> Result<()> {
    let mut expected = original.clone();
    for (fold, prediction) in plan.iter().enumerate() {
        let target = &mut expected["folds"][fold];
        let fit = &report["folds"][fold];
        let choice = &prediction.margin;
        choice.check(name, fit, &curves[fold])?;
        target["completed_epochs"] = choice.completed.into();
        if prediction.changed() {
            target["best_epoch"] = choice.selected.into();
            ensure!(fit["content_sha256"].as_str().is_some_and(valid_hash));
            target["content_sha256"] = fit["content_sha256"].clone();
            target["metrics"] = fit["metrics"].clone();
            for &key in metrics::fields(name) {
                let score = fit["selection"][key]
                    .as_f64()
                    .context("missing validation score")?;
                ensure!(score >= 0. && (key == "log_loss" || score <= 1.));
                target["selection"][key] = score.into();
            }
        }
    }
    // Calculated independently from the individual predictions below.
    for key in ["pooled", "equal_fold", "out_of_fold"] {
        expected[key] = report[key].clone();
    }
    ensure!(
        expected == *report,
        "changed folds, inputs or same-epoch model"
    );
    Ok(())
}

impl Case {
    pub(super) fn verify(
        &self,
        dataset: usize,
        cli: &str,
        old: &Published,
        plan: &[Forecast],
    ) -> Result<Value> {
        let source = SOURCES[dataset];
        let name = source.name;
        ensure!(self.dataset == name && self.histories_sha256.len() == self.processes.len());
        let start = dataset * SEEDS.len();
        let traces = &old.traces[start..start + SEEDS.len()];
        let mut outcomes = vec![[Value::Null, Value::Null]; SEEDS.len()];
        let mut hashes = self.histories_sha256.iter();
        let cost = pair(dataset, &format!("{PLAN}/{name}")).verify(
            &self.processes,
            cli,
            &old.cv,
            |row, arm, index, original| {
                let report = without_cost(row.report.clone())?;
                let decisions = &plan[index * K..][..K];
                let curves = &traces[index].histories;
                let expected = curves
                    .iter()
                    .zip(decisions)
                    .map(|(curve, fit)| {
                        if arm == 0 {
                            curve.as_slice()
                        } else {
                            &curve[..fit.margin.completed]
                        }
                    })
                    .collect::<Vec<_>>();
                ensure!(
                    hashes.next() == Some(&curves_hash(&expected)?),
                    "wrong validation history prefix"
                );
                let previous = &mut outcomes[index][arm];
                if !previous.is_null() {
                    ensure!(
                        *previous == report,
                        "repeated seed gave a different outcome"
                    );
                    return Ok(());
                }
                let mut baseline = without_cost(original.clone())?;
                baseline["out_of_fold"] =
                    old.exports["summaries"][dataset]["seeds"][index]["file"].clone();
                if arm == 0 {
                    ensure!(report == baseline, "strict model, CSV or scores changed");
                } else {
                    check_margin(name, &baseline, &report, decisions, curves)?;
                }
                *previous = report;
                Ok(())
            },
        )?;
        let (table, _) = Table::read(source)?;
        let mut changes = self.changes.iter();
        let mut seeds = vec![];
        for (i, (reports, decisions)) in outcomes.iter().zip(plan.as_chunks::<K>().0).enumerate() {
            let margin = &reports[1];
            let mut values = traces[i].predictions.clone();
            for fit in decisions.iter().filter(|f| f.changed()) {
                let change = changes.next().context("missing changed predictions")?;
                ensure!(
                    change.seed == fit.seed
                        && change.fold == fit.fold
                        && change.content_sha256 == margin["folds"][fit.fold]["content_sha256"],
                    "wrong fold, model or seed in changed predictions"
                );
                values[fit.fold].clone_from(&change.predictions);
            }
            metrics::verify(name, &table, &values, margin)?;
            let (file, ..) = reconstruct(name, &table, &values)?;
            ensure!(
                margin["out_of_fold"] == file,
                "incorrect margin prediction file"
            );
            let epochs = [
                decisions.iter().map(|f| f.strict.completed).sum::<usize>(),
                decisions.iter().map(|f| f.margin.completed).sum::<usize>(),
            ];
            let primary = metrics::fields(name)[0];
            let folds = decisions
                .iter()
                .map(|f| {
                    json!({"curve":traces[i].histories[f.fold],
                    "accepted":[f.strict.accepted,f.margin.accepted],
                    "completed":[f.strict.completed,f.margin.completed],
                    "outer":reports.each_ref().map(|r| &r["folds"][f.fold]["metrics"][primary])})
                })
                .collect::<Vec<_>>();
            seeds.push(json!({"seed":SEEDS[i], "epochs":epochs,"folds":folds,
                "changed":decisions.iter().filter(|f|f.changed()).count(),
                "pooled":reports.each_ref().map(|r| &r["pooled"]),
                "equal_fold":reports.each_ref().map(|r| &r["equal_fold"])}));
        }
        ensure!(changes.next().is_none(), "extra predictions");
        let mean = |field: &str, arm: usize| {
            metrics::mean(
                name,
                &outcomes
                    .iter()
                    .map(|s| s[arm][field].clone())
                    .collect::<Vec<_>>(),
            )
        };
        let epochs = [
            plan.iter().map(|f| f.strict.completed).sum::<usize>(),
            plan.iter().map(|f| f.margin.completed).sum::<usize>(),
        ];
        let design = super::super::design(name);
        Ok(
            json!({"dataset":name, "seeds":seeds, "epochs":epochs, "changed":self.changes.len(),
            "patience":design.patience,"limit":design.epochs,
            "pooled":[mean("pooled",0)?,mean("pooled",1)?],
            "equal_fold":[mean("equal_fold",0)?,mean("equal_fold",1)?],
            "cost":cost}),
        )
    }
}
