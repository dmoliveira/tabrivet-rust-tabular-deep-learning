//! Recompute selections from the logged scores. No trained model, temporary
//! run directory or training backend is needed to verify an archive.
use super::{
    Archive, METRIC, MODES, PLAN, RECIPE, SEARCH, SEEDS, grid, hash, model, numbers, plan,
    schedule, settings,
};
use crate::{
    compare::{trials::costs::Costs, valid_hash},
    install::sha256,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

fn check_fit(fit: &Value, id: usize, seed: u64, patience: usize) -> Result<f64> {
    let curve: Vec<[f64; 2]> = serde_json::from_value(fit["curve"].clone())?;
    ensure!((1..=25).contains(&curve.len()));
    let mut loss = f64::INFINITY;
    let mut best = 0;
    for (i, &[ndcg, mrr]) in curve.iter().enumerate() {
        ensure!((0.0..=1.).contains(&ndcg) && (0.0..=1.).contains(&mrr));
        ensure!(i - best < patience, "curve continues after stopping");
        if 1. - ndcg < loss {
            best = i + 1;
            loss = 1. - ndcg;
        }
    }
    let n = curve.len();
    ensure!(
        n == 25 || n == best + patience,
        "truncated validation history"
    );
    let [ndcg, mrr] = curve[best - 1];
    ensure!(fit["content_sha256"].as_str().is_some_and(valid_hash));
    let expected = json!({"model":model(id,seed),"seed":seed,"score":loss,
        "best_epoch":best,"completed_epochs":n,"content_sha256":fit["content_sha256"],
        "curve":curve,"metrics":{"kind":"ranking","rows":238,"groups":28,
            "skipped_zero_gain":5,"ndcg_at_10":ndcg,"mrr_at_10":mrr}});
    ensure!(*fit == expected, "incorrect trial {id}, seed {seed}");
    Ok(loss)
}

fn check_trial(trial: &Value, id: usize) -> Result<()> {
    let mut expected = settings(id);
    let patience = expected["training"]["patience"].as_u64().unwrap() as usize;
    let runs = trial["runs"].as_array().context("missing fits")?;
    ensure!(runs.len() == SEEDS.len());
    let mut scores = Vec::new();
    for (fit, seed) in runs.iter().zip(SEEDS) {
        scores.push(check_fit(fit, id, seed, patience)?);
    }
    let mean = scores.iter().sum::<f64>() / 3.;
    let variance = scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / 3.;
    expected["mean_score"] = mean.into();
    expected["stddev"] = variance.sqrt().into();
    expected["buffers"] = json!({"shuffle_rows":1024,"shuffle_bytes":20608,
        "max_shuffle_batches":1024,"batch_bytes":9984});
    expected["runs"] = trial["runs"].clone();
    ensure!(
        *trial == expected,
        "incorrect settings or validation summary for trial {id}"
    );
    Ok(())
}

pub(super) fn board(study: &Archive, seed: Option<u64>) -> Value {
    ranked(study, seed, numbers(seed))
}

pub(super) fn ranked(study: &Archive, seed: Option<u64>, ids: Vec<usize>) -> Value {
    let mut trials = ids
        .iter()
        .map(|&n| &study.trials[n - 1])
        .collect::<Vec<_>>();
    let score = |t: &Value| t["mean_score"].as_f64().unwrap();
    trials.sort_by(|a, b| score(a).total_cmp(&score(b)));
    let mut result = json!({"metric":METRIC,"inputs":study.inputs,"leaderboard":trials,
        "selected_config":"selected.yaml","selected_model":trials[0]["runs"][0]["model"]});
    if let Some(seed) = seed {
        result["sampling"] = json!({"seed":seed,"total_trials":12,"numbers":ids});
    }
    result
}

fn summary(study: &Archive, seed: Option<u64>, full: f64) -> Value {
    let report = board(study, seed);
    let trials = report["leaderboard"].as_array().unwrap();
    let mut completed = 0;
    let mut selected = 0;
    for fit in trials.iter().flat_map(|t| t["runs"].as_array().unwrap()) {
        completed += fit["completed_epochs"].as_u64().unwrap();
        selected += fit["best_epoch"].as_u64().unwrap();
    }
    let loss = trials[0]["mean_score"].as_f64().unwrap();
    json!({"search_seed":seed,"numbers":numbers(seed),"fits":3*trials.len(),
        "epochs":completed,"selected_epochs":selected,"winner":trials[0]["number"],
        "ndcg":1.-loss,"gap":loss-full,
        "order":trials.iter().map(|t|&t["number"]).collect::<Vec<_>>()})
}

pub(super) fn summarize(study: Archive) -> Result<Value> {
    ensure!(
        study.version == 1
            && study.protocol_sha256 == PLAN
            && study.recipe_sha256 == RECIPE
            && valid_hash(&study.cli_sha256)
            && study.trials.len() == 12
            && study.processes.len() == schedule().count(),
        "incorrect search identity or length"
    );
    for (i, trial) in study.trials.iter().enumerate() {
        check_trial(trial, i + 1)?;
    }
    let mut costs = Costs::default();
    for (row, (round, mode, seed)) in study.processes.iter().zip(schedule()) {
        ensure!(
            row.round == round
                && row.mode == mode
                && row.search_seed == seed
                && row.grid_sha256 == sha256(grid(seed)?.as_bytes())?
                && row.plan_sha256 == hash(&plan(seed))?
                && row.board_sha256 == hash(&board(&study, seed))?
                && row.binding_sha256 == row.binding(&study.cli_sha256)?,
            "changed {mode} search, leaderboard or costs in round {round}"
        );
        ensure!(
            row.fit_seconds.len() == numbers(seed).len() * 3
                && row.fit_seconds.iter().all(|&s| s > 0.)
                && row.memory.as_object().is_some_and(|m| m.len() == 2),
            "incorrect fit times or peak"
        );
        // The tuning CLI reports one duration for each sequential fit.
        // This sum excludes preflight. Wall time spans the entire command.
        let mut memory = row.memory.clone();
        memory["elapsed_seconds"] = row.fit_seconds.iter().sum::<f64>().into();
        costs.add(round, usize::from(seed.is_some()), &row.process, &memory)?;
    }
    let full = board(&study, None)["leaderboard"][0]["mean_score"]
        .as_f64()
        .unwrap();
    let summaries = [None]
        .into_iter()
        .chain(SEARCH.map(Some))
        .map(|seed| summary(&study, seed, full))
        .collect::<Vec<_>>();
    Ok(json!({"archive":study,"summaries":summaries,"cost":costs.summary(&MODES)}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn study() -> Archive {
        serde_json::from_str(include_str!(
            "../../../../benchmarks/results/native-search-budget.json"
        ))
        .unwrap()
    }

    #[test]
    fn missing_measured_peak_suppresses_ram_only() -> Result<()> {
        for i in [0, 13] {
            let mut data = study();
            let row = &mut data.processes[i];
            row.process.peak_rss_bytes = None;
            row.binding_sha256 = row.binding(&data.cli_sha256)?;
            let result = summarize(data)?;
            let cost = &result["cost"];
            assert_eq!(cost["peak_bytes"].is_null(), i != 0);
            assert_eq!(cost["peak_mib"].is_null(), i != 0);
            assert_eq!(cost["wall_ms"]["pairs"].as_array().unwrap().len(), 6);
            assert_eq!(cost["operation_ms"]["pairs"].as_array().unwrap().len(), 6);
        }
        Ok(())
    }

    #[test]
    fn reject_changed_trial_content_process_identity_or_order() {
        let mut data = study();
        // A structurally valid model hash from a different fit.
        data.trials[0]["runs"][0]["content_sha256"] =
            data.trials[0]["runs"][1]["content_sha256"].clone();
        assert!(summarize(data).is_err());
        let mut data = study();
        data.processes[1].fit_seconds.swap(0, 1);
        assert!(summarize(data).is_err());
        let mut data = study();
        data.processes.swap(4, 5);
        assert!(summarize(data).is_err());
        let mut data = study();
        data.trials[0]["runs"][0]["curve"]
            .as_array_mut()
            .unwrap()
            .pop();
        assert!(summarize(data).is_err());
    }
}
