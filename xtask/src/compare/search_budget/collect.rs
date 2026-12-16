//! Finish all timers before opening any model, selection file or history.
use super::{
    Archive, BASE, FILE, MODES, Observation, PLAN, RECIPE, SEARCH, SEEDS, grid, hash, inputs,
    model, plan, schedule, settings,
};
use crate::compare::{atlas, digest, invoke, read_json, save};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn grid_path(root: &Path, seed: Option<u64>) -> PathBuf {
    root.join(format!("grid-{}.yaml", seed.unwrap_or(0)))
}

fn preflight(cli: &Path, root: &Path) -> Result<()> {
    for seed in [None].into_iter().chain(SEARCH.map(Some)) {
        let path = grid_path(root, seed);
        fs::write(&path, grid(seed)?)?;
        let actual = invoke(
            Command::new(cli)
                .args(["tune", BASE, "--grid"])
                .arg(&path)
                .arg("--dry-run"),
        )?;
        ensure!(actual == plan(seed), "unexpected preflight for {seed:?}");
        save(&path.with_extension("json"), &actual)?;
    }
    // The first setting of this probe inherits all winning parameters,
    // including the model seed. A second feature subset permits a dry run.
    fs::write(root.join("check.yaml"), "drop_features: [[], [area]]\n")?;
    Ok(())
}

fn history(dir: &Path, seed: u64, fit: &Value, inputs: &Value) -> Result<Value> {
    let mut curve = vec![];
    let mut started = false;
    let mut stopped = false;
    let mut best = f64::INFINITY;
    for line in fs::read_to_string(dir.join("metrics.jsonl"))?.lines() {
        let event: Value = serde_json::from_str(line)?;
        ensure!(!stopped);
        match event["event"].as_str() {
            Some("start") => {
                ensure!(
                    !started
                        && event["seed"] == seed
                        && event["inputs"] == *inputs
                        && event["warm_start"] == false
                );
                started = true;
            }
            Some("epoch") => {
                ensure!(started && event["epoch"] == curve.len() + 1);
                let m = &event["validation"];
                let score = 1. - m["ndcg_at_10"].as_f64().context("NDCG")?;
                ensure!(event["improved"] == (score < best));
                best = best.min(score);
                if event["epoch"] == fit["best_epoch"] {
                    ensure!(*m == fit["metrics"]);
                }
                curve.push(json!([m["ndcg_at_10"], m["mrr_at_10"]]));
            }
            Some("checkpoint") => ensure!(started),
            Some("stop") => {
                ensure!(event["epoch"] == curve.len() && event["epoch"] == fit["completed_epochs"]);
                stopped = true;
            }
            _ => anyhow::bail!("unexpected training event"),
        }
    }
    ensure!(stopped && !curve.is_empty());
    Ok(Value::Array(curve))
}

pub(super) fn check_fit(
    cli: &Path,
    run: &Path,
    inputs: &Value,
    fit: &mut Value,
    id: usize,
    seed: u64,
) -> Result<f64> {
    let file = model(id, seed);
    let path = run.join(&file);
    let dir = path.parent().unwrap();
    ensure!(
        fit["model"] == json!(path) && fit["seed"] == seed,
        "changed fit path or seed"
    );
    let best = invoke(Command::new(cli).arg("inspect").arg(&path))?;
    let last = invoke(
        Command::new(cli)
            .arg("inspect")
            .arg(dir.join("latest.safetensors")),
    )?;
    let p = &last["progress"];
    let mut expected = settings(id);
    expected["training"]["seed"] = seed.into();
    ensure!(
        best["profile"] == last["profile"]
            && best["profile"]["model"] == expected["model"]
            && p["settings"] == expected["training"]
            && p["inputs"] == *inputs
            && p["best"]["metrics"] == fit["metrics"]
            && p["best"]["epoch"] == fit["best_epoch"]
            && p["completed_epochs"] == fit["completed_epochs"],
        "checkpoint differs for {file}"
    );
    fit["curve"] = history(dir, seed, fit, inputs)?;
    fit["model"] = file.into();
    fit["content_sha256"] = best["content_sha256"].clone();
    let elapsed = fit["elapsed_seconds"]
        .as_f64()
        .context("missing fit time")?;
    fit.as_object_mut().unwrap().remove("elapsed_seconds");
    Ok(elapsed)
}

fn observe(
    cli: &Path,
    root: &Path,
    study: &mut Archive,
    (round, mode, seed): (usize, &str, Option<u64>),
    (process, mut report): (atlas::Timing, Value),
) -> Result<()> {
    let run = root.join(mode).join(format!("round-{round}"));
    ensure!(
        report == read_json(&run.join("report.json"))?,
        "saved report differs"
    );
    let selected = run.join("selected.yaml");
    let probe = invoke(
        Command::new(cli)
            .arg("tune")
            .arg(&selected)
            .arg("--grid")
            .arg(root.join("check.yaml"))
            .arg("--dry-run"),
    )?;
    let winner = &report["leaderboard"][0];
    ensure!(
        probe["trials"][0]["model"] == winner["model"]
            && probe["trials"][0]["training"] == winner["training"]
            && report["selected_config"] == json!(selected)
            && report["selected_model"] == winner["runs"][0]["model"],
        "changed selection"
    );
    let mut memory = json!({});
    for key in ["peak_rss_bytes", "peak_rss_mib"] {
        memory[key] = report
            .as_object_mut()
            .unwrap()
            .remove(key)
            .context("missing peak")?;
    }
    let mut fit_seconds = Vec::new();
    for trial in report["leaderboard"]
        .as_array_mut()
        .context("missing board")?
    {
        let id = trial["number"]
            .as_u64()
            .filter(|i| (1..=12).contains(i))
            .context("trial ID")? as usize;
        for (i, s) in SEEDS.into_iter().enumerate() {
            fit_seconds.push(check_fit(
                cli,
                &run,
                &study.inputs,
                &mut trial["runs"][i],
                id,
                s,
            )?);
        }
    }
    report["selected_config"] = "selected.yaml".into();
    report["selected_model"] = report["leaderboard"][0]["runs"][0]["model"].clone();
    if study.processes.is_empty() {
        study.trials = report["leaderboard"].as_array().unwrap().clone();
        study.trials.sort_by_key(|t| t["number"].as_u64());
    }
    let path = grid_path(root, seed);
    let mut row = Observation {
        round,
        mode: mode.into(),
        search_seed: seed,
        grid_sha256: digest(&path)?,
        plan_sha256: hash(&read_json(&path.with_extension("json"))?)?,
        process,
        memory,
        fit_seconds,
        board_sha256: hash(&report)?,
        binding_sha256: String::new(),
    };
    row.binding_sha256 = row.binding(&study.cli_sha256)?;
    study.processes.push(row);
    Ok(())
}

pub(super) fn measure() -> Result<PathBuf> {
    let inputs = inputs()?;
    let cli = crate::build("tabrivet", true)?;
    let root = crate::output_dir("search-budget.")?;
    println!("Saving search evidence in {}", root.display());
    let mut study = Archive {
        version: 1,
        protocol_sha256: PLAN.into(),
        cli_sha256: digest(&cli)?,
        recipe_sha256: RECIPE.into(),
        inputs,
        trials: Vec::new(),
        processes: Vec::new(),
    };
    preflight(&cli, &root)?;
    for mode in MODES {
        fs::create_dir(root.join(mode))?;
    }
    let mut raw = vec![];
    for (round, mode, seed) in schedule() {
        let run = root.join(mode).join(format!("round-{round}"));
        let (mut process, report) = atlas::worker(
            Command::new(&cli)
                .args(["tune", BASE, "--grid"])
                .arg(grid_path(&root, seed))
                .arg("--run")
                .arg(run),
        )?;
        if !cfg!(any(target_os = "linux", target_os = "macos")) {
            process.peak_rss_bytes = None;
        }
        raw.push((process, report));
    }
    save(&root.join("raw.json"), &json!(raw))?;
    for (job, observation) in schedule().zip(raw) {
        observe(&cli, &root, &mut study, job, observation)?;
    }
    ensure!(digest(&cli)? == study.cli_sha256, "changed CLI");
    save(&root.join(FILE), &json!(study))?;
    Ok(root)
}
