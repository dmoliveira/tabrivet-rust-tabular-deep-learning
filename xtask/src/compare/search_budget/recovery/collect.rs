//! Keep the paused prefix and the two commands in each round together.
//! Read the models and validation histories only after all timers stop.
use super::{
    AUDITED, Arm, FILE, Files, MODES, PROTOCOL, Round, SEARCH, SEEDS, Study, files, hash, numbers,
    order, paused, reference, resumed,
};
use crate::compare::{
    atlas::{self, Timing},
    digest, invoke, read_json, save,
    search_budget::{BASE, collect::check_fit, plan},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const GRID: &str = "examples/restaurants/search.yaml";

#[derive(Serialize)]
struct Observed {
    setup: Timing,
    pause: Value,
    before: Files,
    arms: Vec<(String, Timing, Value)>,
    after: Files,
}

fn snapshot(dir: &Path) -> Result<Files> {
    files()
        .map(|key| Ok((key.clone(), digest(&dir.join(key))?)))
        .collect()
}

fn command(cli: &Path, dir: &Path, flags: &[&str]) -> Result<(Timing, Value)> {
    let (mut process, result) = atlas::worker(
        Command::new(cli)
            .args(["tune", BASE, "--grid", GRID, "--run"])
            .arg(dir)
            .args(flags),
    )?;
    if !cfg!(any(target_os = "linux", target_os = "macos")) {
        process.peak_rss_bytes = None;
    }
    Ok((process, result))
}

fn observe(cli: &Path, root: &Path, round: usize) -> Result<Observed> {
    let run = |mode: &str| root.join(mode).join(format!("round-{round}"));
    let dir = run("resume");
    let (setup, pause) = command(cli, &dir, &["--max-fits", "6"])?;
    ensure!(
        pause == paused()
            && !dir.join("report.json").try_exists()?
            && !dir.join("selected.yaml").try_exists()?
            && !dir.join("trial-006").try_exists()?
            && !dir.join("trial-008").try_exists()?,
        "invalid pause"
    );
    save(&dir.join("pause.json"), &pause)?;
    let before = snapshot(&dir)?;
    let mut arms = Vec::new();
    for mode in order(round) {
        let flags: &[&str] = if mode == "resume" { &["--resume"] } else { &[] };
        let (process, report) = command(cli, &run(mode), flags)?;
        arms.push((mode.to_owned(), process, report));
    }
    let after = snapshot(&dir)?;
    ensure!(before == after, "changed earlier fit in round {round}");
    Ok(Observed {
        setup,
        pause,
        before,
        arms,
        after,
    })
}

fn arm(
    cli: &Path,
    root: &Path,
    round: usize,
    board: &Value,
    (mode, process, mut report): (String, Timing, Value),
) -> Result<Arm> {
    let dir = root.join(&mode).join(format!("round-{round}"));
    ensure!(
        report == read_json(&dir.join("report.json"))?,
        "changed report"
    );
    let selected = dir.join("selected.yaml");
    let probe = invoke(
        Command::new(cli)
            .arg("tune")
            .arg(&selected)
            .arg("--grid")
            .arg(root.join("check.yaml"))
            .arg("--dry-run"),
    )?;
    let winner = &board["leaderboard"][0];
    ensure!(
        probe["trials"][0]["model"] == winner["model"]
            && probe["trials"][0]["training"] == winner["training"]
            && report["selected_config"] == json!(selected)
            && report["selected_model"] == report["leaderboard"][0]["runs"][0]["model"],
        "changed selected recipe or model"
    );
    let mut memory = json!({});
    for key in ["peak_rss_bytes", "peak_rss_mib"] {
        memory[key] = report
            .as_object_mut()
            .unwrap()
            .remove(key)
            .context("missing CLI peak")?;
    }
    let mut fit_seconds = [0.; 12];
    let trials = report["leaderboard"]
        .as_array_mut()
        .context("missing trials")?;
    for (i, id) in numbers(SEARCH).into_iter().enumerate() {
        let t = trials
            .iter_mut()
            .find(|t| t["number"] == id)
            .context("missing trial")?;
        for (j, seed) in SEEDS.into_iter().enumerate() {
            let fit = &mut t["runs"][j];
            let path = dir.join(format!("trial-{id:03}/seed-{seed}"));
            let r = read_json(&path.join("result.json"))?;
            let e = &r["result"];
            let seconds = check_fit(cli, &dir, &board["inputs"], fit, id, seed)?;
            ensure!(
                e["inputs"] == board["inputs"]
                    && e["content_sha256"] == fit["content_sha256"]
                    && e["best"]["metrics"] == fit["metrics"]
                    && e["best"]["epoch"] == fit["best_epoch"]
                    && e["completed_epochs"] == fit["completed_epochs"]
                    && e["elapsed_seconds"] == seconds,
                "changed result for {id}/{seed}"
            );
            let log = fs::read_to_string(path.join("metrics.jsonl"))?;
            let stop: Value = serde_json::from_str(log.lines().last().context("empty history")?)?;
            ensure!(stop["elapsed_seconds"] == seconds && stop["event"] == "stop");
            fit_seconds[3 * i + j] = seconds;
        }
    }
    report["selected_config"] = "selected.yaml".into();
    report["selected_model"] = report["leaderboard"][0]["runs"][0]["model"].clone();
    let expected = if mode == "resume" {
        resumed(board.clone())
    } else {
        board.clone()
    };
    ensure!(
        report == expected,
        "changed {mode} leaderboard or validation history in round {round}"
    );
    Ok(Arm {
        mode,
        process,
        memory,
        board_sha256: hash(&report)?,
        fit_seconds,
    })
}

pub(super) fn measure() -> Result<PathBuf> {
    let board = reference()?;
    let cli = crate::build("tabrivet", true)?;
    let cli_sha256 = digest(&cli)?;
    let root = crate::output_dir("search-recovery.")?.canonicalize()?;
    println!("Saving recovery evidence in {}", root.display());
    let preview = invoke(Command::new(&cli).args(["tune", BASE, "--grid", GRID, "--dry-run"]))?;
    ensure!(preview == plan(SEARCH));
    save(&root.join("plan.json"), &preview)?;
    fs::write(root.join("check.yaml"), "drop_features: [[], [area]]\n")?;
    for mode in MODES {
        fs::create_dir(root.join(mode))?;
    }
    let raw = (0..=6)
        .map(|round| observe(&cli, &root, round))
        .collect::<Result<Vec<_>>>()?;
    save(&root.join("raw.json"), &json!(raw))?;
    let mut rounds = Vec::new();
    for (round, observed) in raw.into_iter().enumerate() {
        let [a, b] = observed.arms.try_into().ok().context("expected two arms")?;
        let mut record = Round {
            round,
            setup: observed.setup,
            pause: observed.pause,
            before: observed.before,
            arms: [
                arm(&cli, &root, round, &board, a)?,
                arm(&cli, &root, round, &board, b)?,
            ],
            after_sha256: hash(&observed.after)?,
            binding_sha256: String::new(),
        };
        record.binding_sha256 = record.binding(&cli_sha256)?;
        rounds.push(record);
    }
    ensure!(digest(&cli)? == cli_sha256);
    let study = Study {
        version: 1,
        protocol_sha256: PROTOCOL.into(),
        reference_sha256: AUDITED.into(),
        cli_sha256,
        rounds,
    };
    save(&root.join(FILE), &json!(study))?;
    Ok(root)
}
