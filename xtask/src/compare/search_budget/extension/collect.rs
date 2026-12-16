//! Keep all 21 processes serial. Verify models, validation histories and
//! tree sizes after the timers, with one source snapshot before each pair.
use super::{
    ALL, AUDITED, Command, FILE, MODES, OLD, PROTOCOL, Round, SEARCH, SEEDS, Study, Tree, boards,
    hash, numbers, order,
};
use crate::compare::{
    atlas::{self, Timing},
    digest, invoke, read_json, save,
    search_budget::{BASE, collect::check_fit, model, plan, settings},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process,
};

const GRID: &str = "examples/restaurants/search.yaml";
type Snapshot = BTreeMap<String, (u64, String)>;

fn snapshot(dir: &Path) -> Result<Snapshot> {
    fn visit(dir: &Path, prefix: &str, all: &mut Snapshot) -> Result<()> {
        for entry in fs::read_dir(dir)? {
            let file = entry?;
            let name = format!("{prefix}{}", file.file_name().to_str().context("filename")?);
            let kind = file.file_type()?;
            if kind.is_dir() {
                visit(&file.path(), &format!("{name}/"), all)?;
            } else {
                ensure!(kind.is_file(), "unexpected link: {name}");
                all.insert(name, (file.metadata()?.len(), digest(&file.path())?));
            }
        }
        Ok(())
    }
    let mut files = Snapshot::new();
    visit(dir, "", &mut files)?;
    Ok(files)
}

fn preflight(cli: &Path, root: &Path) -> Result<()> {
    for (name, n) in [("setup", OLD.len()), ("fresh", ALL.len())] {
        let mut cmd = process::Command::new(cli);
        cmd.args(["tune", BASE, "--grid", GRID, "--dry-run"]);
        let mut expected = plan(Some(SEARCH));
        if n == ALL.len() {
            cmd.args(["--trials", "6"]);
            expected["sample"]["trials"] = n.into();
            expected["fits"] = (n * SEEDS.len()).into();
            expected["trials"] = json!(ALL.map(settings));
        }
        let dry = invoke(&mut cmd)?;
        ensure!(dry == expected, "changed {name} plan");
        save(&root.join(format!("{name}.json")), &dry)?;
    }
    fs::write(root.join("check.yaml"), "drop_features: [[], [area]]\n")?;
    Ok(())
}

#[derive(Serialize)]
struct Observed {
    before: Snapshot,
    commands: Vec<(Timing, Value)>,
    after: Snapshot,
}

fn folder(root: &Path, mode: usize, round: usize) -> PathBuf {
    root.join(MODES[mode]).join(format!("round-{round}"))
}

fn observe(cli: &Path, root: &Path, i: usize) -> Result<Observed> {
    let source = folder(root, 0, i);
    let mut commands = Vec::new();
    let mut before = Snapshot::new();
    for mode in order(i) {
        let mut cmd = process::Command::new(cli);
        cmd.args(["tune", BASE, "--grid", GRID, "--run"])
            .arg(folder(root, mode, i));
        if mode != 0 {
            cmd.args(["--trials", "6"]);
        }
        if mode == 2 {
            cmd.arg("--extend-from").arg(&source);
        }
        let (mut time, report) = atlas::worker(&cmd)?;
        if !cfg!(any(target_os = "linux", target_os = "macos")) {
            time.peak_rss_bytes = None;
        }
        commands.push((time, report));
        if mode == 0 {
            before = snapshot(&source)?;
        }
    }
    let after = snapshot(&source)?;
    ensure!(before == after, "source changed in round {i}");
    Ok(Observed {
        before,
        commands,
        after,
    })
}

fn copied(
    cli: &Path,
    source: &Path,
    run: &Path,
    fit: &mut Value,
    id: usize,
    seed: u64,
) -> Result<f64> {
    let key = model(id, seed);
    let dest = run.join(&key);
    let original = source.join(&key);
    let dir = dest.parent().unwrap();
    let old = original.parent().unwrap();
    ensure!(
        fit["model"] == json!(dest)
            && fit["recovery"] == "reused"
            && fs::read_dir(dir)?.count() == 4
            && dir.join("run.lock").is_file()
            && digest(&original)? == digest(&dest)?
            && digest(&old.join("config.toml"))? == digest(&dir.join("config.toml"))?,
        "changed imported model or recipe, trial {id} seed {seed}"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let (a, b) = (original.metadata()?, dest.metadata()?);
        ensure!(
            (a.dev(), a.ino()) != (b.dev(), b.ino()),
            "hard-linked model"
        );
    }
    let saved = read_json(&old.join("result.json"))?;
    let new = read_json(&dir.join("result.json"))?;
    ensure!(saved["result"] == new["result"] && saved["binding_sha256"] != new["binding_sha256"]);
    let info = invoke(process::Command::new(cli).arg("inspect").arg(&dest))?;
    fit["model"] = key.into();
    fit["content_sha256"] = info["content_sha256"].clone();
    fit.as_object_mut()
        .unwrap()
        .remove("elapsed_seconds")
        .and_then(|v| v.as_f64())
        .context("missing original fit time")
}

fn check(
    cli: &Path,
    root: &Path,
    i: usize,
    mode: usize,
    expected: &Value,
    (process, mut report): (Timing, Value),
) -> Result<Command> {
    let dir = folder(root, mode, i);
    let source = folder(root, 0, i);
    ensure!(report == read_json(&dir.join("report.json"))?);
    let selected = dir.join("selected.yaml");
    let probe = invoke(
        process::Command::new(cli)
            .arg("tune")
            .arg(&selected)
            .arg("--grid")
            .arg(root.join("check.yaml"))
            .arg("--dry-run"),
    )?;
    let winner = &expected["leaderboard"][0];
    ensure!(
        probe["trials"][0]["model"] == winner["model"]
            && probe["trials"][0]["training"] == winner["training"]
            && report["selected_config"] == json!(selected)
            && report["selected_model"] == report["leaderboard"][0]["runs"][0]["model"],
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
    let trials = report["leaderboard"]
        .as_array_mut()
        .context("missing trials")?;
    for &id in numbers(mode) {
        let trial = trials
            .iter_mut()
            .find(|t| t["number"] == id)
            .context("missing trial")?;
        for (j, seed) in SEEDS.into_iter().enumerate() {
            let fit = &mut trial["runs"][j];
            let seconds = if mode == 2 && OLD.contains(&id) {
                copied(cli, &source, &dir, fit, id, seed)?
            } else {
                check_fit(cli, &dir, &expected["inputs"], fit, id, seed)?
            };
            let receipt = read_json(&dir.join(format!("trial-{id:03}/seed-{seed}/result.json")))?;
            let result = &receipt["result"];
            ensure!(
                result["inputs"] == expected["inputs"]
                    && result["content_sha256"] == fit["content_sha256"]
                    && result["best"]["metrics"] == fit["metrics"]
                    && result["best"]["epoch"] == fit["best_epoch"]
                    && result["completed_epochs"] == fit["completed_epochs"]
                    && result["elapsed_seconds"] == seconds,
                "invalid receipt in {id}/{seed}"
            );
            fit_seconds.push(seconds);
        }
    }
    report["selected_config"] = "selected.yaml".into();
    report["selected_model"] = report["leaderboard"][0]["runs"][0]["model"].clone();
    ensure!(
        report == *expected,
        "changed {} board, round {i}",
        MODES[mode]
    );
    let files = snapshot(&dir)?;
    let tree = Tree {
        files: files.len(),
        bytes: files.values().map(|v| v.0).sum(),
        sha256: hash(&files)?,
    };
    Ok(Command {
        mode: MODES[mode].into(),
        process,
        memory,
        tree,
        board_sha256: hash(&report)?,
        fit_seconds,
    })
}

pub(super) fn measure() -> Result<PathBuf> {
    let expected = boards()?;
    let cli = crate::build("tabrivet", true)?;
    let cli_sha256 = digest(&cli)?;
    let root = crate::output_dir("search-extension.")?.canonicalize()?;
    println!("Saving extension evidence in {}", root.display());
    preflight(&cli, &root)?;
    for mode in MODES {
        fs::create_dir(root.join(mode))?;
    }
    let raw = (0..=6)
        .map(|i| observe(&cli, &root, i))
        .collect::<Result<Vec<_>>>()?;
    save(&root.join("raw.json"), &json!(raw))?;
    let mut rounds = Vec::new();
    for (i, r) in raw.into_iter().enumerate() {
        let commands = order(i)
            .into_iter()
            .zip(r.commands)
            .map(|(m, cmd)| check(&cli, &root, i, m, &expected[m], cmd))
            .collect::<Result<Vec<_>>>()?;
        let mut row = Round {
            round: i,
            before_sha256: hash(&r.before)?,
            commands: commands
                .try_into()
                .ok()
                .context("expected three commands")?,
            binding_sha256: String::new(),
        };
        row.binding_sha256 = row.binding(&cli_sha256)?;
        rounds.push(row);
    }
    ensure!(digest(&cli)? == cli_sha256);
    let data = Study {
        version: 1,
        protocol_sha256: PROTOCOL.into(),
        reference_sha256: AUDITED.into(),
        cli_sha256,
        rounds,
    };
    save(&root.join(FILE), &json!(data))?;
    Ok(root)
}
