//! Keep the raw reports and check the physical artifacts after the schedule.
use super::{
    super::{AUDITED, SPLITS, design::INPUT},
    Archive, Attempt, COMMANDS, CSV, FILE, Guard, History, K, Observation, PLAN, Reference, SEEDS,
    Table, command, digest, model, seeded_text,
};
use crate::compare::{
    Worker, atlas::worker, invoke, paired::exports::relative_paths, read_json, save,
};
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
};

impl Observation {
    fn files(&self, cli: &Worker, run: &Path, reference: &Reference) -> Result<()> {
        let mut split_bytes = 0;
        for id in 0..K {
            let base = run.join(format!("fold-{id:03}"));
            let fit = &self.report["folds"][id];
            for (file, key) in SPLITS.into_iter().zip(["train", "validation", "outer"]) {
                let csv = base.join(format!("{file}.csv"));
                ensure!(digest(&csv)? == fit[key]["sha256"], "changed {file} CSV");
                split_bytes += csv.metadata()?.len();
            }
            let best = invoke(cli.command().arg("inspect").arg(run.join(model(id))))?;
            let latest = invoke(
                cli.command()
                    .arg("inspect")
                    .arg(base.join("fit/latest.safetensors")),
            )?;
            let p = &latest["progress"];
            ensure!(
                best["content_sha256"] == fit["content_sha256"]
                    && best["profile"] == latest["profile"]
                    && p["settings"]["seed"] == self.seed
                    && p["settings"]["threads"] == 1
                    && p["device"] == "cpu"
                    && p["best"]["epoch"] == fit["best_epoch"]
                    && p["best"]["metrics"] == fit["selection"]
                    && p["completed_epochs"] == fit["completed_epochs"]
                    && p["inputs"]["train"] == fit["train"]
                    && p["inputs"]["validation"] == fit["validation"],
                "checkpoint mismatch in fold {id}"
            );
        }
        let export = run.join(CSV);
        ensure!(
            split_bytes == reference.split_bytes as u64
                && export.metadata()?.len() == self.report["out_of_fold"]["bytes"]
                && digest(&export)? == self.report["out_of_fold"]["sha256"],
            "changed splits or forecast CSV"
        );
        Ok(())
    }
}

fn directory(root: &Path, attempt: usize, index: usize) -> PathBuf {
    let (policy, seed) = command(index);
    root.join(format!("schedule-{attempt:03}/{policy:?}-{seed}"))
}

fn measure(
    cli: &Worker,
    cli_sha256: &str,
    root: &Path,
    attempt: usize,
    index: usize,
) -> Result<Observation> {
    let (policy, seed) = command(index);
    let config = root.join(format!("{seed}.yaml"));
    let run = directory(root, attempt, index);
    let mut cmd = cli.command();
    cmd.arg("backtest")
        .arg(&config)
        .args([
            "--time",
            "target_time",
            "--origin",
            "origin_time",
            "--test-rows",
            "1008",
            "--selection-rows",
            "1008",
            "--gap",
            "5",
            "--out-of-fold",
            "--run",
        ])
        .arg(&run);
    if policy == History::Rolling {
        cmd.args(["--max-train-rows", "4032"]);
    }
    println!("Schedule {attempt} · {policy:?} · seed {seed}");
    let recipe_sha256 = digest(&config)?;
    ensure!(digest(&cli.bin)? == cli_sha256, "worker changed");
    let (mut process, mut report) = worker(&cmd)?;
    if !cfg!(any(target_os = "linux", target_os = "macos")) {
        process.peak_rss_bytes = None;
    }
    ensure!(
        report == read_json(&run.join("report.json"))?,
        "CLI and file disagree"
    );
    relative_paths(&run, &mut report)?;
    let mut row = Observation {
        policy,
        seed,
        recipe_sha256,
        process,
        report,
        binding_sha256: String::new(),
    };
    row.binding_sha256 = row.binding(cli_sha256)?;
    Ok(row)
}

pub(super) fn run(table: &Table, references: &[Reference], guarded: bool) -> Result<PathBuf> {
    let cli = Worker::rust("TabRivet", crate::build("tabrivet", true)?);
    let cli_sha256 = digest(&cli.bin)?;
    let root = crate::output_dir("backtest.")?;
    println!("Saving commands in {}", root.display());
    fs::copy("examples/energy/train.csv", root.join("train.csv"))?;
    ensure!(digest(&root.join("train.csv"))? == INPUT);
    // Config::load resolves both paths. A non-dataset placeholder makes
    // accidental use of external validation impossible.
    fs::write(root.join("validation.csv"), "unused\n")?;
    for seed in SEEDS {
        fs::write(
            root.join(format!("{seed}.yaml")),
            seeded_text(&table.recipe, seed)?,
        )?;
    }
    let mut serial = 0;
    let mut next = |i| {
        if i == 0 {
            serial += 1;
            fs::create_dir(root.join(format!("schedule-{serial:03}")))?;
        }
        measure(&cli, &cli_sha256, &root, serial, i)
    };
    let attempts = if guarded {
        let log = root.join("attempts.jsonl");
        let kept = Guard::new(&log)?.schedule::<_, COMMANDS>(next)?;
        let attempts = fs::read_to_string(log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<serde_json::Result<Vec<Attempt>>>()?;
        let last = attempts.last().context("missing guard log")?;
        ensure!(serde_json::to_value(&last.samples)? == serde_json::to_value(kept)?);
        attempts
    } else {
        let mut samples = std::array::from_fn(|_| None);
        for (i, slot) in samples.iter_mut().enumerate() {
            *slot = Some(next(i)?);
        }
        vec![Attempt {
            round: 0,
            histogram: false,
            waits: 0,
            busy: vec![],
            accepted: true,
            samples,
        }]
    };
    let archive = Archive {
        version: 1,
        protocol_sha256: PLAN.into(),
        reference_sha256: AUDITED.into(),
        cli_sha256,
        guarded,
        attempts,
    };
    // Keep the first complete schedule even if the subsequent file audit fails.
    save(
        &root.join("measurements.json"),
        &serde_json::to_value(&archive)?,
    )?;
    for (i, attempt) in archive.attempts.iter().enumerate() {
        for (j, row) in attempt.samples.iter().flatten().enumerate() {
            let dir = directory(&root, i + 1, j);
            row.files(&cli, &dir, &references[j])
                .with_context(|| format!("checking {}", dir.display()))?;
        }
    }
    ensure!(digest(&cli.bin)? == archive.cli_sha256 && digest(&root.join("train.csv"))? == INPUT);
    fs::copy(root.join("measurements.json"), root.join(FILE))?;
    Ok(root)
}
