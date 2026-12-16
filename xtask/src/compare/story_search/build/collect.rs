//! Publish fresh files for every attempt, including interrupted pairs. Never
//! include the allocator probe, load checks or full queries in a build clock.
use super::{
    CONTROL_ROWS, Case, Expected, Export, FILE, METHODS, Observation, PROBES, Probe, SIDES, Study,
    atlas, builds, costs, digest, expected, plan, trials,
};
use crate::{
    compare::{calls::Guard, invoke, save, story_search},
    output_dir,
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
};

fn synthetic(split: &str, path: &Path) -> Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    writeln!(out, "title")?;
    for i in 0..CONTROL_ROWS {
        if split == "shared" {
            writeln!(
                out,
                "Desk{} ferry FERRY port{} bay tide tide schedule",
                i % 64,
                i % 8
            )?;
        } else {
            writeln!(out, "Code{i} code{i} pier{} ferry port{}", i / 2, i % 256)?;
        }
    }
    out.flush()?;
    Ok(())
}

fn cli(path: &Path, operation: &str, input: &Path) -> Command {
    let mut cmd = Command::new(path);
    cmd.env("RAYON_NUM_THREADS", "1")
        .args(["text", operation])
        .arg(input);
    cmd
}

fn name(output: &Path) -> Result<&str> {
    output
        .file_name()
        .and_then(|s| s.to_str())
        .context("invalid filename")
}

fn inspect(bin: &Path, path: &Path, expected: &Expected) -> Result<()> {
    let info = invoke(&mut cli(bin, "inspect-index", path))?;
    ensure!(
        costs::without_cost(info)? == expected.index
            && expected.index["artifact_bytes"] == fs::metadata(path)?.len(),
        "saved file failed verification: {}",
        path.display()
    );
    Ok(())
}

fn measure(workers: &builds::Workers<PathBuf>, dir: &Path, expected: &Expected) -> Result<Case> {
    let catalog = dir.join("catalog.csv");
    let queries = dir.join("queries.csv");
    let dir = dir.join(expected.method);
    fs::create_dir(&dir)?;
    let mut case = Case {
        split: expected.split.into(),
        method: expected.method.into(),
        probes: vec![],
        observations: vec![],
        exports: vec![],
        sha256: String::new(),
    };
    for (i, side) in PROBES.into_iter().enumerate() {
        let output = dir.join(format!("probe-{i}.safetensors"));
        let mut report = invoke(
            Command::new(&workers.alloc[side])
                .env("RAYON_NUM_THREADS", "1")
                .arg(&catalog)
                .arg(expected.method)
                .arg(&output),
        )?;
        let probe = Probe {
            side: SIDES[side].into(),
            index: report["index"].take(),
            events: serde_json::from_value(report["events"].take())?,
            artifact_sha256: digest(&output)?,
        };
        expected.check_probe(&probe, side)?;
        inspect(&workers.calls[side], &output, expected)?;
        case.probes.push(probe);
    }

    let mut guard = Guard::new(&dir.join("builds.jsonl"))?;
    let mut files = vec![];
    let schedule = trials::schedule(&SIDES).collect::<Vec<_>>();
    let (pairs, rest) = schedule.as_chunks::<2>();
    ensure!(rest.is_empty(), "incomplete timing pair");
    for pair in pairs {
        let observations = guard.pair(false, pair[0].0, |i| {
            let (round, side) = pair[i];
            let bin = &workers.calls[usize::from(side == SIDES[1])];
            let serial = files.len();
            let output = dir.join(format!("build-{serial}.safetensors"));
            let (mut process, mut report) = atlas::worker(
                cli(bin, "index", &catalog)
                    .args([
                        "--text",
                        "title",
                        "--method",
                        expected.method,
                        "--max-index-mib",
                        "64",
                        "-o",
                    ])
                    .arg(&output),
            )?;
            if !cfg!(any(target_os = "linux", target_os = "macos")) {
                process.peak_rss_bytes = None;
            }
            ensure!(
                report["output"] == serde_json::to_value(&output)?,
                "wrong build output"
            );
            report["output"] = json!(name(&output)?);
            costs::check_cost(&process, &report)?;
            let obs = Observation {
                round,
                side: side.into(),
                serial,
                process,
                report,
                artifact_sha256: digest(&output)?,
            };
            expected.check_save(&obs)?;
            files.push((bin, output));
            Ok(obs)
        })?;
        case.observations.extend(observations);
    }
    // Loading also checks the checksum against the actual tensor values.
    // Include outputs discarded by the build guard, outside all pairs.
    for (bin, path) in &files {
        inspect(bin, path, expected)?;
    }
    for obs in &case.observations {
        ensure!(
            digest(&files[obs.serial].1)? == obs.artifact_sha256,
            "index changed after save"
        );
    }
    if expected.full.is_some() {
        for warm in case.observations.iter().take(2) {
            let (bin, index) = &files[warm.serial];
            let output = dir.join(format!("{}.csv", warm.side));
            let mut report = costs::without_cost(invoke(
                cli(bin, "query", index)
                    .arg(&queries)
                    .args(["--text", "title", "--top-k", "10", "-o"])
                    .arg(&output),
            )?)?;
            ensure!(report["output"] == serde_json::to_value(&output)?);
            report["output"] = json!(name(&output)?);
            let export = Export {
                side: warm.side.clone(),
                input_sha256: digest(index)?,
                csv_sha256: digest(&output)?,
                report,
            };
            expected.check_export(&export, warm)?;
            case.exports.push(export);
        }
    }
    Ok(case)
}

pub(super) fn run(news: &Path, previous: &Path) -> Result<PathBuf> {
    ensure!(
        cfg!(all(unix, target_pointer_width = "64")),
        "requires 64-bit Unix and ps"
    );
    let cases = expected()?;
    let sources = story_search::inputs()?;
    let (programs, workers) = builds::Workers::prepare(previous, ["tabrivet", "story_alloc"])?;
    let mut study = Study {
        plan: plan(),
        workers,
        cases: vec![],
    };
    let root = output_dir("story-build.")?;
    println!("Saving index builds in {}", root.display());
    let (windows, rest) = cases.as_chunks::<{ METHODS.len() }>();
    ensure!(rest.is_empty(), "incomplete window");
    for window in windows {
        let split = window[0].split;
        let dir = root.join(split);
        fs::create_dir(&dir)?;
        let catalog = dir.join("catalog.csv");
        if window[0].full.is_some() {
            story_search::collect::partition(
                &news.join(format!("{split}.csv")),
                &dir,
                &sources.inputs[split],
            )?;
        } else {
            synthetic(split, &catalog)?;
        }
        for reference in window {
            let check_inputs = || -> Result<()> {
                ensure!(
                    reference.index["catalog"]["sha256"] == digest(&catalog)?
                        && programs.hashes()? == study.workers,
                    "changed catalog or executables"
                );
                if let Some(full) = &reference.full {
                    ensure!(
                        full["queries"]["sha256"] == digest(&dir.join("queries.csv"))?,
                        "changed queries"
                    );
                }
                Ok(())
            };
            check_inputs()?;
            println!("{split} · {}", reference.method);
            let mut case = measure(&programs, &dir, reference)?;
            check_inputs()?;
            case.sha256 = study.binding(&case)?;
            save(
                &dir.join(reference.method).join("report.json"),
                &case.report(reference)?,
            )?;
            study.cases.push(case);
        }
    }
    builds::save(&root.join(FILE), &study)?;
    Ok(root)
}
