//! Single fit, resident mean, and one verified predictor at a time.
//! Verify every CSV, including warm-ups and short final batches.
use super::{super::Worker, Engine, Experiment, Plan, digest};
use crate::{
    compare::trials::{self, Trial},
    replay::timed,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path, process::Command};

const MODES: [&str; 3] = ["single", "resident", "stream"];
const COPIES: [usize; 2] = [1, 32];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Run {
    trial: Trial,
    rows: usize,
    members: Vec<String>,
    load_seconds: f64,
    predict_seconds: f64,
    csv_sha256: String,
}

fn parts(csv: &[u8]) -> Result<(&[u8], &[u8])> {
    let first = csv
        .iter()
        .position(|&c| c == b'\n')
        .context("missing CSV header")?
        + 1;
    ensure!(csv.ends_with(b"\n") && first < csv.len());
    Ok(csv.split_at(first))
}

pub(super) fn repeat(csv: &[u8], copies: usize) -> Result<Vec<u8>> {
    let (header, body) = parts(csv)?;
    let mut output = Vec::with_capacity(header.len() + copies * body.len());
    output.extend_from_slice(header);
    for _ in 0..copies {
        output.extend_from_slice(body);
    }
    Ok(output)
}

// Replay needs the digest, not 32 copies of a wide probability table.
pub(super) fn repeated_digest(csv: &[u8], copies: usize) -> Result<String> {
    let (header, body) = parts(csv)?;
    let mut hash = Sha256::new().chain_update(header);
    for _ in 0..copies {
        hash.update(body);
    }
    Ok(hex::encode(hash.finalize()))
}

fn identities(ex: &Experiment, mode: &str) -> Result<Vec<String>> {
    ex.members(Engine::TabRivet)?
        .iter()
        .take(if mode == "single" { 1 } else { 3 })
        .map(|f| f.content_sha256.clone().context("missing content identity"))
        .collect()
}

pub(super) fn command(
    cli: &Worker,
    root: &Path,
    ex: &Experiment,
    mode: &str,
    input: &Path,
    output: &Path,
) -> Result<Command> {
    let mut cmd = cli.command();
    let fits = ex.members(Engine::TabRivet)?;
    if mode == "single" {
        cmd.arg("predict")
            .arg(fits[0].case.model(root))
            .arg(input)
            .args(["--threads", "1"]);
    } else {
        cmd.arg("ensemble").arg(input);
        for f in fits {
            cmd.arg("--model").arg(f.case.model(root));
        }
        if mode == "stream" {
            cmd.arg("--stream");
        }
    }
    cmd.args(["--batch-size", "512", "-o"]).arg(output);
    Ok(cmd)
}

pub(super) fn check_worker(
    ex: &Experiment,
    mode: &str,
    result: &Value,
    rows: usize,
) -> Result<Vec<String>> {
    let ids = identities(ex, mode)?;
    ensure!(result["rows"] == rows && result["batch_size"] == 512 && result["threads"] == 1);
    if mode == "single" {
        ensure!(result["model_content_sha256"] == ids[0]);
    } else {
        ensure!(result["member_sha256"] == json!(ids) && result["stream"] == (mode == "stream"));
    }
    Ok(ids)
}

pub(super) fn collect(cli: &Worker, root: &Path, ex: &Experiment) -> Result<Vec<Run>> {
    let dir = root.join(ex.dataset.key());
    let tmp = tempfile::tempdir_in(&dir)?;
    let input = fs::read(dir.join("validation.csv"))?;
    let seed = fs::read(
        ex.members(Engine::TabRivet)?[0]
            .case
            .folder(root)
            .join("validation.csv"),
    )?;
    let mean = fs::read(ex.dataset.mean_path(root, "validation"))?;
    let mut records = Vec::new();
    for copies in COPIES {
        let rows = copies * ex.design.splits["validation"].rows;
        let file = tmp.path().join(format!("input-{copies}.csv"));
        fs::write(&file, repeat(&input, copies)?)?;
        let expected = [repeat(&seed, copies)?, repeat(&mean, copies)?];
        for (round, mode) in trials::schedule(&MODES) {
            let output = tmp.path().join(format!("{copies}-{round}-{mode}.csv"));
            let job = timed(&command(cli, root, ex, mode, &file, &output)?, None, 0)?;
            let result = &job["result"];
            let members = check_worker(ex, mode, result, rows)?;
            ensure!(
                fs::read(&output)? == expected[usize::from(mode != "single")],
                "different {:?} {mode} export in round {round}",
                ex.dataset
            );
            records.push(Run {
                trial: Trial::new(round, mode, &job)?,
                members,
                rows,
                csv_sha256: digest(&output)?,
                load_seconds: result["load_seconds"].as_f64().context("load time")?,
                predict_seconds: result["predict_seconds"].as_f64().context("predict time")?,
            });
            fs::remove_file(output)?;
        }
    }
    Ok(records)
}

fn comparison(records: &[Run], modes: [&str; 2]) -> Result<Value> {
    let compare = |clock: fn(&Run) -> f64| {
        trials::compare_pair(records.iter().map(|r| (&r.trial, clock(r))), &MODES, modes)
    };
    let predict = compare(|r| r.predict_seconds)?;
    let load = compare(|r| r.load_seconds)?;
    let bytes = |mib: Option<f64>| mib.map(|x| x * 1_048_576.);
    let side = |m: &trials::Medians, l: &trials::Medians| {
        json!({
            "load_ms":l.operation_ms, "predict_ms":m.operation_ms, "wall_ms":m.wall_ms,
            "peak_bytes":bytes(m.peak_mib), "peak_mib":m.peak_mib
        })
    };
    Ok(
        json!({"modes":modes, "before":side(&predict.previous,&load.previous),
        "after":side(&predict.current,&load.current),
        "delta":{"load_ms":load.paired_ms,"predict_ms":predict.paired_ms,"wall_ms":predict.paired_wall_ms,
            "peak_bytes":bytes(predict.paired_peak_mib),"peak_mib":predict.paired_peak_mib},
        "faster":predict.faster,"wall_faster":predict.wall_faster,"lower_peak":predict.lower_peak}),
    )
}

pub(super) fn verify(ex: &Experiment, data: &BTreeMap<&str, Vec<u8>>) -> Result<Vec<Value>> {
    let seed = &ex.members(Engine::TabRivet)?[0].exports["validation"].csv_sha256;
    let mean = &ex.means["validation"].csv_sha256;
    let n = trials::schedule(&MODES).count();
    ensure!(
        ex.serving.len() == COPIES.len() * n,
        "missing serving rounds"
    );
    let mut report = Vec::new();
    for (records, copies) in ex.serving.chunks_exact(n).zip(COPIES) {
        let [a, b] = [seed, mean].map(|id| repeated_digest(&data[id.as_str()], copies));
        let expected = [a?, b?];
        let rows = copies * ex.design.splits["validation"].rows;
        for r in records {
            let mode = r.trial.mode();
            ensure!(
                r.rows == rows
                    && r.members == identities(ex, mode)?
                    && r.load_seconds + r.predict_seconds <= r.trial.wall_seconds()
                    && r.csv_sha256 == expected[usize::from(mode != "single")],
                "changed serving observation"
            );
        }
        report.push(json!({"copies":copies,"rows":rows,
            "resident":comparison(records,["single","resident"])?,
            "stream":comparison(records,["single","stream"])?,
            "reload":comparison(records,["resident","stream"])?}));
    }
    Ok(report)
}
