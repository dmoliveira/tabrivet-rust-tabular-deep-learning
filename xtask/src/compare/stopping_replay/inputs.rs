//! Independent answers for the two histories in stopping-replay-protocol.md.
use crate::install::sha256;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

const DINERS: &str = "examples/restaurants/seed-123";
const LOG: &str = "25c475f0d77e8a02a834aa8e51b036513537185b8360ff13c283d6e0eb8c3283";
const RECIPE: &str = "bc09bef1b036fda20e5ad3242d7565df8c036d1583f1f9f5111fd2ceef4a25b7";
const SCALE: &str = r#"version = 1
[data]
train = "train.csv"
validation = "validation.csv"
[schema]
task = "regression"
target = "y"
features = ["x"]
[training]
epochs = 100000
patience = 0
seed = 42
"#;

pub(super) const NAMES: [&str; 2] = ["restaurants", "synthetic"];
pub(super) const GRID: [(&str, &str); 4] = [("0", "5"), ("0", "0"), ("0.01", "5"), ("0.01", "0")];

pub(super) struct Input {
    pub config_sha256: String,
    pub log_bytes: u64,
    pub expected: Value,
}

fn diners(log: &[u8]) -> Result<Value> {
    ensure!(sha256(log)? == LOG && log.len() == 5114);
    let events = std::str::from_utf8(log)?
        .lines()
        .map(serde_json::from_str)
        .collect::<serde_json::Result<Vec<Value>>>()?;
    let at = |epoch| -> Result<Value> {
        let v = events
            .iter()
            .find(|e| e["event"] == "epoch" && e["epoch"] == epoch)
            .context("missing restaurant epoch")?;
        let m = &v["validation"];
        let loss = 1.
            - m["ndcg_at_10"]
                .as_f64()
                .context("missing validation NDCG")?;
        Ok(
            json!({"status":"decided","best_epoch":epoch,"best_score":loss,
            "completed_epochs":epoch+5,"early_stopped":true,"metrics":m}),
        )
    };
    let short = json!({"status":"insufficient_history","required_epoch":17});
    Ok(
        json!({"task":"ranking","metric":"1 - ndcg_at_10","seed":123,
        "inputs":events[0]["inputs"],"recorded_epochs":16,"recorded_epoch_limit":25,
        "recorded_min_delta":0.,"recorded_patience":5,"epoch_limit":25,
        "previews":[at(11)?, short, at(1)?, short]}),
    )
}

fn synthetic(mut emit: impl FnMut(&[u8]) -> Result<()>) -> Result<Value> {
    let inputs = json!({
        "train":{"rows":2,"sha256":sha256(b"x,y\n0,0\n1,2\n".as_slice())?},
        "validation":{"rows":1,"sha256":sha256(b"x,y\n0,0\n".as_slice())?}
    });
    let mut line = Vec::new();
    writeln!(
        line,
        "{}",
        json!({"event":"start","seed":42,"inputs":inputs})
    )?;
    emit(&line)?;
    for e in 1..=100_000 {
        let loss = 1. - f64::from(e - 1) / 131_072.;
        line.clear();
        writeln!(
            line,
            r#"{{"event":"epoch","epoch":{e},"updates":{e},"improved":true,"validation":{{"kind":"regression","rows":1,"rmse":{loss:.17},"mae":{loss:.17},"r2":null}}}}"#
        )?;
        emit(&line)?;
    }
    emit(b"{\"event\":\"stop\",\"epoch\":100000,\"status\":\"completed\"}\n")?;
    // The strict minimum changes at every step. A margin of 0.01 is
    // crossed only every 1,311 steps, hence 76 replacements without a wait.
    let at = |epoch: u32, early: bool| {
        let score = f64::from(131_073 - epoch) / 131_072.;
        json!({"status":"decided","best_epoch":epoch,"best_score":score,
            "completed_epochs":if early {6} else {100000},"early_stopped":early,
            "metrics":{"kind":"regression","rows":1,"rmse":score,"mae":score,"r2":null}})
    };
    let last = at(100_000, false);
    Ok(
        json!({"task":"regression","metric":"rmse","seed":42,"inputs":inputs,
        "recorded_epochs":100000,"recorded_epoch_limit":100000,
        "recorded_min_delta":0.,"recorded_patience":0,"epoch_limit":100000,
        "previews":[last,last,at(1,true),at(99_637,false)]}),
    )
}

/// The offline audit regenerates the same bytes directly into the hash.
/// Only measurement writes files, and finishes both before starting a timer.
pub(super) fn prepare(name: &str, dir: Option<&Path>) -> Result<Input> {
    let recipe = if name == NAMES[0] {
        let bytes = fs::read(Path::new(DINERS).join("config.toml"))?;
        ensure!(sha256(bytes.as_slice())? == RECIPE);
        bytes
    } else {
        SCALE.as_bytes().to_vec()
    };
    let mut file = if let Some(dir) = dir {
        fs::create_dir(dir)?;
        fs::write(dir.join("config.toml"), &recipe)?;
        Some(BufWriter::new(fs::File::create_new(
            dir.join("metrics.jsonl"),
        )?))
    } else {
        None
    };
    let mut hash = Sha256::new();
    let mut log_bytes = 0;
    let mut emit = |bytes: &[u8]| -> Result<()> {
        if let Some(out) = &mut file {
            out.write_all(bytes)?;
        }
        hash.update(bytes);
        log_bytes += bytes.len() as u64;
        Ok(())
    };
    let mut expected = if name == NAMES[0] {
        let log = fs::read(Path::new(DINERS).join("metrics.jsonl"))?;
        emit(&log)?;
        diners(&log)?
    } else {
        synthetic(emit)?
    };
    if let Some(mut out) = file {
        out.flush()?;
    }
    expected["log_sha256"] = hex::encode(hash.finalize()).into();
    for (i, (margin, patience)) in GRID.into_iter().enumerate() {
        expected["previews"][i]["min_delta"] = margin.parse::<f64>()?.into();
        expected["previews"][i]["patience"] = patience.parse::<u32>()?.into();
    }
    Ok(Input {
        config_sha256: sha256(recipe.as_slice())?,
        log_bytes,
        expected,
    })
}
