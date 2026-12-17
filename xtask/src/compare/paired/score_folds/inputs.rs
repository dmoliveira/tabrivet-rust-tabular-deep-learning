//! These files are reconstructed by the two prior studies, before the
//! first timing. Never read a local training run or regenerate a model.
use super::{
    super::{
        exports::{CSV, SavedRun},
        folds::cv::out_of_fold,
        time_folds::backtest,
    },
    PLAN, RESULTS, SEEDS,
};
use crate::{compare::digest, install::sha256};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub(super) const CASES: [&str; 5] = ["cars", "restaurants", "motion", "Expanding", "Rolling"];
const DATA: [(&str, &str, u64); 5] = [
    ("cars", "grade", 1152),
    ("restaurants", "rating", 610),
    ("motion", "activity", 5962),
    ("energy", "appliances_wh", 12669),
    ("energy", "appliances_wh", 12669),
];
const FIRST: u64 = 7630;

pub(in crate::compare) struct Input<'a> {
    pub case: &'static str,
    pub seed: u64,
    pub target: &'static str,
    pub source: PathBuf,
    pub source_bytes: u64,
    pub identity: Value,
    pub expected: Value,
    pub rows: u64,
    pub old_bytes: usize,
    pub(super) report: Vec<u8>,
    pub csv: &'a [u8],
}

impl Input<'_> {
    pub fn directory(&self, root: &Path) -> PathBuf {
        root.join(format!("{}-{}", self.case, self.seed))
    }

    pub fn write(&self, root: &Path) -> Result<()> {
        let dir = self.directory(root);
        fs::create_dir(&dir)?;
        fs::write(dir.join("report.json"), &self.report)?;
        fs::write(dir.join(CSV), self.csv)?;
        self.check_files(root)
    }

    pub fn check_files(&self, root: &Path) -> Result<()> {
        let dir = self.directory(root);
        ensure!(fs::read_dir(&dir)?.count() == 2, "unexpected run artifacts");
        for (path, key) in [
            (&self.source, "source"),
            (&dir.join("report.json"), "report"),
            (&dir.join(CSV), "export"),
        ] {
            let id = &self.identity[key];
            ensure!(
                path.metadata()?.len() == id["bytes"] && digest(path)? == id["sha256"],
                "changed {}",
                path.display()
            );
        }
        Ok(())
    }
}

/// Reproduce the former example's two-column LF file in memory only.
fn former_labels() -> Result<usize> {
    let mut source = csv::Reader::from_path("examples/energy/train.csv")?;
    let label = "appliances_wh";
    let index = source
        .headers()?
        .iter()
        .position(|s| s == label)
        .context("missing energy label")?;
    let mut out = csv::Writer::from_writer(vec![]);
    out.write_record(["source_row", label])?;
    for (row, record) in (1u64..).zip(source.records()) {
        let record = record?;
        if row >= FIRST {
            out.serialize((row, &record[index]))?;
        }
    }
    let bytes = out.into_inner()?;
    ensure!(
        sha256(&bytes[..])? == "8a8ea79317b917213babf6529e6b51dbfad72cb756bdb9fe101086f09d3ae0a5",
        "changed reference labels"
    );
    Ok(bytes.len())
}

fn check_pins() -> Result<()> {
    ensure!(
        digest(Path::new("benchmarks/score-folds-protocol.md"))? == PLAN,
        "changed scoring protocol"
    );
    for (name, hash) in [
        (
            "native-out-of-fold.json",
            "e8fbd56561cedfb4fe3f217320c7efb022b04fddf4d610e6929d4e4ba58b78dd",
        ),
        (
            "cross-validation.jsonl.gz",
            "6e9ac21f6e9b68dd16f3742dac9f2db4c5cab21c55941eec37abf926ce888ca7",
        ),
        (
            "native-backtest.json",
            "8a154d055838efb4bbf0b7a2cc7f6322ac75c72879f836f8eb6b9c96477fbfa0",
        ),
        (
            "time-folds.jsonl.gz",
            "0a7ca7ee7e8b682439b7defe80b424fd8da3af8599f6f1c95511d3e88ce4ce34",
        ),
    ] {
        ensure!(
            digest(&Path::new(RESULTS).join(name))? == hash,
            "changed reference {name}"
        );
    }
    Ok(())
}

pub(super) fn restored<'a>(
    grouped: &'a out_of_fold::Published,
    time: &'a backtest::Study,
) -> Result<Vec<Input<'a>>> {
    check_pins()?;
    let old = former_labels()?;
    let mut saved = grouped.saved.iter().chain(&time.saved);
    let mut inputs = vec![];
    for (case, (dataset, target, last)) in CASES.into_iter().zip(DATA) {
        let energy = dataset == "energy";
        let first = if energy { FIRST } else { 1 };
        let rows = last - first + 1;
        let source = Path::new("examples").join(dataset).join("train.csv");
        let bytes = source.metadata()?.len();
        let hash = digest(&source)?;
        for seed in SEEDS {
            let SavedRun {
                report,
                csv,
                expected,
            } = saved.next().context("missing restored run")?;
            let export = &report["out_of_fold"];
            ensure!(
                report["training_seed"] == seed
                    && report["source"]["rows"] == last
                    && report["source"]["sha256"] == hash
                    && report["folds"].as_array().is_some_and(|a| a.len() == 5)
                    && export["path"] == CSV
                    && export["rows"] == rows
                    && export["bytes"] == csv.len()
                    && export["sha256"] == sha256(&csv[..])?,
                "wrong restored files for {case} seed {seed}"
            );
            let mut score = expected.clone();
            if energy {
                ensure!((case == "Rolling") == (report["options"]["max_train_rows"] == 4032));
                score["input_sha256"] = hash.clone().into();
                score["scores_sha256"] = export["sha256"].clone();
                for key in ["weight_sum", "effective_rows"] {
                    score[key] = (rows as f64).into();
                }
                score["weight_column"] = Value::Null;
                score["positive_rows"] = rows.into();
                score["zero_rows"] = 0.into();
                score["min_positive"] = 1.0.into();
                score["max_weight"] = 1.0.into();
            }
            score["target"] = target.into();
            score["folds"] = 5.into();
            score["first_source_row"] = first.into();
            score["last_source_row"] = last.into();
            let report = serde_json::to_vec_pretty(report)?;
            let identity = json!({
                "target":target,
                "source":{"sha256":hash,"bytes":bytes},
                "report":{"sha256":sha256(&report[..])?,"bytes":report.len()},
                "export":export,
            });
            inputs.push(Input {
                case,
                seed,
                target,
                source: source.clone(),
                source_bytes: bytes,
                identity,
                report,
                csv,
                expected: score,
                rows,
                old_bytes: if energy { old } else { 0 },
            });
        }
    }
    ensure!(saved.next().is_none() && inputs.iter().map(|r| r.rows).sum::<u64>() == 53412);
    Ok(inputs)
}
