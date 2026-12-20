//! Prepare immutable validation pairs and score both sets of predictions
//! through the same metric definitions. Holdout labels never select a fit.
use super::{Args, Worker, digest, document, invoke, save};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
};

const IRIS: [u64; 3] = [7, 41, 42];
pub(super) const CASES: [(&str, [u64; 3]); 3] = [
    ("binary", IRIS),
    ("multiclass", IRIS),
    ("regression", [7, 41, 2026]),
];

pub struct Pair {
    pub dir: PathBuf,
    pub meta: Value,
    pub task: &'static str,
    pub seed: u64,
    pub classes: usize,
    tab: Vec<f64>,
    tree: Option<Vec<f64>>,
}

impl Pair {
    pub fn check(&self, tree: bool, predictions: &[f64]) -> Result<f64> {
        let reference = if tree {
            self.tree.as_ref().context("missing tree reference")?
        } else {
            &self.tab
        };
        difference(predictions, reference, self.classes)
    }
}

pub(super) fn difference(actual: &[f64], expected: &[f64], classes: usize) -> Result<f64> {
    ensure!(
        actual.len() == expected.len() && !actual.is_empty(),
        "wrong prediction count"
    );
    let mut largest = 0.0_f64;
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        ensure!(a.is_finite() && b.is_finite(), "non-finite prediction");
        if classes != 0 && i % (1 + classes) == 0 {
            ensure!(a == b, "class changed on row {}", i / (1 + classes));
        }
        largest = largest.max((a - b).abs());
    }
    ensure!(
        largest <= if classes == 0 { 1e-3 } else { 2e-6 },
        "prediction error {largest}"
    );
    Ok(largest)
}

fn argmax(p: &[f64]) -> usize {
    (1..p.len()).fold(0, |a, b| if p[b] > p[a] { b } else { a })
}

pub(super) fn score(labels: &[f32], values: &[f64], classes: usize) -> Result<Value> {
    let n = labels.len() as f64;
    ensure!(
        n > 0.
            && values.len() == labels.len() * (classes + 1)
            && values.iter().all(|p| p.is_finite())
            && labels.iter().all(|y| y.is_finite()),
        "invalid labels or predictions"
    );
    if classes == 0 {
        let errors = labels.iter().zip(values).map(|(&y, p)| p - f64::from(y));
        let rmse = (errors.clone().map(|e| e * e).sum::<f64>() / n).sqrt();
        let mae = errors.map(f64::abs).sum::<f64>() / n;
        ensure!(rmse.is_finite(), "non-finite regression loss");
        return Ok(json!({"rmse":rmse, "mae":mae}));
    }
    let mut counts = vec![0_u64; classes];
    let mut hits = vec![0_u64; classes];
    let mut loss = 0.;
    for (&y, row) in labels.iter().zip(values.chunks_exact(classes + 1)) {
        let actual = y as usize;
        let probabilities = &row[1..];
        let sum = probabilities.iter().sum::<f64>();
        let best = argmax(probabilities);
        ensure!(
            actual < classes
                && y == actual as f32
                && best as f64 == row[0]
                && (sum - 1.).abs() < 1e-5
                && probabilities.iter().all(|p| (0.0..=1.0).contains(p)),
            "invalid class or probability vector"
        );
        loss -= (probabilities[actual] / sum).max(f64::EPSILON).ln();
        counts[actual] += 1;
        counts[best] += 1;
        hits[actual] += u64::from(best == actual);
    }
    let accuracy = hits.iter().sum::<u64>() as f64 / n;
    let f1 = hits
        .iter()
        .zip(counts)
        .map(|(&h, c)| 2. * h as f64 / c.max(1) as f64)
        .sum::<f64>()
        / classes as f64;
    Ok(json!({"log_loss":loss/n, "accuracy":accuracy, "macro_f1":f1}))
}

pub(super) fn csv_predictions(path: &Path) -> Result<Vec<f64>> {
    let mut values = Vec::new();
    for row in csv::Reader::from_path(path)?.records() {
        for field in &row? {
            values.push(field.parse()?);
        }
    }
    Ok(values)
}

pub(super) fn labels(bytes: &[u8], target: &str) -> Result<Vec<f32>> {
    let mut input = csv::Reader::from_reader(bytes);
    let col = input
        .headers()?
        .iter()
        .position(|k| k == target)
        .context("missing target")?;
    input.records().map(|r| Ok(r?[col].parse()?)).collect()
}

// Export a fitted design matrix once for both workers. Keep labels separate.
pub(super) fn matrix(
    cli: &Path,
    model: &Path,
    input: &Path,
    output: &Path,
    width: usize,
    y: &[f32],
) -> Result<String> {
    let hash = encoded_matrix(cli, model, input, output, width, y.len())?;
    let mut labels = BufWriter::new(fs::File::create_new(input.with_extension("labels"))?);
    for value in y {
        labels.write_all(&value.to_le_bytes())?;
    }
    labels.flush()?;
    Ok(hash)
}

/// Reconstruct only the network inputs, leaving independently prepared
/// original-unit labels beside the dataset untouched.
pub(super) fn encoded_matrix(
    cli: &Path,
    model: &Path,
    input: &Path,
    output: &Path,
    width: usize,
    rows: usize,
) -> Result<String> {
    let table = output.with_extension("features.csv");
    let report = invoke(
        Command::new(cli)
            .arg("transform")
            .arg(model)
            .arg(input)
            .arg("-o")
            .arg(&table),
    )?;
    ensure!(
        report["rows"] == rows && report["dimensions"] == width,
        "unexpected transform dimensions"
    );
    let mut file = BufWriter::new(fs::File::create_new(output)?);
    let mut count = 0;
    for record in csv::Reader::from_path(table)?.records() {
        let row = record?;
        ensure!(row.len() == width, "missing input channels");
        for value in &row {
            file.write_all(&value.parse::<f32>()?.to_le_bytes())?;
        }
        count += 1;
    }
    file.flush()?;
    ensure!(count == rows, "incomplete matrix");
    digest(output)
}

// Frozen NPY v1 fixtures use little-endian f64 matrices. The historical
// binary classifier produced a column-major probability matrix.
fn historical(path: &Path, rows: usize, classes: usize) -> Result<Vec<f64>> {
    let data = fs::read(path)?;
    ensure!(
        data.len() >= 10 && data.starts_with(b"\x93NUMPY\x01\x00"),
        "expected NPY v1"
    );
    let offset = 10 + u16::from_le_bytes([data[8], data[9]]) as usize;
    let header = std::str::from_utf8(data.get(10..offset).context("short header")?)?;
    let width = classes.max(1);
    let column_major = header.contains("'fortran_order': True");
    ensure!(
        header.contains("'descr': '<f8'")
            && (column_major || header.contains("'fortran_order': False"))
            && header.contains(&format!("'shape': ({rows}, {width})"))
            && data.len() - offset == rows * width * 8,
        "unexpected reference layout"
    );
    let bytes = data[offset..].as_chunks::<8>().0;
    let raw: Vec<_> = (0..bytes.len())
        .map(|i| {
            let index = if column_major {
                (i % width) * rows + i / width
            } else {
                i
            };
            f64::from_le_bytes(bytes[index])
        })
        .collect();
    if classes == 0 {
        return Ok(raw);
    }
    let mut values = Vec::with_capacity(rows * (1 + classes));
    for row in raw.chunks_exact(classes) {
        values.push(argmax(row) as f64);
        values.extend(row);
    }
    Ok(values)
}

fn fit(
    dir: &Path,
    task: &str,
    seed: u64,
    trainer: &Path,
    tree: Option<&Worker>,
    test: bool,
) -> Result<Value> {
    let config = if task == "regression" {
        crate::datasets::directory(None, "bike")?.join(format!("seed-{seed}.toml"))
    } else {
        Path::new("examples/iris").join(format!("{task}.toml"))
    };
    let mut command = Command::new(trainer);
    command.arg(config).arg(dir).arg(seed.to_string());
    if test {
        command.arg("--include-test");
    }
    let mut meta = invoke(&mut command)?;
    let classes = meta["classes"].as_u64().context("missing classes")? as usize;
    let xgb = if let Some(worker) = tree {
        let reply = invoke(worker.command().arg("fit").arg(dir).args([
            meta["features"].to_string(),
            classes.to_string(),
            seed.to_string(),
        ]))?;
        meta["XGBoost"] = reply["rounds"].clone();
        meta["fit_peak_rss_bytes"]["XGBoost"] = reply["fit_peak_rss_bytes"].clone();
        meta["xgboost"] = json!("3.4.1");
        save(&dir.join("XGBoost.json"), &reply["validation"])?;
        if test {
            save(&dir.join("XGBoost-test.json"), &reply["test"])?;
        }
        Some(reply)
    } else {
        None
    };
    for split in ["validation", "test"] {
        if split == "test" && !test {
            continue;
        }
        let bytes = fs::read(dir.join(format!("{split}.labels")))?;
        let (labels, tail) = bytes.as_chunks::<4>();
        ensure!(tail.is_empty(), "incomplete label");
        let labels: Vec<_> = labels.iter().map(|&v| f32::from_le_bytes(v)).collect();
        let (key, file) = if split == "validation" {
            ("quality", "TabRivet.csv")
        } else {
            ("test", "TabRivet-test.csv")
        };
        meta[key]["TabRivet"] = score(&labels, &csv_predictions(&dir.join(file))?, classes)?;
        if let Some(reply) = &xgb {
            let values: Vec<f64> = serde_json::from_value(reply[split].clone())?;
            meta[key]["XGBoost"] = score(&labels, &values, classes)?;
        }
    }
    let mut files = vec![
        "input.f32",
        "best.safetensors",
        "TabRivet.csv",
        "train.f32",
        "train.labels",
        "validation.labels",
    ];
    if tree.is_some() {
        files.extend(["trees.ubj", "XGBoost.json"]);
    }
    if test {
        files.extend([
            "test.f32",
            "test.labels",
            "TabRivet-test.csv",
            "XGBoost-test.json",
        ]);
    }
    for file in files {
        meta["sha256"][file] = json!(digest(&dir.join(file))?);
    }
    Ok(meta)
}

pub fn prepare(args: &Args, out: &Path, tree: Option<&Worker>) -> Result<Vec<Pair>> {
    let source: Value = serde_json::from_str(include_str!(
        "../../../benchmarks/results/native-response-2026-12-13.json"
    ))?;
    let archive = source["pairs"]
        .as_array()
        .context("missing reference pairs")?;
    let root = args.reuse.clone().unwrap_or_else(|| out.join("pairs"));
    let trainer = if args.reuse.is_none() {
        if args.includes("regression") {
            crate::install::bike(&crate::datasets::directory(None, "bike")?)?;
        }
        if tree.is_none() && (args.includes("binary") || args.includes("multiclass")) {
            for (name, expected) in [
                (
                    "train",
                    "b1eb41a37b869e506955ec09b3a959fb3cdad71b83c81d280061584ce03e9c95",
                ),
                (
                    "validation",
                    "15f61212b26830e7034f2562e47a3d836a373d2c0843d3af9659c84f2ea0df3b",
                ),
            ] {
                ensure!(
                    digest(Path::new(&format!("examples/iris/{name}.csv")))? == expected,
                    "Iris {name} differs from the archived reference"
                );
            }
        }
        fs::create_dir(&root)?;
        Some(crate::build("pair", true)?)
    } else {
        None
    };
    let mut pairs = Vec::new();
    for (task, seeds) in CASES {
        if !args.includes(task) {
            continue;
        }
        for seed in seeds {
            let dir = root.join(format!("{task}-{seed}"));
            let path = dir.join("pair.json");
            let reference = archive
                .iter()
                .find(|p| p["task"] == task && p["seed"] == seed)
                .context("unknown task and seed")?;
            let mut meta: Value = if let Some(bin) = &trainer {
                fit(&dir, task, seed, bin, tree, args.include_test)?
            } else {
                let mut saved: Value = document(&path)?;
                // The original training process isn't part of this run.
                if let Some(pair) = saved.as_object_mut() {
                    pair.remove("fit_peak_rss_bytes");
                }
                saved
            };
            for field in ["seed", "task", "rows", "features", "classes"] {
                ensure!(
                    meta[field] == reference[field],
                    "{}: incorrect {field}",
                    dir.display()
                );
            }
            let rows = meta["rows"].as_u64().unwrap() as usize;
            let classes = meta["classes"].as_u64().unwrap() as usize;
            let legacy = meta["sha256"]["TabRivet.npy"].is_string();
            let tab_file = if legacy {
                "TabRivet.npy"
            } else {
                "TabRivet.csv"
            };
            let tree_file = if legacy {
                "XGBoost.npy"
            } else {
                "XGBoost.json"
            };
            let mut files = vec!["best.safetensors", "input.f32", tab_file];
            if tree.is_some() {
                files.extend(["trees.ubj", tree_file]);
            }
            if trainer.is_none() && !legacy {
                files.extend(["train.f32", "train.labels", "validation.labels"]);
                if meta["test"].is_object() {
                    files.extend(["test.f32", "test.labels", "TabRivet-test.csv"]);
                    if meta["sha256"]["XGBoost-test.json"].is_string() {
                        files.push("XGBoost-test.json");
                    }
                }
            }
            for name in files {
                ensure!(
                    meta["sha256"][name] == digest(&dir.join(name))?,
                    "stale fixture: {name} in {}",
                    dir.display()
                );
            }
            if !legacy && meta["test"].is_object() {
                let bytes = fs::metadata(dir.join("test.labels"))?.len();
                ensure!(bytes > 0 && bytes % 4 == 0, "invalid test labels");
                meta["test_rows"] = json!(bytes / 4);
            }
            let tab = if legacy {
                historical(&dir.join(tab_file), rows, classes)?
            } else {
                csv_predictions(&dir.join(tab_file))?
            };
            let trees = if tree.is_some() {
                ensure!(
                    legacy || meta["xgboost"] == "3.4.1",
                    "expected a pair fitted with --xgboost"
                );
                Some(if legacy {
                    historical(&dir.join(tree_file), rows, classes)?
                } else {
                    document(dir.join(tree_file))?
                })
            } else {
                ensure!(
                    meta["sha256"]["input.f32"] == reference["sha256"]["input.f32"],
                    "validation inputs differ from archived XGBoost inputs"
                );
                meta["XGBoost"] = reference["XGBoost"].clone();
                meta["quality"]["XGBoost"] = reference["quality"]["XGBoost"].clone();
                meta["archived_xgboost"] = json!(true);
                None
            };
            for values in std::iter::once(&tab).chain(trees.iter()) {
                ensure!(
                    values.len() == rows * (classes + 1) && values.iter().all(|v| v.is_finite()),
                    "invalid reference data"
                );
            }
            if trainer.is_some() {
                save(&path, &meta)?;
            }
            println!("Prepared {task} · seed {seed}");
            pairs.push(Pair {
                dir,
                meta,
                task,
                seed,
                classes,
                tab,
                tree: trees,
            });
        }
    }
    Ok(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn check_every_probability_and_the_decision() -> Result<()> {
        let expected = [0., 0.5, 0.5];
        assert!(difference(&[1., 0.4999999, 0.5000001], &expected, 2).is_err());
        assert!(difference(&[0., 0.50001, 0.49999], &expected, 2).is_err());
        assert!(difference(&[f64::NAN], &[1.], 0).is_err());
        difference(&[2.0001], &[2.], 0)?;
        let result = score(&[0., 1.], &[0., 0.5, 0.5, 0., 0.6, 0.4], 2)?;
        assert_eq!(result["accuracy"], 0.5);
        assert_eq!(result["macro_f1"], 1. / 3.);
        assert!(score(&[0.], &[0., 0.9, 0.9], 2).is_err());
        Ok(())
    }
}
