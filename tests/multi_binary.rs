#![cfg(all(feature = "train", not(feature = "torch")))]
use anyhow::{Result, ensure};
use serde_json::Value;
use std::{collections::BTreeSet, fs, path::Path, process::Command};
use tabrivet::{
    Backend, Config, Schema, SelectionMetric, Task,
    data::{
        CsvFolds,
        multi_binary::{self, Predictor, Recipe, Target},
    },
};

const SENSOR: &str = "x,w2,w5,w9,m2,m5,m9,weight\n\
    2,1,1,1,1,1,1,2\n\
    3,0,1,1,1,1,1,1\n\
    9,0,0,1,1,1,1,1\n\
    4,0,?, ?,1,0,0,3\n\
    5,0,0,?,1,1,0,1\n\
    9,0,0,0,1,1,1,1\n";

fn sensors(dir: &Path) -> Result<Recipe> {
    let train = dir.join("train.csv");
    let validation = dir.join("validation.csv");
    fs::write(
        &train,
        format!("{SENSOR}7,?,1,?,0,1,0,4\n8,?,?,?,0,0,0,1\n"),
    )?;
    fs::write(&validation, SENSOR)?;
    let mut recipe = Recipe {
        version: 1,
        data: tabrivet::config::Data { train, validation },
        schema: Schema::new(Task::Binary, "w2", vec!["x".into()]),
        targets: [2, 5, 9]
            .map(|i| Target {
                name: format!("w{i}"),
                mask: Some(format!("m{i}")),
                weight: 1.,
            })
            .to_vec(),
        model: Default::default(),
        training: Default::default(),
    };
    recipe.training.epochs = 3;
    recipe.training.batch_size = 1;
    recipe.training.weight_column = Some("weight".into());
    Ok(recipe)
}

#[test]
fn masked_labels_do_not_affect_shared_weights_or_validation() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let mut recipe = sensors(dir)?;
    recipe.targets[1].weight = 0.5;
    let saved = dir.join("a.safetensors");
    let report = multi_binary::train(&recipe, &saved)?;
    assert_eq!((report.steps, report.skipped_batches), (21, 3));
    let model = Predictor::load(&saved)?;
    assert_eq!(model.targets(), recipe.targets);
    assert_eq!(model.profile().inputs(), 2);
    assert_eq!(model.profile().columns[0].mean, 5.875);
    assert_eq!(
        model.evaluate(&recipe.data.validation, 3)?,
        report.validation
    );
    for (s, (known, positive)) in report.validation.iter().zip([(6, 1), (5, 2), (4, 3)]) {
        assert_eq!((s.observed, s.positive), (known, positive));
        assert_eq!(s.metrics.as_ref().unwrap().rows(), known);
        assert!(s.roc_auc.is_some());
    }
    for path in [&recipe.data.train, &recipe.data.validation] {
        fs::write(path, fs::read_to_string(path)?.replace('?', "not-a-number"))?;
    }
    let second = dir.join("b.safetensors");
    let other = multi_binary::train(&recipe, &second)?;
    assert_eq!(report.validation, other.validation);
    assert_ne!(report.inputs.train.sha256, other.inputs.train.sha256);
    let original = fs::read(&saved)?;
    // Metadata maps may use a different key order. Compare their decoded
    // contents and every byte of the tensor payload.
    let parts = |b: &[u8]| -> Result<(Value, Vec<u8>)> {
        let end = 8 + u64::from_le_bytes(b[..8].try_into()?) as usize;
        Ok((serde_json::from_slice(&b[8..end])?, b[end..].to_vec()))
    };
    assert_eq!(parts(&original)?, parts(&fs::read(&second)?)?);
    assert!(multi_binary::train(&recipe, &saved).is_err());
    assert_eq!(original, fs::read(&saved)?);
    let mut corrupt = original;
    *corrupt.last_mut().unwrap() ^= 1;
    fs::write(&second, corrupt)?;
    assert!(Predictor::load(&second).is_err());
    assert!(tabrivet::Predictor::load(&saved, Backend::Cpu).is_err());
    Ok(())
}

#[test]
fn reject_ambiguous_schema_bad_cells_or_missing_support() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let recipe = sensors(dir)?;
    let cases: [fn(&mut Recipe); 9] = [
        |r| r.targets[1].name = "w2".into(),
        |r| r.targets[0].mask = Some("w5".into()),
        |r| r.schema.features.push("w9".into()),
        |r| r.schema.categorical.push("m2".into()),
        |r| r.training.weight_column = Some("m9".into()),
        |r| r.targets[1].weight = -1.,
        |r| r.targets[0].weight = 0.,
        |r| r.targets[2].weight = f32::NAN,
        |r| r.schema.target = "unknown".into(),
    ];
    for change in cases {
        let mut bad = recipe.clone();
        change(&mut bad);
        assert!(bad.validate().is_err());
    }
    let output = dir.join("out");
    let mut recipe = recipe;
    let orig = fs::read_to_string(&recipe.data.train)?;
    for changed in [
        orig.replace("2,1,1,1,1,1,1,2", "2,1,1,1,1,1,1,0"),
        orig.replace("4,0,?, ?,1,0,0", "4,0,?, ?,1,1,0"),
        orig.replace("7,?,1,?,0,1,0", "7,?,1,?,2,1,0"),
        orig.replace("m9", "missing"),
    ] {
        fs::write(&recipe.data.train, changed)?;
        assert!(multi_binary::train(&recipe, &output).is_err());
        assert!(!output.exists());
    }
    fs::write(&recipe.data.train, orig)?;
    let validation = "x,w2,w5,w9,m2,m5,m9\n0,?,1,?,0,1,0\n";
    fs::write(&recipe.data.validation, validation)?;
    assert!(
        multi_binary::train(&recipe, &output)
            .unwrap_err()
            .to_string()
            .contains("no observed validation")
    );
    fs::write(
        &recipe.data.validation,
        validation.replace("0,?,1,?,0", "0,0,1,?,1"),
    )?;
    recipe.training.selection_metric = SelectionMetric::RocAuc;
    assert!(
        multi_binary::train(&recipe, &output)
            .unwrap_err()
            .to_string()
            .contains("ROC AUC is undefined")
    );
    recipe.training.selection_metric = SelectionMetric::TaskDefault;
    let report = multi_binary::train(&recipe, &output)?;
    assert!(report.validation[0].roc_auc.is_none());
    assert_eq!(report.validation[2].observed, 0);
    assert!(report.validation[2].metrics.is_none());
    Ok(())
}

#[test]
fn one_output_matches_scalar_fit_with_shuffle_and_row_weights() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let mut recipe = sensors(dir)?;
    recipe.targets.truncate(1);
    recipe.targets[0].mask = None;
    recipe.targets[0].weight = 7.;
    fs::write(
        &recipe.data.train,
        format!("{SENSOR}7,1,1,?,1,1,0,4\n8,0,?,?,1,0,0,0\n"),
    )?;
    recipe.training.batch_size = 3;
    recipe.training.shuffle_batches = 2;
    recipe.training.dropout = 0.1;
    recipe.training.selection_metric = SelectionMetric::RocAuc;
    let config = Config {
        version: 1,
        data: recipe.data.clone(),
        schema: recipe.schema.clone(),
        model: recipe.model,
        training: recipe.training.clone(),
    };
    let scalar = tabrivet::train::train(&config, &dir.join("scalar"), None, Default::default())?;
    let file = dir.join("model.safetensors");
    let report = multi_binary::train(&recipe, &file)?;
    let best = scalar.best.unwrap();
    assert_eq!(best.epoch, report.stopping.best_epoch);
    assert_eq!(Some(best.metrics), report.validation[0].metrics);
    assert_eq!(best.roc_auc, report.validation[0].roc_auc);
    let old = scalar.best_model.unwrap();
    assert!(Predictor::load(&old).is_err());
    let input = &recipe.data.validation;
    let a = dir.join("old.csv");
    let b = dir.join("new.csv");
    tabrivet::Predictor::load(&old, Backend::Cpu)?.predict_csv(input, &a, 2)?;
    Predictor::load(&file)?.predict_csv(input, &b, 4)?;
    let column = |path: &Path, i: usize| -> Result<Vec<f64>> {
        csv::Reader::from_path(path)?
            .records()
            .map(|r| Ok(r?[i].parse()?))
            .collect()
    };
    assert_eq!(column(&a, 2)?, column(&b, 0)?);
    Ok(())
}

#[test]
fn grouped_cli_round_trip_keeps_primary_and_declared_order() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let path = dir.join("sensors.csv");
    let mut csv = "sensor,x,w2,w5,w9,m2,m5,m9,weight\n".to_string();
    for i in 0..8 {
        for row in SENSOR.lines().skip(1) {
            csv.push_str(&format!("{i},{row}\n"));
        }
    }
    fs::write(&path, csv)?;
    let split = dir.join("split");
    CsvFolds::from_csv(&path, "sensor", 4, 42)?.write(0, &split)?;
    let ids = |name: &str| -> Result<BTreeSet<String>> {
        csv::Reader::from_path(split.join(name))?
            .records()
            .map(|row| Ok(row?[0].to_owned()))
            .collect()
    };
    let (train, validation) = (ids("train.csv")?, ids("validation.csv")?);
    assert!(train.is_disjoint(&validation));
    assert_eq!((train.len(), validation.len()), (6, 2));
    fs::write(
        split.join("sensors.yaml"),
        "version: 1
data: {train: train.csv, validation: validation.csv}
schema: {task: binary, target: w5, features: [x]}
targets:
  - {name: w9, mask: m9, weight: 0.25}
  - {name: w5, mask: m5}
  - {name: w2, mask: m2}
training: {epochs: 4, batch_size: 7, selection_metric: roc_auc}
",
    )?;
    let cli = |args: &[&str]| -> Result<Value> {
        let result = Command::new(env!("CARGO_BIN_EXE_tabrivet"))
            .current_dir(&split)
            .arg("multi-binary")
            .args(args)
            .output()?;
        ensure!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        Ok(serde_json::from_slice(&result.stdout)?)
    };
    let report = cli(&["train", "sensors.yaml", "-o", "best.safetensors"])?;
    let scores = cli(&[
        "evaluate",
        "best.safetensors",
        "validation.csv",
        "--batch-size",
        "1",
    ])?;
    assert_eq!(report["validation"], scores);
    let model = Predictor::load(&split.join("best.safetensors"))?;
    assert_eq!(model.profile().schema.target, "w5");
    assert_eq!(model.selection_metric(), SelectionMetric::RocAuc);
    assert_eq!(report["best_epoch"], model.best_epoch());
    assert_eq!(
        report["best_score"],
        1. - scores[1]["roc_auc"].as_f64().unwrap()
    );
    fs::write(split.join("unknown.csv"), "x\n3\n5\n")?;
    let prediction = cli(&[
        "predict",
        "best.safetensors",
        "unknown.csv",
        "-o",
        "out.csv",
    ])?;
    assert_eq!(prediction["rows"], 2);
    let data = fs::read_to_string(split.join("out.csv"))?;
    assert_eq!(data.lines().next(), Some("p_w9,p_w5,p_w2"));
    assert_eq!(data.lines().count(), 3);
    for line in data.lines().skip(1) {
        assert!(
            line.split(',')
                .all(|p| (0.0..=1.).contains(&p.parse::<f64>().unwrap()))
        );
    }
    Ok(())
}
