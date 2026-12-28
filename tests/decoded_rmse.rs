#![cfg(all(feature = "train", not(feature = "torch")))]
use anyhow::{Result, ensure};
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path, process::Command};
use tabrivet::{
    SelectionMetric, Task,
    data::multi_binary::{self, DecodedRmse, Predictor, Recipe, RunOptions},
    ordinal::Weighting,
    train::Status,
};

const VALID: &str = "x,gt0,gt1,gt3,m,reading,other
0,0,0,0,1,0,0
1,?,0,0,0,1.25,1
2,1,1,0,1,,3
3,1,1,1,1,7,7
4,1,1,1,1,NA,7
5,1,1,0,1,null,3
6,1,1,0,1,3,3
";

fn fixture(root: &Path) -> Result<(Recipe, DecodedRmse)> {
    fs::write(
        root.join("train.csv"),
        "x,gt0,gt1,gt3,m,w\n0,0,0,0,1,1\n1,1,0,0,1,1\n2,?,1,0,0,1\n3,1,1,1,1,2\n4,1,1,1,1,1\n",
    )?;
    fs::write(root.join("valid.csv"), VALID)?;
    let recipe = root.join("heads.yaml");
    fs::write(
        &recipe,
        "version: 1
data: {train: train.csv, validation: valid.csv}
schema: {task: binary, target: gt0, features: [x]}
targets: [{name: gt0, mask: m}, {name: gt1}, {name: gt3}]
model: {width: 8, blocks: 1}
training:
  epochs: 6
  batch_size: 2
  shuffle_batches: 2
  patience: 2
  min_delta: 10
  weight_column: w
  dropout: 0.1
",
    )?;
    let spec = root.join("scale.yaml");
    fs::write(
        &spec,
        "reference: reading
scale:
  levels: [0, 1, 3, 7]
  exceedance_columns: [p_gt0, p_gt1, p_gt3]
  weighting: gaps
",
    )?;
    Ok((Recipe::load(&recipe)?, DecodedRmse::load(&spec)?))
}

fn options(resume: bool, max_batches: Option<u64>) -> RunOptions<'static> {
    RunOptions {
        resume,
        max_batches,
        ..Default::default()
    }
}

fn tensors(file: &Path) -> Result<(Value, Vec<u8>)> {
    let bytes = fs::read(file)?;
    let end = u64::from_le_bytes(bytes[..8].try_into()?) as usize + 8;
    Ok((
        serde_json::from_slice(&bytes[8..end])?,
        bytes[end..].to_vec(),
    ))
}

#[test]
fn reloaded_mean_matches_exported_predictions_at_uneven_batch_sizes() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let (mut recipe, mut spec) = fixture(root)?;
    recipe.training.min_delta = 0.;
    for weighting in [Weighting::Equal, Weighting::Gaps] {
        spec.scale.weighting = weighting;
        let file = root.join(format!("{weighting:?}.safetensors"));
        let fit = spec.train(&recipe, &file)?;
        let model = Predictor::load(&file)?;
        assert_eq!(model.decoded_rmse(), Some(&spec));
        assert_eq!(model.best_epoch(), fit.stopping.best_epoch);
        assert_eq!(model.profile().columns.len(), 1);
        assert_eq!(model.profile().columns[0].mean, 2.);
        assert_eq!(fit.validation[0].observed, 6);
        for size in [1, 3, 7, 16] {
            let eval = model.evaluate_decoded(&recipe.data.validation, size)?;
            assert_eq!(eval.validation, fit.validation);
            assert_eq!(
                (eval.decoded_rmse.observed, eval.decoded_rmse.missing),
                (4, 3)
            );
            assert_eq!(eval.decoded_rmse.rmse, fit.stopping.best_score);
        }
        let query = root.join("queries.csv");
        let predictions = file.with_extension("csv");
        fs::write(&query, "x\n0\n1\n2\n3\n4\n5\n6\n")?;
        model.predict_csv(&query, &predictions, 4)?;
        let bytes = fs::read_to_string(&predictions)?;
        let mut lines = bytes.lines();
        let header = lines.next().unwrap();
        assert_eq!(header, "p_gt0,p_gt1,p_gt3");
        let decoder = spec.scale.bind(&header.split(',').collect::<Vec<_>>())?;
        let mut squared = 0.;
        for (i, line) in lines.enumerate() {
            let row = line
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<f64>, _>>()?;
            let y = match i {
                0 => 0.,
                1 => 1.25,
                3 => 7.,
                6 => 3.,
                _ => continue,
            };
            squared += (decoder.decode(&row)?.mean - y).powi(2);
        }
        assert!(((squared / 4.).sqrt() - fit.stopping.best_score).abs() < 1e-12);
        fs::write(&query, VALID.replace("1.25", "not-a-number"))?;
        let changed = file.with_extension("changed.csv");
        model.predict_csv(&query, &changed, 2)?;
        assert_eq!(bytes, fs::read_to_string(changed)?);
        assert!(model.evaluate_decoded(&query, 2).is_err());
        assert_eq!(model.evaluate(&query, 2)?, fit.validation);
    }
    Ok(())
}

#[test]
fn resume_before_after_and_beyond_the_winner_preserves_patience_and_weights() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let (recipe, spec) = fixture(root)?;
    let full = spec.train_run(&recipe, &root.join("full"), Default::default())?;
    assert_eq!(
        (full.status, full.best_epoch, full.completed_epochs),
        (Status::EarlyStopped, Some(1), 3)
    );
    assert!(full.selection_metric.rejection.is_some());
    let direct = root.join("direct");
    let fit = spec.train(&recipe, &direct)?;
    assert_eq!(fit.selection_metric, full.selection_metric);
    assert_eq!(
        tensors(&direct)?,
        tensors(full.best_model.as_ref().unwrap())?
    );
    for limit in [2, 3, 4, 6, 7] {
        let dir = root.join(format!("pause{limit}"));
        let paused = spec.train_run(&recipe, &dir, options(false, Some(limit)))?;
        assert_eq!(paused.status, Status::Paused);
        assert_eq!(paused.selection_metric.last.is_some(), limit >= 3);
        let (header, _) = tensors(&paused.checkpoint)?;
        let progress: Value = serde_json::from_str(
            header["__metadata__"]["tabrivet_multi_binary_run"]
                .as_str()
                .unwrap(),
        )?;
        assert_eq!(progress["decoded_rmse"], serde_json::to_value(&spec)?);
        let result = spec.train_run(&recipe, &dir, options(true, None))?;
        assert_eq!(result.selection_metric, full.selection_metric);
        assert_eq!(result.best_score, full.best_score);
        assert_eq!(result.best_epoch, full.best_epoch);
        assert_eq!(result.validation, full.validation);
        assert_eq!(tensors(&result.checkpoint)?, tensors(&full.checkpoint)?);
        assert_eq!(tensors(&result.best_model.unwrap())?, tensors(&direct)?);
    }
    // Lose the last physical batch after a rejected epoch. Recover the
    // previous generation's selected weights and its already-used patience.
    let dir = root.join("damaged");
    let paused = spec.train_run(&recipe, &dir, options(false, Some(7)))?;
    fs::write(paused.checkpoint, b"truncated")?;
    let restored = spec.train_run(&recipe, &dir, options(true, None))?;
    assert!(restored.recovered_previous);
    assert_eq!(restored.selection_metric, full.selection_metric);
    assert_eq!(tensors(&restored.checkpoint)?, tensors(&full.checkpoint)?);
    assert_eq!(tensors(&restored.best_model.unwrap())?, tensors(&direct)?);
    Ok(())
}

#[test]
fn incompatible_monitors_and_changed_reference_membership_preserve_both_generations() -> Result<()>
{
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let (recipe, spec) = fixture(root)?;
    let dir = root.join("run");
    spec.train_run(&recipe, &dir, options(false, Some(6)))?;
    let snapshot = || -> Result<BTreeMap<_, _>> {
        fs::read_dir(&dir)?
            .map(|f| {
                let f = f?;
                Ok((f.file_name(), fs::read(f.path())?))
            })
            .collect()
    };
    let before = snapshot()?;
    let resume = options(true, None);
    assert!(multi_binary::train_run(&recipe, &dir, resume).is_err());
    let edits: [fn(&mut DecodedRmse); 5] = [
        |s| s.scale.weighting = Weighting::Equal,
        |s| s.scale.levels[2] = 2.5,
        |s| s.reference = "other".into(),
        |s| s.scale.exceedance_columns.swap(1, 2),
        |s| s.scale.exceedance_columns.truncate(2),
    ];
    for edit in edits {
        let mut other = spec.clone();
        edit(&mut other);
        assert!(other.train_run(&recipe, &dir, resume).is_err());
    }
    let mut swapped = recipe.clone();
    swapped.targets.swap(1, 2);
    assert!(spec.train_run(&swapped, &dir, resume).is_err());
    // Equal count but a different set of observed readings.
    fs::write(
        &recipe.data.validation,
        VALID.replace("1.25", "").replace(",NA,", ",1.25,"),
    )?;
    assert!(spec.train_run(&recipe, &dir, resume).is_err());
    assert_eq!(snapshot()?, before);
    Ok(())
}

#[test]
fn reject_leakage_bad_values_and_empty_coverage_before_creating_a_run() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let (recipe, spec) = fixture(root)?;
    let out = root.join("invalid");
    let reject = |r: &Recipe, m: &DecodedRmse| {
        assert!(m.train_run(r, &out, Default::default()).is_err());
        assert!(!out.exists());
    };
    for field in ["x", "gt1", "m", "w", "p_gt3", "absent"] {
        reject(
            &recipe,
            &DecodedRmse {
                reference: field.into(),
                ..spec.clone()
            },
        );
    }
    let mut invalid = recipe.clone();
    invalid.schema.task = Task::Regression;
    reject(&invalid, &spec);
    invalid = recipe.clone();
    invalid.training.selection_metric = SelectionMetric::RocAuc;
    reject(&invalid, &spec);
    invalid = recipe.clone();
    invalid.targets[1].weight = 0.;
    reject(&invalid, &spec);
    // Disabling an auxiliary head is still valid for primary-only selection.
    multi_binary::train(&invalid, &root.join("primary-only"))?;
    for value in ["NaN", "-inf", "1e400", "bad"] {
        fs::write(&recipe.data.validation, VALID.replace("1.25", value))?;
        reject(&recipe, &spec);
    }
    let header = VALID.lines().next().unwrap();
    fs::write(
        &recipe.data.validation,
        format!("{header}\n0,0,0,0,1,NA,0\n"),
    )?;
    reject(&recipe, &spec);
    // The numeric reference has independent coverage, even without a primary label.
    fs::write(
        &recipe.data.validation,
        format!("{header}\n1,?,0,0,0,1.25,1\n"),
    )?;
    let report = spec.train(&recipe, &root.join("valid"))?;
    assert_eq!(report.validation[0].observed, 0);
    assert_eq!(report.selection_metric.last.unwrap().observed, 1);
    Ok(())
}

#[test]
fn cli_requires_the_original_spec_on_resume_and_reuses_it_for_evaluation() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    fixture(root)?;
    let run = |args: &[&str]| -> Result<Value> {
        let output = Command::new(env!("CARGO_BIN_EXE_tabrivet"))
            .current_dir(root)
            .arg("multi-binary")
            .args(args)
            .output()?;
        ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(serde_json::from_slice(&output.stdout)?)
    };
    let start = [
        "train",
        "heads.yaml",
        "--run",
        "gauge",
        "--decoded-rmse",
        "scale.yaml",
    ];
    run(&[&start[..], &["--max-batches", "3"]].concat())?;
    assert!(run(&[&start[..4], &["--resume"]].concat()).is_err());
    let end = run(&[&start[..], &["--resume"]].concat())?;
    let eval = run(&[
        "evaluate",
        "gauge/best.safetensors",
        "valid.csv",
        "--decoded-rmse",
    ])?;
    assert_eq!(eval["decoded_rmse"]["rmse"], end["best_score"]);
    assert_eq!(eval["decoded_rmse"]["observed"], 4);
    assert_eq!(eval["validation"], end["validation"]);
    assert_eq!(
        end["selection_metric"]["decoded_rmse"]["reference"],
        "reading"
    );
    assert_ne!(end["selection_metric"]["rejection"], Value::Null);
    let default = run(&["train", "heads.yaml", "-o", "primary"])?;
    assert_eq!(default["selection_metric"], "task_default");
    assert!(run(&["evaluate", "primary", "valid.csv", "--decoded-rmse"]).is_err());
    Ok(())
}
