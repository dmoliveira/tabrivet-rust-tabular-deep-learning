#![cfg(all(feature = "train", not(feature = "torch")))]
use anyhow::{Result, ensure};
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path, process::Command, sync::atomic::AtomicBool};
use tabrivet::{
    SelectionMetric,
    data::{
        CsvFolds,
        multi_binary::{Predictor, Recipe, RunOptions, train_run},
    },
    train::Status,
};

// Each group starts with an auxiliary-only row, then an all-masked row.
// The fifth row is observed, but has zero training weight.
fn fixture(root: &Path) -> Result<Recipe> {
    let mut csv = String::from("site,x,aux,y,ma,my,m2,w\n");
    for site in 0..4 {
        for row in [
            "0,1,?,1,0,0,1",
            "1,?,?,0,0,0,1",
            "2,0,0,1,1,1,1",
            "3,1,1,1,1,1,2",
            "4,0,1,1,1,1,0",
            "5,0,?,1,0,0,1",
        ] {
            csv.push_str(&format!("{site},{row}\n"));
        }
    }
    let source = root.join("sites.csv");
    fs::write(&source, csv)?;
    let split = root.join("split");
    CsvFolds::from_csv(&source, "site", 2, 14)?.write(0, &split)?;
    let path = split.join("model.yaml");
    fs::write(
        &path,
        "version: 1
data: {train: train.csv, validation: validation.csv}
schema: {task: binary, target: y, features: [x]}
targets: [{name: aux, mask: ma, weight: 0.25}, {name: y, mask: my}]
model: {width: 8, blocks: 1}
training:
  epochs: 5
  patience: 2
  min_delta: 1.0
  batch_size: 1
  shuffle_batches: 1
  selection_metric: roc_auc
  weight_column: w
  checkpoint_steps: 0
  checkpoint_epochs: 3
  dropout: 0.1
  warmup_steps: 5
  cosine_steps: 10
",
    )?;
    Recipe::load(&path)
}

fn options(resume: bool, max_batches: Option<u64>) -> RunOptions<'static> {
    RunOptions {
        resume,
        max_batches,
        interrupt: None,
    }
}

// SafeTensors metadata entries may appear in either order.
fn tensors(path: &Path) -> Result<(Value, Vec<u8>)> {
    let raw = fs::read(path)?;
    let end = u64::from_le_bytes(raw[..8].try_into()?) as usize + 8;
    Ok((serde_json::from_slice(&raw[8..end])?, raw[end..].to_vec()))
}

#[test]
fn physical_pauses_keep_the_selected_epoch_and_both_optimizer_moments() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let recipe = fixture(root)?;
    let full = train_run(&recipe, &root.join("full"), Default::default())?;
    assert_eq!((full.steps, full.skipped_batches), (24, 12));
    assert_eq!((full.completed_epochs, full.best_epoch), (3, Some(1)));
    assert_eq!(full.status, Status::EarlyStopped);
    assert_eq!(
        (full.validation[0].observed, full.validation[1].observed),
        (10, 6)
    );
    let expected = root.join("expected.csv");
    let predict = |file: &Path, out: &Path| {
        Predictor::load(file)?.predict_csv(&recipe.data.validation, out, 4)
    };
    let selected = full.best_model.as_ref().unwrap();
    predict(selected, &expected)?;
    assert!(fs::read_to_string(&expected)?.starts_with("p_aux,p_y\n"));
    for limit in [1, 2, 12, 13, 25] {
        let dir = root.join(format!("at-{limit}"));
        let pause = train_run(&recipe, &dir, options(false, Some(limit)))?;
        assert_eq!(pause.status, Status::Paused);
        assert_eq!(pause.steps + pause.skipped_batches, limit);
        assert_eq!(pause.rows_in_epoch, limit % 12);
        if limit < 12 {
            assert_eq!((pause.steps, pause.skipped_batches), (1, limit - 1));
            assert!(
                pause.best_model.is_none()
                    && pause.best_score.is_none()
                    && pause.validation.is_empty()
            );
        } else {
            assert_eq!(pause.best_epoch, Some(1));
            assert_eq!(pause.validation, full.validation);
            fs::remove_file(pause.best_model.unwrap())?;
        }
        let end = train_run(&recipe, &dir, options(true, None))?;
        assert_eq!(end.status, full.status);
        assert_eq!(end.validation, full.validation);
        assert_eq!(end.best_score, full.best_score);
        assert_eq!(tensors(&end.checkpoint)?, tensors(&full.checkpoint)?);
        let model = end.best_model.unwrap();
        assert_eq!(tensors(&model)?, tensors(selected)?);
        let out = dir.join("predictions.csv");
        predict(&model, &out)?;
        assert_eq!(fs::read(out)?, fs::read(&expected)?);
    }
    Ok(())
}

fn snapshot(dir: &Path) -> Result<BTreeMap<std::ffi::OsString, Vec<u8>>> {
    fs::read_dir(dir)?
        .map(|f| {
            let f = f?;
            Ok((f.file_name(), fs::read(f.path())?))
        })
        .collect()
}

#[test]
fn invalid_resume_leaves_even_a_damaged_run_untouched() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut recipe = fixture(root)?;
    recipe.training.shuffle_batches = 5;
    recipe.training.checkpoint_steps = 3;
    let dir = root.join("part");
    let first = train_run(&recipe, &dir, options(false, Some(20)))?;
    let mut damaged = fs::read(&first.checkpoint)?;
    *damaged.last_mut().unwrap() ^= 1;
    fs::write(&first.checkpoint, damaged)?;
    let prior = snapshot(&dir)?;
    let changes: [fn(&mut Recipe); 7] = [
        |r| r.targets[1].mask = Some("m2".into()),
        |r| r.targets.swap(0, 1),
        |r| r.schema.target = "aux".into(),
        |r| r.targets[0].weight = 0.5,
        |r| r.training.selection_metric = SelectionMetric::TaskDefault,
        |r| r.training.seed += 1,
        |r| r.training.shuffle_batches += 1,
    ];
    for change in changes {
        let mut altered = recipe.clone();
        change(&mut altered);
        let err = train_run(&altered, &dir, options(true, None)).unwrap_err();
        assert!(err.to_string().contains("differ"), "{err:#}");
        assert_eq!(snapshot(&dir)?, prior);
    }
    for path in [&recipe.data.train, &recipe.data.validation] {
        let old = fs::read_to_string(path)?;
        // A real change to an observed mask, still with valid class support.
        fs::write(path, old.replacen(",2,0,0,1,1,1,1", ",2,0,0,1,0,1,1", 1))?;
        assert!(train_run(&recipe, &dir, options(true, None)).is_err());
        assert_eq!(snapshot(&dir)?, prior);
        fs::write(path, old)?;
    }
    let interrupt = AtomicBool::new(true);
    let stopped = RunOptions {
        interrupt: Some(&interrupt),
        ..options(true, None)
    };
    assert!(train_run(&recipe, &dir, stopped).is_err());
    assert_eq!(snapshot(&dir)?, prior);
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(dir.join("run.lock"))?;
    lock.try_lock()?;
    assert!(train_run(&recipe, &dir, options(true, None)).is_err());
    lock.unlock()?;
    drop(lock);
    assert_eq!(snapshot(&dir)?, prior);
    let full = train_run(&recipe, &root.join("control"), Default::default())?;
    let end = train_run(&recipe, &dir, options(true, None))?;
    assert!(end.recovered_previous);
    assert_eq!(tensors(&end.checkpoint)?, tensors(&full.checkpoint)?);
    fs::remove_file(end.best_model.unwrap())?;
    let repaired = train_run(&recipe, &dir, options(true, None))?;
    assert_eq!(
        tensors(&repaired.best_model.unwrap())?,
        tensors(&full.best_model.unwrap())?
    );
    assert!(!repaired.recovered_previous);
    fs::write(&end.checkpoint, "cut")?;
    fs::write(dir.join("previous.safetensors"), "cut")?;
    let broken = snapshot(&dir)?;
    assert!(train_run(&recipe, &dir, options(true, None)).is_err());
    assert_eq!(snapshot(&dir)?, broken);
    Ok(())
}

#[test]
fn cli_requires_a_run_and_the_original_volume() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    fixture(root)?;
    let mount = root.join("drive");
    let cli = |args: &[&str]| -> Result<Value> {
        let r = Command::new(env!("CARGO_BIN_EXE_tabrivet"))
            .current_dir(root)
            .env("TABRIVET_RUN_ROOT", &mount)
            .args(["multi-binary", "train", "split/model.yaml"])
            .args(args)
            .output()?;
        ensure!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        Ok(serde_json::from_slice(&r.stdout)?)
    };
    for args in [
        &["--resume"][..],
        &["--resume", "-o", "bad"],
        &["--max-batches", "1", "-o", "bad"],
        &["--run", "new", "-o", "bad"],
        &["--run", "new", "--max-batches", "0"],
    ] {
        assert!(cli(args).is_err(), "{args:?}");
    }
    assert!(!root.join("bad").exists() && !root.join("new").exists());
    let resume = ["--run", "@run/site", "--resume"];
    fs::create_dir(&mount)?;
    let pause = cli(&["--run", "@run/site", "--max-batches", "2"])?;
    assert_eq!(pause["status"], "paused");
    assert_eq!(pause["skipped_batches"], 1);
    let offline = root.join("away");
    fs::rename(&mount, &offline)?;
    assert!(
        cli(&resume)
            .unwrap_err()
            .to_string()
            .contains("multi-binary train CONFIG --run '@run/site' --resume")
    );
    assert!(!mount.exists() && !root.join("@run").exists());
    fs::rename(offline, &mount)?;
    assert_eq!(cli(&resume)?["status"], "early_stopped");
    assert!(Predictor::load(&mount.join("site/latest.safetensors")).is_err());
    Predictor::load(&mount.join("site/best.safetensors"))?;
    Ok(())
}
