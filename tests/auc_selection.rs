#![cfg(feature = "train")]
use anyhow::Result;
use std::{fs, path::Path};
use tabrivet::{
    Backend, ClassificationScores, Config, FoldOptions, Grid, Predictor, Schema, SelectionMetric,
    StoppingGrid, StoppingOutcome, Task,
    train::{self, Options},
};

#[test]
fn loss_and_rank_choose_different_epochs() -> Result<()> {
    let plan = tabrivet::config::Training {
        epochs: 2,
        patience: 1,
        ..Default::default()
    };
    let mut losses = Vec::new();
    let mut errors = Vec::new();
    for ps in [[0.45, 0.46, 0.54, 0.55], [0.01, 0.55, 0.45, 0.99], [0.5; 4]] {
        let mut s = ClassificationScores::new(2)?;
        for (y, p) in [0, 0, 1, 1].into_iter().zip(ps) {
            s.push_probabilities_f64(y, &[1. - p, p])?;
        }
        let r = s.finish()?;
        losses.push(r.metrics.score());
        errors.push(1. - r.roc_auc.unwrap());
    }
    assert_eq!(errors, [0., 0.25, 0.5]);
    assert_eq!(
        plan.preview_stopping(losses[..2].iter().copied())?
            .best_epoch,
        2
    );
    for scores in [[0., 0.25], [0.5, 0.5]] {
        let p = plan.preview_stopping(scores)?;
        assert_eq!(
            (p.best_epoch, p.completed_epochs, p.early_stopped),
            (1, 2, true)
        );
    }
    let margin = tabrivet::config::Training {
        min_delta: 0.25,
        ..plan
    };
    assert_eq!(margin.preview_stopping([0.5, 0.25])?.best_epoch, 1);
    Ok(())
}

fn history(path: &Path) -> Result<Vec<(serde_json::Value, serde_json::Value, serde_json::Value)>> {
    let mut rows = vec![];
    for line in fs::read_to_string(path.join("metrics.jsonl"))?.lines() {
        let e: serde_json::Value = serde_json::from_str(line)?;
        if e["event"] == "epoch" {
            rows.push((
                e["validation"].clone(),
                e["roc_auc"].clone(),
                e["improved"].clone(),
            ));
        }
    }
    Ok(rows)
}

#[test]
fn seeded_auc_replay_resume_and_export_agree() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let a = dir.join("a.csv");
    let b = dir.join("b.csv");
    fs::write(&a, "x,y\n0,0\n1,0\n2,0\n3,1\n4,0\n5,1\n6,0\n7,1\n")?;
    fs::write(&b, "x,y\n8,0\n9,0\n1,1\n2,0\n")?;
    let mut cfg = Config::new(Schema::new(Task::Binary, "y", vec!["x".into()]), &a, &b);
    assert!(
        serde_json::to_value(&cfg.training)?
            .get("selection_metric")
            .is_none()
    );
    cfg.training.selection_metric = SelectionMetric::RocAuc;
    cfg.training.batch_size = 4;
    cfg.training.epochs = 5;
    cfg.training.patience = 2;
    let full = dir.join("full");
    let resumed = dir.join("resumed");
    let run = train::train(&cfg, &full, None, Options::default())?;
    train::train(
        &cfg,
        &resumed,
        None,
        Options {
            max_steps: Some(3),
            ..Default::default()
        },
    )?;
    let file = resumed.join("config.toml");
    let saved = fs::read_to_string(&file)?;
    let log_path = resumed.join("metrics.jsonl");
    let log = fs::read(&log_path)?;
    fs::write(&file, saved.replace("roc_auc", "task_default"))?;
    assert!(train::resume(&resumed, None, Options::default()).is_err());
    assert_eq!(log, fs::read(&log_path)?);
    fs::remove_file(&log_path)?;
    let error = train::resume(&resumed, None, Options::default()).unwrap_err();
    assert!(error.to_string().contains("config differs") && !log_path.exists());
    fs::write(&log_path, log)?;
    fs::write(&file, saved)?;
    let r = train::resume(&resumed, None, Options::default())?;
    assert_eq!(r.best, run.best);
    assert_eq!(r.last_roc_auc, run.last_roc_auc);
    assert_eq!(history(&full)?, history(&resumed)?);
    let best = r.best.unwrap();
    let replay = StoppingGrid::default().preview(&resumed)?;
    assert_eq!(replay.metric, "1 - roc_auc");
    assert_eq!(replay.previews[0].roc_auc, best.roc_auc);
    let StoppingOutcome::Decided { preview, .. } = replay.previews[0].outcome else {
        panic!()
    };
    assert_eq!(
        (preview.best_epoch, preview.best_score),
        (best.epoch, best.selection_loss())
    );
    let mut outputs = Vec::new();
    for (i, path) in [r.best_model.unwrap(), run.best_model.unwrap()]
        .iter()
        .enumerate()
    {
        let model = Predictor::load(path, Backend::Cpu)?;
        assert_eq!(model.classification_report(&b, 4)?.roc_auc, best.roc_auc);
        let out = dir.join(format!("p{i}.csv"));
        model.predict_csv(&b, &out, 3)?;
        outputs.push(fs::read(out)?);
    }
    assert_eq!(outputs[0], outputs[1]);
    fs::write(&b, "x,y\n0,1\n1,1\n")?;
    let dest = dir.join("invalid");
    let err = train::train(&cfg, &dest, None, Options::default()).unwrap_err();
    assert!(err.to_string().contains("undefined") && !dest.exists());
    cfg.schema.task = Task::Regression;
    assert!(cfg.validate().is_err());
    cfg.schema.task = Task::Binary;
    cfg.training.selection_metric = SelectionMetric::TaskDefault;
    assert!(
        train::train(&cfg, &dest, None, Options::default())?
            .last_roc_auc
            .is_none()
    );
    let default_log = dest.join("metrics.jsonl");
    fs::remove_file(&default_log)?;
    assert!(
        train::resume(&dest, None, Options::default())?
            .last_roc_auc
            .is_none()
    );
    assert!(default_log.is_file());
    Ok(())
}

#[test]
fn only_inner_validation_supplies_the_selection_auc() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let p = tmp.path();
    let mut c = Config::new(
        Schema::new(Task::Binary, "y", vec!["x".into()]),
        p.join("source.csv"),
        p.join("inner.csv"),
    );
    c.training.selection_metric = SelectionMetric::RocAuc;
    c.training.epochs = 3;
    c.training.batch_size = 3;
    c.model.width = 8;
    // Four single-class outer folds. Every training complement still has
    // both classes, and the distinct validation group has one positive.
    fs::write(
        &c.data.train,
        "id,x,y\na,1,1\nb,2,0\nc,3,0\nd,4,1\na,5,1\nb,6,0\nc,7,0\nd,8,1\n",
    )?;
    fs::write(&c.data.validation, "id,x,y\nz,0,0\nz,3,0\nz,6,1\n")?;
    let options = FoldOptions {
        group: Some("id"),
        folds: 4,
        ..Default::default()
    };
    let report = options.run(&c, &p.join("folds"), None)?;
    for fold in report.folds {
        let model = Predictor::load(&fold.model, Backend::Cpu)?;
        let validation = model.classification_report(&c.data.validation, 3)?;
        assert!(validation.roc_auc.is_some());
        assert_eq!(fold.selection_roc_auc, validation.roc_auc);
        assert_eq!(fold.selection, validation.metrics);
        let replay = StoppingGrid::default().preview(fold.model.parent().unwrap())?;
        assert_eq!(replay.previews[0].roc_auc, validation.roc_auc);
    }
    let grid = Grid {
        width: Some(vec![8, 12]),
        ..Default::default()
    };
    let search = grid.run(&c, &p.join("tune"), None)?;
    assert_eq!(search.metric, "1 - roc_auc");
    for trial in &search.leaderboard {
        for seed in &trial.runs {
            assert_eq!(seed.score, 1. - seed.roc_auc.unwrap());
        }
    }
    Ok(())
}
