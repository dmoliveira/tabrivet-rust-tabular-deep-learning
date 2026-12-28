use super::{Path, Result, fs};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::process::Command;
use tabrivet::{StoppingGrid, StoppingOutcome};

// Only the two portable files. The original cap was reached, then extended.
fn saved(dir: &Path) -> Result<String> {
    fs::write(
        dir.join("config.toml"),
        r#"version = 1
        [data]
        train = "missing.csv"
        validation = "also-missing.csv"
        [schema]
        task = "ranking"
        group = "q"
        features = ["x"]
        target = "grade"
        [training]
        epochs = 2
        patience = 0
        "#,
    )?;
    let start = json!({"event":"start","seed":42,"inputs":{
        "train":{"rows":8,"groups":2,"sha256":"a".repeat(64)},
        "validation":{"rows":4,"groups":1,"sha256":"b".repeat(64)}
    }});
    let epoch = |n: u32, ndcg: f64, improved: bool| {
        json!({
            "event":"epoch","epoch":n,"updates":2*n,"improved":improved,
            "validation":{"kind":"ranking","rows":4,"groups":1,"skipped_zero_gain":0,
                          "ndcg_at_10":ndcg,"mrr_at_10":1.}
        })
    };
    let log = [
        start,
        epoch(1, 0.5, true),
        epoch(2, 0.625, true),
        json!({"event":"stop","epoch":2,"status":"completed"}),
        json!({"event":"resume","updates":4,"epoch_limit":8}),
        epoch(3, 0.75, true),
        epoch(4, 0.75, false),
        json!({"event":"stop","epoch":4,"status":"paused"}),
    ]
    .map(|v| v.to_string())
    .join("\r\n");
    fs::write(dir.join("metrics.jsonl"), &log)?;
    Ok(log)
}

#[test]
fn detached_cli_replays_ties_and_reports_missing_history_per_pair() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let log = saved(dir.path())?;
    let result = Command::new(env!("CARGO_BIN_EXE_tabrivet"))
        .current_dir(dir.path())
        .args([
            "preview-stopping",
            ".",
            "--min-delta",
            "0,0.25",
            "--patience",
            "2,1",
        ])
        .output()?;
    assert!(result.status.success(), "{result:?}");
    let r: Value = serde_json::from_slice(&result.stdout)?;
    assert_eq!(r["metric"], "1 - ndcg_at_10");
    assert_eq!(r["log_sha256"], hex::encode(Sha256::digest(log.as_bytes())));
    assert_eq!(r["recorded_epochs"], 4);
    assert_eq!(r["epoch_limit"], 8);
    let rows = r["previews"].as_array().unwrap();
    assert_eq!(rows.len(), 4);
    assert_eq!(
        rows[0],
        json!({
            "min_delta":0., "patience":2, "status":"insufficient_history", "required_epoch":5
        })
    );
    // The gain at epoch three exactly equals 0.25: no reset. Under
    // the strict rule the tie at epoch four keeps epoch three.
    for (row, (best, end, loss)) in rows[1..]
        .iter()
        .zip([(3, 4, 0.25), (1, 3, 0.5), (1, 2, 0.5)])
    {
        assert_eq!(row["status"], "decided");
        assert_eq!(row["best_epoch"], best);
        assert_eq!(row["completed_epochs"], end);
        assert_eq!(row["early_stopped"], true);
        assert_eq!(row["best_score"], loss);
        assert_eq!(row["metrics"]["ndcg_at_10"], 1. - loss);
    }
    let grid = StoppingGrid {
        epochs: Some(3),
        ..Default::default()
    };
    let report = grid.preview(dir.path())?;
    assert_eq!(report.recorded_epoch_limit, 8);
    let StoppingOutcome::Decided { preview, .. } = report.previews[0].outcome else {
        panic!()
    };
    assert_eq!((preview.best_epoch, preview.completed_epochs), (3, 3));
    assert!(!preview.early_stopped);
    assert_eq!(fs::read_dir(dir.path())?.count(), 2);
    assert_eq!(fs::read_to_string(dir.path().join("metrics.jsonl"))?, log);
    Ok(())
}

#[test]
fn reject_invalid_grids_and_validate_even_the_unused_log_tail() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let log = saved(path)?;
    let grid = StoppingGrid {
        epochs: Some(1),
        ..Default::default()
    };
    for values in [&[f64::INFINITY][..], &[f64::NAN], &[-0.1], &[0., -0.]] {
        assert!(
            StoppingGrid {
                min_delta: values,
                ..grid
            }
            .preview(path)
            .is_err()
        );
    }
    for limit in [0, 1_000_001] {
        assert!(
            StoppingGrid {
                epochs: Some(limit),
                ..grid
            }
            .preview(path)
            .is_err()
        );
    }
    let waits: Vec<_> = (0..128).collect();
    let max = StoppingGrid {
        min_delta: &[0., 0.25],
        patience: &waits,
        ..grid
    };
    assert_eq!(max.preview(path)?.previews.len(), 256);
    assert!(
        StoppingGrid {
            min_delta: &[0., 0.25, 0.5],
            ..max
        }
        .preview(path)
        .is_err()
    );
    assert!(
        StoppingGrid {
            patience: &[2, 2],
            ..grid
        }
        .preview(path)
        .is_err()
    );

    let writer = fs::File::create(path.join("run.lock"))?;
    writer.try_lock()?;
    assert!(grid.preview(path).is_err());
    writer.unlock()?;
    drop(writer);
    for bad in [
        log.replace("\"seed\":42", "\"seed\":11"),
        log.replace(&"a".repeat(64), &"b".repeat(64)),
        log.replace("\"epoch\":3", "\"epoch\":2"),
        log.replace("\"epoch_limit\":8", "\"epoch_limit\":1"),
        log.replace(
            &json!({"event":"resume","updates":4,"epoch_limit":8}).to_string(),
            &json!({"event":"resume","updates":3,"epoch_limit":8}).to_string(),
        ),
        log.replace("\"improved\":false", "\"improved\":true"),
        log.replace("\"ndcg_at_10\":0.75", "\"ndcg_at_10\":1.25"),
        log.replace("\"mrr_at_10\":1.0", "\"mrr_at_10\":-1.0"),
        log.replacen("\"groups\":1", "\"groups\":2", 1),
        log.replace("\"paused\"", "\"early_stopped\""),
        format!("{log}\n{{"),
        format!("{log}\n{}{{\"event\":\"log_repaired\"}}", " ".repeat(8192)),
    ] {
        fs::write(path.join("metrics.jsonl"), &bad)?;
        assert!(grid.preview(path).is_err(), "{bad}");
    }
    Ok(())
}
