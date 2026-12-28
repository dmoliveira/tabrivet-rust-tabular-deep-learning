//! Two disjoint one-timestamp tests, with one and three physical records.
use anyhow::Result;
use std::fs;
use tabrivet::data::{CsvTimeFolds, TimeAxis, TimeOrder, TimeSplit, TimeUnit};

fn source() -> String {
    let mut text = String::from("t,o,x,y\n");
    for (row, time) in [
        "1", "1", "2", "3", "3", "4", "5", "6", "6", "7", "08", "+8", "8",
    ]
    .into_iter()
    .enumerate()
    {
        let origin = time.parse::<i32>().unwrap() - 2;
        let label = if row >= 10 {
            1
        } else if row == 9 {
            3
        } else {
            row + 1
        };
        text.push_str(&format!("{time},{origin},{row},{label}\n"));
    }
    text
}

fn axis() -> TimeAxis {
    let mut axis = TimeAxis::new("t").with_origin("o");
    axis.order = TimeOrder::Integer;
    axis
}

fn split() -> TimeSplit {
    TimeSplit {
        folds: 2,
        test_rows: Some(1),
        gap: 1,
        selection_rows: 1,
        max_train_rows: Some(2),
    }
}

#[test]
fn whole_clock_values_cover_training_caps_gaps_selection_and_test() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("source.csv");
    fs::write(&path, source())?;
    assert!(CsvTimeFolds::from_csv(&path, axis(), split()).is_err());
    let plan =
        |options| CsvTimeFolds::from_csv_with_unit(&path, axis(), options, TimeUnit::Timestamps);
    let folds = plan(split())?;
    let s = folds.summary();
    assert_eq!((s.input.rows, s.input.groups), (13, Some(8)));
    let a = &s.windows[0];
    let b = &s.windows[1];
    assert_eq!(
        (&a.train, &a.selection, &a.test),
        (&(2..5), &Some(6..7), &(9..10))
    );
    assert_eq!(
        (&b.train, &b.selection, &b.test),
        (&(3..6), &Some(7..9), &(10..13))
    );
    let dir = root.path().join("split");
    folds.write(1, &dir)?;
    assert_eq!(
        fs::read_to_string(dir.join("test.csv"))?,
        "t,o,x,y\n08,6,10,1\n+8,6,11,1\n8,6,12,1\n"
    );
    assert_eq!(
        fs::read_to_string(dir.join("validation.csv"))?,
        "t,o,x,y\n6,4,7,8\n6,4,8,9\n"
    );
    let expanding = plan(TimeSplit {
        max_train_rows: None,
        ..split()
    })?;
    assert_eq!(expanding.summary().windows[1].train, 0..6);
    assert!(plan(TimeSplit { gap: 0, ..split() }).is_err());
    assert!(
        plan(TimeSplit {
            test_rows: Some(3),
            ..split()
        })
        .is_err()
    );
    for bad in [
        source().replace("08,6,10", "6,6,10"),
        source().replace("+8,6,11", "+8,5,11"),
        source().replace("08,6,10", "08,5,10"),
        "t,o,x,y\n1,0,1,1\n".into(),
        "t,o,x,y\n".into(),
    ] {
        fs::write(&path, bad)?;
        assert!(plan(split()).is_err());
    }
    assert!(folds.write(0, &root.path().join("changed")).is_err());
    Ok(())
}

#[test]
fn fixed_width_times_keep_all_equal_rows_even_without_a_recipe() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("series.csv");
    fs::write(
        &path,
        "date,x\n01,a\n01,b\n02,c\n03,d\n03,e\n04,f\n04,g\n04,h\n",
    )?;
    let folds = CsvTimeFolds::from_csv_with_unit(
        &path,
        TimeAxis::new("date"),
        TimeSplit {
            folds: 2,
            ..Default::default()
        },
        TimeUnit::Timestamps,
    )?;
    let w = &folds.summary().windows;
    assert_eq!(w[0].train, 0..3);
    assert_eq!(w[0].selection, None);
    assert_eq!(w[0].test, 3..5);
    assert_eq!(w[1].test, 5..8);
    Ok(())
}

#[test]
fn rescore_unequal_windows_by_row_and_reject_a_cut_through_a_timestamp() -> Result<()> {
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use tabrivet::FoldExport;
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let path = dir.join("source.csv");
    let input = source();
    fs::write(&path, &input)?;
    let hash = |s: &str| hex::encode(Sha256::digest(s.as_bytes()));
    let scores = "source_row,fold,prediction\n10,0,0\n11,1,0\n12,1,0\n13,1,0\n";
    fs::write(dir.join("out-of-fold.csv"), scores)?;
    let plan = CsvTimeFolds::from_csv_with_unit(&path, axis(), split(), TimeUnit::Timestamps)?;
    let s = plan.summary();
    let mut report = json!({
        "source":s.input, "options":s.options, "axis":s.axis,
        "out_of_fold":{"path":"out-of-fold.csv", "rows":4, "bytes":scores.len(), "sha256":hash(scores)},
        "pooled":{"kind":"regression", "rows":4, "rmse":3_f64.sqrt(), "mae":1.5, "r2":-3.},
        "folds":[
            {"fold":0,"window":s.windows[0],"outer":{"rows":1,"sha256":hash("t,o,x,y\n7,5,9,3\n")}},
            {"fold":1,"window":s.windows[1],"outer":{"rows":3,"sha256":hash("t,o,x,y\n08,6,10,1\n+8,6,11,1\n8,6,12,1\n")}}
        ]
    });
    let save = |r: &serde_json::Value| fs::write(dir.join("report.json"), r.to_string());
    save(&report)?;
    let export = FoldExport::open(dir)?;
    let result = export.score_predictions(&path, "y", None)?;
    assert_eq!(export.first_source_row(), 10);
    // Errors 3 and [1, 1, 1]: equal-window mean 2, pooled sqrt(12 / 4).
    assert_eq!(result.report.metrics.rows(), 4);
    assert_eq!(result.report.metrics.score(), 3_f64.sqrt());
    let mut bad = report.clone();
    bad["folds"][0]["window"]["test"]["end"] = json!(11);
    save(&bad)?;
    assert!(FoldExport::open(dir).is_err());
    // A consistent, monotonic record map can still divide a timestamp.
    // Move the boundary after timestamp 3 inside its pair of records.
    report["folds"][0]["window"]["train"]["end"] = json!(4);
    save(&report)?;
    assert!(
        FoldExport::open(dir)?
            .score_predictions(&path, "y", None)
            .is_err()
    );
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn future_feature_outlier_does_not_change_checkpoint_or_training_statistics() -> Result<()> {
    use std::process::Command;
    use tabrivet::{Backend, Config, FoldExport, Predictor, Schema, Task};
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut config = Config::new(
        Schema::new(Task::Regression, "y", vec!["x".into()]),
        root.join("train.csv"),
        root.join("unused.csv"),
    );
    config.model.width = 8;
    config.training.epochs = 3;
    config.training.threads = 1;
    config.training.batch_size = 2;
    config.write_new(&root.join("series.yaml"))?;
    let invoke = |command: &str, extra: &[&str]| -> Result<serde_json::Value> {
        let out = Command::new(env!("CARGO_BIN_EXE_tabrivet"))
            .current_dir(root)
            .args([
                command,
                "series.yaml",
                "--time",
                "t",
                "--origin",
                "o",
                "--time-order",
                "integer",
                "--unit",
                "timestamps",
                "--folds",
                "2",
                "--test-rows",
                "1",
                "--selection-rows",
                "1",
                "--max-train-rows",
                "2",
                "--gap",
                "1",
            ])
            .args(extra)
            .output()?;
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        Ok(serde_json::from_slice(&out.stdout)?)
    };
    fs::write(&config.data.train, source())?;
    let preview = invoke("time-folds", &[])?;
    let first = invoke("backtest", &["--run", "first", "--out-of-fold"])?;
    assert_eq!(first["source"], preview["input"]);
    let scores =
        FoldExport::open(root.join("first"))?.score_predictions(&config.data.train, "y", None)?;
    assert!(
        (scores.report.metrics.score() - first["pooled"]["rmse"].as_f64().unwrap()).abs() < 1e-5
    );
    let errors = |i: usize| first["folds"][i]["metrics"]["rmse"].as_f64().unwrap();
    let pooled = ((errors(0).powi(2) + 3. * errors(1).powi(2)) / 4.).sqrt();
    assert!((pooled - first["pooled"]["rmse"].as_f64().unwrap()).abs() < 1e-10);
    fs::write(
        &config.data.train,
        source().replace("8,6,12,1", "8,6,1000000,1"),
    )?;
    let after = invoke("backtest", &["--run", "after"])?;
    for i in 0..2 {
        let (a, b) = (&first["folds"][i], &after["folds"][i]);
        assert_eq!(a["window"], preview["windows"][i]);
        assert_eq!(a["outer"]["rows"], [1, 3][i]);
        for field in [
            "train",
            "validation",
            "selection",
            "best_epoch",
            "content_sha256",
        ] {
            assert!(!a[field].is_null());
            assert_eq!(a[field], b[field]);
        }
        for name in ["first", "after"] {
            let model = Predictor::load(
                &root.join(format!("{name}/fold-{i:03}/fit/best.safetensors")),
                Backend::Cpu,
            )?;
            assert_eq!(model.profile().columns[0].mean, 3. + i as f64);
        }
    }
    assert_ne!(first["folds"][1]["outer"], after["folds"][1]["outer"]);
    Ok(())
}
