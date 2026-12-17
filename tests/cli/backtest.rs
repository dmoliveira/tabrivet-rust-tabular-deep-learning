use super::{
    Backend, Path, Predictor, Result, Value, check_peak_ram,
    cross_validation::{check_selection, near},
    fs, reject, run,
};
use std::sync::atomic::AtomicBool;
use tabrivet::{
    BacktestOptions, Config, FoldExport, Metrics, PredictionColumns, PredictionCsv, Schema, Task,
    data::{CsvTimeFolds, TimeAxis, TimeOrder, TimeSplit},
};

fn recipe(root: &Path, task: Task) -> Result<Config> {
    let mut schema = Schema::new(task, "y", vec!["x".into()]);
    schema.quantile = (task == Task::Quantile).then_some(0.8);
    schema.classes = (task == Task::Multiclass).then_some(3);
    let mut config = Config::new(schema, root.join("source.csv"), root.join("unused.csv"));
    config.training.seed = 7;
    config.training.batch_size = 2;
    config.training.epochs = 3;
    config.model.width = 8;
    let mut rows = String::from("t,o,x,y,w,note\r\n");
    let mut suffix = String::from("source_row,y,w\n");
    for i in 0..22 {
        let y = match task {
            Task::Binary => i % 2,
            Task::Multiclass | Task::Poisson => i % 3,
            _ if i >= 19 => 100,
            _ => i * i,
        };
        let mut weight = String::new();
        if i >= 13 {
            weight = [0, 0, 1, 1, 2, 3, 0, 2, 1][i - 13].to_string();
            suffix.push_str(&format!("{},{y},{weight}\n", i + 1));
        }
        rows.push_str(&format!(
            "{i},{},{i},{y},{weight},\"a,\nb\"\r\n",
            i as i32 - 2
        ));
    }
    fs::write(&config.data.train, rows)?;
    fs::write(root.join("suffix.csv"), suffix)?;
    Ok(config)
}

fn axis() -> TimeAxis {
    let mut axis = TimeAxis::new("t").with_origin("o");
    axis.order = TimeOrder::Integer;
    axis
}

fn split() -> TimeSplit {
    TimeSplit {
        folds: 3,
        test_rows: Some(3),
        gap: 1,
        selection_rows: 2,
        max_train_rows: Some(6),
    }
}

#[test]
fn rolling_scores_match_independent_weekly_exports_and_the_whole_test_suffix() -> Result<()> {
    use PredictionColumns::*;
    for (task, columns) in [
        (Task::Regression, Regression("prediction")),
        (Task::Poisson, Poisson("prediction")),
        (
            Task::Quantile,
            Quantile {
                column: "prediction",
                quantile: 0.8,
            },
        ),
        (
            Task::Binary,
            Probabilities(&["probability_0", "probability_1"]),
        ),
        (
            Task::Multiclass,
            Probabilities(&["probability_0", "probability_1", "probability_2"]),
        ),
    ] {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        // The SDK has no need to resolve or open the external validation path.
        let config = recipe(root, task)?;
        let plan = CsvTimeFolds::from_config(&config, axis(), split())?;
        let dir = root.join("run");
        let report = plan.backtest_with(
            &dir,
            BacktestOptions {
                weight_column: Some("w"),
                out_of_fold: true,
                interrupt: None,
            },
        )?;
        assert_eq!(report.training_seed, 7);
        assert_eq!(report.folds.len(), 3);
        assert_eq!(report.source.rows, 22);
        assert_eq!(report.pooled.rows(), 9);
        let predictions = report.out_of_fold.unwrap();
        assert_eq!(predictions.rows, 9);
        assert_eq!(predictions.bytes, fs::metadata(&predictions.path)?.len());
        let mut check = PredictionCsv::new("y", columns);
        check.scores = Some(&predictions.path);
        check.row_id = Some("source_row");
        let labels = root.join("suffix.csv");
        let plain = check.report(&labels)?;
        assert_eq!(plain.scores_sha256, Some(predictions.sha256));
        near(&plain.report.metrics, &report.pooled)?;
        // Read the original, multiline CSV directly. The unscored history
        // has blank weights, and each test window uses a different model.
        let export = FoldExport::open(&dir)?;
        assert_eq!(export.first_source_row(), 14);
        let direct = export.score_predictions(&config.data.train, "y", None)?;
        assert_eq!(direct.input_sha256, report.source.sha256);
        assert_eq!(direct.report, plain.report);
        assert_eq!(direct.scores_sha256, plain.scores_sha256);
        check.weight_column = Some("w");
        let weighted = report.weighted.unwrap();
        let scores = export.score_predictions(&config.data.train, "y", Some("w"))?;
        assert_eq!(scores.report, check.report(&labels)?.report);
        near(&scores.report.metrics, &weighted.pooled.metrics)?;
        assert_eq!(weighted.pooled.weight_sum, 10.);
        assert_eq!(weighted.pooled.zero_rows, 3);
        let mut rows = csv::Reader::from_path(predictions.path)?.into_records();
        for (i, f) in report.folds.iter().enumerate() {
            let fold = &f.result;
            check_selection(fold)?;
            assert_eq!(fold.fold, i);
            assert_eq!(f.window, plan.summary().windows[i]);
            assert_eq!(
                (fold.train.rows, f.validation.rows, fold.outer.rows),
                (6, 2, 3)
            );
            let base = dir.join(format!("fold-{i:03}"));
            let test = base.join("test.csv");
            let model = Predictor::load(&fold.model, Backend::Cpu)?;
            assert_eq!(model.profile().columns[0].mean, 5.5 + 3. * i as f64);
            assert_eq!(model.evaluate(&test, 2)?, fold.metrics);
            let standalone = root.join(format!("predictions-{i}.csv"));
            model.predict_csv(&test, &standalone, 2)?;
            for record in csv::Reader::from_path(standalone)?.records() {
                let joined = rows.next().unwrap()?;
                assert_eq!(joined[1].parse::<usize>()?, i);
                assert!(joined.iter().skip(2).eq(record?.iter()));
            }
        }
        assert!(rows.next().is_none());
        if task == Task::Regression {
            assert!(matches!(
                report.equal_fold,
                Metrics::Regression { r2: None, .. }
            ));
            assert!(matches!(
                report.pooled,
                Metrics::Regression { r2: Some(_), .. }
            ));
            assert_ne!(report.pooled.score(), report.equal_fold.score());
        }
    }
    Ok(())
}

#[test]
fn cli_uses_earlier_validation_and_never_selects_on_later_labels() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let config = recipe(root, Task::Regression)?;
    fs::write(&config.data.validation, "not even a training CSV")?;
    config.write_new(&root.join("fixed.yaml"))?;
    let args = [
        "backtest",
        "fixed.yaml",
        "--time",
        "t",
        "--origin",
        "o",
        "--time-order",
        "integer",
        "--folds",
        "3",
        "--test-rows",
        "3",
        "--selection-rows",
        "2",
        "--gap",
        "1",
        "--run",
        "a",
    ];
    let first = run(root, &args)?;
    check_peak_ram(&first);
    assert_eq!(
        first,
        serde_json::from_slice::<Value>(&fs::read(root.join("a/report.json"))?)?
    );
    assert!(first.get("out_of_fold").is_none() && first.get("weighted").is_none());
    assert!(!root.join("a/out-of-fold.csv").exists());
    reject(root, &args, "new cross-validation directory")?;
    // An absent validation CSV has no effect on backtesting. An ordinary
    // two-file training command must still reject the same recipe.
    fs::remove_file(&config.data.validation)?;
    reject(root, &["check", "fixed.yaml"], "cannot locate")?;
    let source = fs::read_to_string(&config.data.train)?;
    fs::write(
        &config.data.train,
        source.replace("21,19,21,100,", "21,19,21,999,"),
    )?;
    let mut args = args;
    *args.last_mut().unwrap() = "b";
    let second = run(
        root,
        &[&args[..], &["--out-of-fold", "--weight-column", "w"]].concat(),
    )?;
    assert_eq!(second["out_of_fold"]["rows"], 9);
    assert_eq!(second["weighted"]["pooled"]["weight_sum"], 10.);
    assert_ne!(first["source"], second["source"]);
    for i in 0..3 {
        let (a, b) = (&first["folds"][i], &second["folds"][i]);
        assert_eq!(a["train"]["rows"], 9 + 3 * i);
        assert_eq!(a["validation"]["rows"], 2);
        for key in [
            "train",
            "validation",
            "selection",
            "best_epoch",
            "content_sha256",
        ] {
            assert_eq!(a[key], b[key]);
        }
        assert_eq!(a["metrics"] == b["metrics"], i != 2);
    }
    Ok(())
}

#[test]
fn one_file_recipe_supports_both_planners_and_backtesting_but_not_a_direct_fit() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let folder = root.join("experiment");
    fs::create_dir(&folder)?;
    recipe(&folder, Task::Regression)?;
    let config = "experiment/plan.yaml";
    fs::write(
        root.join(config),
        "\
version: 1
data: {train: source.csv}
schema: {task: regression, target: y, features: [x]}
model: {width: 8}
training: {epochs: 2, seed: 7, batch_size: 2}
",
    )?;
    let windows = [
        config,
        "--time",
        "t",
        "--origin",
        "o",
        "--time-order",
        "integer",
        "--test-rows",
        "3",
        "--selection-rows",
        "2",
        "--folds",
        "3",
        "--gap",
        "1",
    ];
    let preview = run(
        root,
        &[
            &["time-folds"][..],
            &windows,
            &["--holdout", "1", "-o", "part"],
        ]
        .concat(),
    )?;
    let saved = run(root, &["check", "part/config.yaml"])?;
    let fits = run(
        root,
        &[&["backtest"][..], &windows, &["--run", "fits"]].concat(),
    )?;
    assert_eq!(fits["source"], preview["input"]);
    assert_eq!(fits["training_seed"], 7);
    assert_eq!(fits["folds"][1]["window"], preview["windows"][1]);
    for part in ["train", "validation"] {
        assert_eq!(fits["folds"][1][part], saved["inputs"][part]);
    }
    let grouped = run(
        root,
        &["group-folds", config, "--group", "t", "--folds", "2"],
    )?;
    assert_eq!(grouped["input"]["sha256"], fits["source"]["sha256"]);
    for cmd in ["train", "cross-validate"] {
        let mut args = vec![cmd, config, "--run", "invalid"];
        if cmd == "cross-validate" {
            args.extend(["--group", "t"]);
        }
        reject(root, &args, "validation")?;
        assert!(!root.join("invalid").exists());
    }
    Ok(())
}

#[test]
fn preflight_and_late_failure_leave_no_partial_results() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let config = recipe(root, Task::Regression)?;
    let dir = root.join("run");
    let raw = CsvTimeFolds::from_csv(&config.data.train, axis(), split())?;
    assert!(raw.backtest(&dir).is_err());
    let plan = || CsvTimeFolds::from_config(&config, axis(), split());
    let original = plan()?;
    let out = BacktestOptions {
        out_of_fold: true,
        ..Default::default()
    };
    let stop = AtomicBool::new(true);
    assert!(
        original
            .backtest_with(
                &dir,
                BacktestOptions {
                    interrupt: Some(&stop),
                    ..out
                }
            )
            .is_err()
    );
    let weighted = |name| BacktestOptions {
        weight_column: Some(name),
        ..out
    };
    for key in ["x", "y", "t", "o", "absent"] {
        assert!(original.backtest_with(&dir, weighted(key)).is_err());
    }
    let source = fs::read_to_string(&config.data.train)?;
    fs::write(
        &config.data.train,
        source.replace("0,-2,0,0,", "0,-2,0,88,"),
    )?;
    // A change outside every rolling window also invalidates the snapshot.
    let error = original.backtest(&dir).unwrap_err();
    assert!(error.to_string().contains("changed since planning"));
    fs::write(
        &config.data.train,
        source.replace("15,13,15,225,1,", "15,13,15,225,0,"),
    )?;
    let error = plan()?.backtest_with(&dir, weighted("w")).unwrap_err();
    assert!(
        format!("{error:#}").contains("positive weight"),
        "{error:#}"
    );
    assert!(!dir.exists());
    fs::write(
        &config.data.train,
        source.replace("21,19,21,100,", "21,19,21,?,"),
    )?;
    let error = plan()?.backtest_with(&dir, out).unwrap_err();
    assert!(format!("{error:#}").contains("scoring fold 2"), "{error:#}");
    assert!(dir.join("fold-002/fit/best.safetensors").exists());
    assert!(!dir.join("report.json").exists());
    assert!(!dir.join("out-of-fold.csv").exists());
    assert_eq!(fs::read_dir(dir)?.count(), 3);
    Ok(())
}
