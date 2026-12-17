use super::{Backend, Path, Predictor, Result, Value, check_peak_ram, fs, reject, run};
use std::sync::atomic::AtomicBool;
use tabrivet::{
    Config, FoldExport, FoldOptions, FoldOutputs, Metrics, RankingCsv, Schema, Task,
    WeightedScores, cross_validate,
};

const EXPORT: FoldOutputs = FoldOutputs {
    equal_groups: false,
    out_of_fold: true,
};

pub(super) fn check_selection(fold: &tabrivet::FoldResult) -> Result<()> {
    let report = tabrivet::StoppingGrid::default().preview(fold.model.parent().unwrap())?;
    let tabrivet::StoppingOutcome::Decided { preview, metrics } = &report.previews[0].outcome
    else {
        panic!("complete fit should decide its own stopping rule");
    };
    assert_eq!(preview.best_epoch, fold.best_epoch);
    assert_eq!(preview.completed_epochs, fold.completed_epochs);
    assert_eq!(preview.best_score, fold.selection.score());
    assert_eq!(metrics, &fold.selection);
    Ok(())
}

fn recipe(dir: &Path, task: Task) -> Result<Config> {
    let mut schema = Schema::new(task, "y", vec!["x".into()]);
    schema.quantile = (task == Task::Quantile).then_some(0.8);
    schema.classes = (task == Task::Multiclass).then_some(3);
    // Interleaved groups, a partial batch, a zero-mass batch and a
    // constant-target fold. IDs "01" and "1" must remain distinct.
    let mut csv = String::from("id,x,y,w\n");
    for (i, (id, label, w)) in [
        ("01", 0, 0),
        ("1", 0, 2),
        ("山", 0, 1),
        ("01", 1, 0),
        ("1", 2, 3),
        ("01", 2, 1),
        ("山", 0, 0),
        ("01", 1, 1),
        ("1", 1, 3),
        ("01", 0, 3),
    ]
    .into_iter()
    .enumerate()
    {
        let y = if task == Task::Binary {
            label % 2
        } else {
            label
        };
        csv.push_str(&format!("{id},{i},{y},{w}\n"));
    }
    let mut c = Config::new(schema, dir.join("train.csv"), dir.join("select.csv"));
    fs::write(&c.data.train, csv)?;
    fs::write(&c.data.validation, "x,id,y\n2,other,1\n5,other,0\n")?;
    c.model.width = 8;
    c.training.epochs = 2;
    c.training.batch_size = 2;
    c.training.seed = 7;
    Ok(c)
}

fn options() -> FoldOptions<'static> {
    FoldOptions {
        group: Some("id"),
        folds: 3,
        split_seed: 83,
        weight_column: Some("w"),
    }
}

pub(super) fn near(a: &Metrics, b: &Metrics) -> Result<()> {
    let (a, b) = (serde_json::to_value(a)?, serde_json::to_value(b)?);
    for (key, val) in a.as_object().unwrap() {
        if let Some(x) = val.as_f64() {
            assert!((x - b[key].as_f64().unwrap()).abs() < 1e-11, "{a} vs {b}");
        } else {
            assert_eq!(val, &b[key]);
        }
    }
    Ok(())
}

#[test]
fn pooled_metrics_match_scoring_all_outer_exports_together() -> Result<()> {
    for task in [
        Task::Regression,
        Task::Poisson,
        Task::Quantile,
        Task::Binary,
        Task::Multiclass,
    ] {
        let tmp = tempfile::tempdir()?;
        let c = recipe(tmp.path(), task)?;
        let dir = tmp.path().join("run");
        let r = options().run_with(&c, &dir, EXPORT, None)?;
        let file = r.out_of_fold.as_ref().unwrap();
        assert_eq!(file.path, dir.join("out-of-fold.csv"));
        assert_eq!(file.rows, 10);
        let mut merged = csv::Reader::from_path(&file.path)?;
        let header = merged.headers()?.clone();
        let joined = merged.into_records().collect::<csv::Result<Vec<_>>>()?;
        assert_eq!(joined.len(), 10);
        assert_eq!((&header[0], &header[1]), ("source_row", "fold"));
        let w = r.weighted.as_ref().unwrap();
        assert_eq!((r.training_seed, r.split_seed), (7, 83));
        assert_eq!((r.source.groups, r.selection.groups), (Some(3), Some(1)));
        assert_eq!(
            (
                w.pooled.weight_sum,
                w.pooled.positive_rows,
                w.pooled.zero_rows
            ),
            (14., 7, 3)
        );
        assert_eq!(w.pooled.effective_rows, 196. / 34.);
        let make = || match task {
            Task::Binary | Task::Multiclass => {
                WeightedScores::classification(c.schema.classes.unwrap_or(2)).unwrap()
            }
            Task::Poisson => WeightedScores::poisson(),
            Task::Quantile => WeightedScores::quantile(0.8).unwrap(),
            _ => WeightedScores::regression(),
        };
        let (mut plain, mut weighted) = (make(), make());
        for (f, count) in r.folds.iter().zip([5, 3, 2]) {
            check_selection(f)?;
            assert_eq!((f.outer.rows, f.train.rows), (count, 10 - count));
            let path = dir.join(format!("fold-{:03}", f.fold));
            let outer = path.join("outer.csv");
            let model = Predictor::load(&f.model, Backend::Cpu)?;
            assert_eq!(model.content_sha256(), f.content_sha256);
            assert_eq!(model.evaluate(&outer, 2)?, f.metrics);
            assert_eq!(
                model.evaluate_weighted(&outer, "w", 2)?,
                *f.weighted.as_ref().unwrap()
            );
            let export = path.join("export.csv");
            assert_eq!(model.predict_csv(&outer, &export, 2)?, count);
            let mut labels = csv::Reader::from_path(outer)?;
            let mut predictions = csv::Reader::from_path(export)?;
            assert!(header.iter().skip(2).eq(predictions.headers()?.iter()));
            for (y, p) in labels.records().zip(predictions.records()) {
                let (y, p) = (y?, p?);
                // In this fixture the feature is the original zero-based
                // position, independent of group, target or fold assignment.
                let index: usize = y[1].parse()?;
                let oof = &joined[index];
                assert_eq!(oof[0].parse::<usize>()?, index + 1);
                assert_eq!(oof[1].parse::<usize>()?, f.fold);
                assert!(
                    oof.iter().skip(2).eq(p.iter()),
                    "{task:?}: {oof:?} vs {p:?}"
                );
                for (s, weight) in [(&mut plain, 1.), (&mut weighted, y[3].parse()?)] {
                    if task.is_classification() {
                        let probs = p
                            .iter()
                            .skip(1)
                            .map(str::parse)
                            .collect::<Result<Vec<_>, _>>()?;
                        s.push_probabilities(y[2].parse()?, &probs, weight)?;
                    } else {
                        s.push(y[2].parse()?, p[0].parse()?, weight)?;
                    }
                }
            }
        }
        near(&r.pooled, &plain.finish()?.metrics)?;
        near(&w.pooled.metrics, &weighted.finish()?.metrics)?;
        let export = FoldExport::open(&dir)?;
        assert_eq!(export.first_source_row(), 1);
        let plain = export.score_predictions(&c.data.train, "y", None)?;
        let by_weight = export.score_predictions(&c.data.train, "y", Some("w"))?;
        near(&plain.report.metrics, &r.pooled)?;
        near(&by_weight.report.metrics, &w.pooled.metrics)?;
        for (mean, values) in [
            (
                &r.equal_fold,
                r.folds.iter().map(|f| f.metrics.score()).sum::<f64>(),
            ),
            (
                &w.equal_fold,
                r.folds
                    .iter()
                    .map(|f| f.weighted.as_ref().unwrap().metrics.score())
                    .sum::<f64>(),
            ),
        ] {
            assert!((mean.score() - values / 3.).abs() < 1e-12);
        }
        if task == Task::Regression {
            assert!(matches!(r.equal_fold, Metrics::Regression { r2: None, .. }));
            assert!(matches!(r.pooled, Metrics::Regression { r2: Some(_), .. }));
            assert_ne!(r.pooled.score(), r.equal_fold.score());
        }
    }
    Ok(())
}

#[test]
fn equal_groups_matches_a_separate_share_column_on_every_objective() -> Result<()> {
    for task in [
        Task::Regression,
        Task::Poisson,
        Task::Quantile,
        Task::Binary,
        Task::Multiclass,
    ] {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        let mut c = recipe(root, task)?;
        if task == Task::Regression {
            c.training.weight_column = Some("w".into());
        }
        // Hold "01" alone and interleave "1" with "山" in the other fold.
        // Leave the constant-target group alone for the R² check.
        let opts = FoldOptions {
            folds: if task == Task::Regression { 3 } else { 2 },
            weight_column: None,
            ..options()
        };
        let auto = opts.run_equal_groups(&c, &root.join("auto"), None)?;
        let w = auto.weighted.as_ref().unwrap();
        assert_eq!(w.column, "id");
        assert!(w.inverse_group_size);
        assert_eq!((w.pooled.weight_sum, w.pooled.positive_rows), (3., 10));
        assert!((w.pooled.effective_rows - 9. / (0.2 + 1. / 3. + 0.5)).abs() < 1e-12);
        if task == Task::Regression {
            assert!(matches!(w.equal_fold, Metrics::Regression { r2: None, .. }));
        }

        let mut source = String::new();
        for line in fs::read_to_string(&c.data.train)?.lines() {
            let share = match line.split_once(',').unwrap().0 {
                "id" => "share",
                "01" => "0.2",
                "1" => "0.3333333333333333",
                "山" => "0.5",
                _ => unreachable!(),
            };
            source.push_str(&format!("{line},{share}\n"));
        }
        c.data.train = root.join("shares.csv");
        fs::write(&c.data.train, source)?;
        let explicit = FoldOptions {
            weight_column: Some("share"),
            ..opts
        }
        .run(&c, &root.join("explicit"), None)?;
        assert_eq!(auto.pooled, explicit.pooled);
        assert_eq!(auto.equal_fold, explicit.equal_fold);
        let other = explicit.weighted.unwrap();
        assert!(!other.inverse_group_size);
        assert_eq!(w.pooled, other.pooled);
        assert_eq!(w.equal_fold, other.equal_fold);
        for (a, b) in auto.folds.iter().zip(explicit.folds) {
            assert_eq!(a.content_sha256, b.content_sha256);
            assert_eq!(a.selection, b.selection);
            assert_eq!(a.weighted, b.weighted);
            assert_eq!(
                a.weighted.as_ref().unwrap().weight_sum,
                a.outer.groups.unwrap() as f64
            );
        }
    }
    Ok(())
}

#[test]
fn equal_group_mode_is_explicit_and_rejects_ambiguous_requests() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let path = root.join("run");
    let mut c = recipe(root, Task::Binary)?;
    c.write_new(&root.join("fixed.yaml"))?;
    let args = [
        "cross-validate",
        "fixed.yaml",
        "--group",
        "id",
        "--folds",
        "2",
        "--equal-groups",
        "--out-of-fold",
        "--run",
        "run",
    ];
    reject(
        root,
        &[&args[..], &["--weight-column", "w"]].concat(),
        "cannot be used",
    )?;
    let err = options().run_equal_groups(&c, &path, None).unwrap_err();
    assert!(err.to_string().contains("weight_column"));
    let opts = FoldOptions {
        weight_column: None,
        ..options()
    };
    let stop = AtomicBool::new(true);
    assert!(opts.run_equal_groups(&c, &path, Some(&stop)).is_err());
    c.schema.task = Task::Ranking;
    c.schema.group = Some("id".into());
    let err = opts.run_equal_groups(&c, &path, None).unwrap_err();
    assert!(err.to_string().contains("eligible query"));
    assert!(!path.exists());
    let r = run(root, &args)?;
    assert_eq!(
        r,
        serde_json::from_slice::<Value>(&fs::read(path.join("report.json"))?)?
    );
    assert_eq!(r["weighted"]["column"], "id");
    assert_eq!(r["weighted"]["inverse_group_size"], true);
    assert_eq!(r["weighted"]["pooled"]["weight_sum"], 3.);
    let file = path.join("out-of-fold.csv");
    let scores = run(
        root,
        &[
            "score-predictions",
            "train.csv",
            "--target",
            "y",
            "--classes",
            "2",
            "--scores",
            "run/out-of-fold.csv",
        ],
    )?;
    assert_eq!(
        r["out_of_fold"]["path"],
        serde_json::json!(Path::new("run").join("out-of-fold.csv"))
    );
    assert_eq!(r["out_of_fold"]["rows"], 10);
    assert_eq!(r["out_of_fold"]["bytes"], fs::metadata(file)?.len());
    assert_eq!(r["out_of_fold"]["sha256"], scores["scores_sha256"]);
    assert_eq!(r["source"]["sha256"], scores["input_sha256"]);
    assert_eq!(scores["accuracy"], r["pooled"]["accuracy"]);
    Ok(())
}

#[test]
fn outer_labels_cannot_choose_their_model_or_profile() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut c = recipe(root, Task::Regression)?;
    c.schema.piecewise_bins.insert("x".into(), 3);
    c.training.weight_column = Some("w".into());
    c.write_new(&root.join("fixed.yaml"))?;
    let args = [
        "cross-validate",
        "fixed.yaml",
        "--group",
        "id",
        "--folds",
        "3",
        "--split-seed",
        "83",
        "--run",
        "a",
    ];
    let first = run(root, &args)?;
    check_peak_ram(&first);
    assert_eq!(
        first,
        serde_json::from_slice::<Value>(&fs::read(root.join("a/report.json"))?)?
    );
    assert!(first.get("weighted").is_none());
    assert!(first.get("out_of_fold").is_none());
    assert!(!root.join("a/out-of-fold.csv").exists());
    reject(root, &args, "new cross-validation directory")?;
    let source = fs::read_to_string(&c.data.train)?;
    fs::write(&c.data.train, source.replace("山,2,0,1", "山,2,1000,1"))?;
    let mut changed = args;
    changed[9] = "b";
    let second = run(root, &[&changed[..], &["--weight-column", "w"]].concat())?;
    assert_eq!(second["weighted"]["pooled"]["weight_sum"], 14.);
    assert!(second["weighted"].get("inverse_group_size").is_none());
    let (a, b) = (&first["folds"][2], &second["folds"][2]);
    assert_ne!(a["outer"]["sha256"], b["outer"]["sha256"]);
    assert_ne!(a["metrics"], b["metrics"]);
    for key in ["train", "best_epoch", "selection", "content_sha256"] {
        assert_eq!(a[key], b[key], "{key}");
    }
    let config = Config::load(&root.join("b/fold-002/fit/config.toml"))?;
    assert_eq!(
        config.data.validation,
        root.join("b/selection.csv").canonicalize()?
    );
    assert_eq!(
        fs::read(config.data.validation)?,
        fs::read(c.data.validation)?
    );
    Ok(())
}

#[test]
fn overlap_invalid_inputs_and_interruption_never_publish_a_summary() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut c = recipe(root, Task::Binary)?;
    let path = root.join("run");
    let fail = |c: &Config, opts: FoldOptions, reason: &str| {
        let err = cross_validate(c, &opts, &path).unwrap_err();
        assert!(format!("{err:#}").contains(reason), "{err:#}");
        assert!(!path.exists());
    };
    let stop = AtomicBool::new(true);
    assert!(options().run(&c, &path, Some(&stop)).is_err());
    assert!(!path.exists());
    fail(
        &c,
        FoldOptions {
            weight_column: Some("id"),
            ..options()
        },
        "separate",
    );
    c.training.weight_column = Some("id".into());
    fail(&c, options(), "separate");
    c.training.weight_column = None;
    for (selection, reason) in [
        ("id,x,y\nother,1,1\n01,3,1", "both source and selection"),
        ("id,x,y\n 01,3,1", "trimmed"),
        ("id,x,y\n,3,1", "nonempty"),
        ("x,y\n3,1", "group column"),
    ] {
        fs::write(&c.data.validation, selection)?;
        fail(&c, options(), reason);
    }
    fs::write(&c.data.validation, "id,x,y\nother,1,0")?;
    let source = fs::read_to_string(&c.data.train)?;
    fs::write(&c.data.train, source.replace("山,2,0,1", "山,2,0,0"))?;
    fail(&c, options(), "positive weight");
    // The first complement is valid. The second omits the only
    // positive group: even the completed first fit must not be pooled.
    fs::write(
        &c.data.train,
        source
            .replace("01,3,1,0", "01,3,0,0")
            .replace("01,7,1,1", "01,7,0,1"),
    )?;
    let err = options().run_with(&c, &path, EXPORT, None).unwrap_err();
    assert!(
        format!("{err:#}").contains("every declared class"),
        "{err:#}"
    );
    assert!(path.join("fold-000/fit/best.safetensors").exists());
    assert!(!path.join("report.json").exists());
    assert!(!path.join("out-of-fold.csv").exists());
    Ok(())
}

#[test]
fn ranking_pools_eligible_queries_across_fold_boundaries() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut c = recipe(root, Task::Ranking)?;
    c.schema.group = Some("id".into());
    c.training.batch_size = 4;
    fs::write(&c.data.validation, "id,x,y\ns,1,0\nz,1,0\nz,2,1")?;
    let mut rows = String::from("id,x,y\n");
    for i in 0..7 {
        rows.push_str(&format!("{i},1,0\n{i},2,{}\n{i},3,{}\n", 1 + i % 5, i % 2));
    }
    fs::write(&c.data.train, &rows)?;
    let opts = FoldOptions {
        folds: 2,
        ..Default::default()
    };
    let path = root.join("run");
    let r = opts.run_with(&c, &path, EXPORT, None)?;
    let file = r.out_of_fold.unwrap();
    let mut csv = RankingCsv::new("id", "y");
    csv.scores = Some(&file.path);
    let evaluated = csv.report(&c.data.train, &[1, 3, 5, 10])?;
    assert_eq!(evaluated.input_sha256, r.source.sha256);
    assert_eq!(evaluated.scores_sha256, Some(file.sha256));
    near(&r.pooled, &evaluated.report.metrics)?;
    let export = FoldExport::open(&path)?;
    assert_eq!(
        export.score_ranking(&c.data.train, "y", &[1, 3, 5, 10])?,
        evaluated
    );
    assert!(export.score_predictions(&c.data.train, "y", None).is_err());
    let args = ["score-folds", "run", "train.csv", "--target", "y"];
    let shorter = run(root, &[&args[..], &["--top-k", "3,1"]].concat())?;
    assert_eq!(
        shorter["at_k"],
        serde_json::json!(&evaluated.report.at_k[..2])
    );
    reject(
        root,
        &[&args[..], &["--weight-column", "w"]].concat(),
        "ranking",
    )?;
    let mut sum = 0.;
    for f in r.folds {
        check_selection(&f)?;
        let Metrics::Ranking {
            groups,
            skipped_zero_gain,
            ndcg_at_10,
            ..
        } = f.metrics
        else {
            panic!()
        };
        assert_eq!(Some(groups), f.outer.groups);
        assert!(matches!(
            f.selection,
            Metrics::Ranking {
                groups: 2,
                skipped_zero_gain: 1,
                ..
            }
        ));
        sum += (groups - skipped_zero_gain) as f64 * ndcg_at_10;
    }
    let Metrics::Ranking {
        groups: 7,
        skipped_zero_gain: 0,
        ndcg_at_10,
        ..
    } = r.pooled
    else {
        panic!()
    };
    assert!((ndcg_at_10 - sum / 7.).abs() < 1e-12);
    // Every outer query trains other folds, so a one-grade source
    // query must be rejected even if zero gain is legal in selection.
    fs::write(&c.data.train, rows.replace("0,2,1", "0,2,0"))?;
    let err = cross_validate(&c, &opts, root.join("flat")).unwrap_err();
    assert!(format!("{err:#}").contains("two relevance levels"));
    fs::write(&c.data.train, format!("{rows}0,4,1\n"))?;
    let err = cross_validate(&c, &opts, root.join("bad")).unwrap_err();
    assert!(err.to_string().contains("sorted"));
    Ok(())
}
