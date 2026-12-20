use super::*;
use crate::{Schema, Task, data::inspect};
use std::fs;

#[test]
fn labels_follow_origin_even_if_arrivals_cross_both_cutoffs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("labels.csv");
    let audit = LabelAudit::new("placed", "observed", "late");
    let header = "placed,observed,late\n";
    let mut rows = [
        "2026-03-01,2026-04-02,1",
        "2026-01-10,2026-03-01,1",
        "2026-02-01,2026-03-01,1",
        "2026-02-01,2026-02-01,0",
        "2026-01-10,2026-02-01,0",
        "2026-02-28,,",
        "2026-02-01,2026-02-27,1",
    ];
    let scan = |rows: &[&str]| -> Result<LabelReport> {
        fs::write(&path, format!("{header}{}", rows.join("\n")))?;
        audit.report(&path, "2026-02-01", "2026-03-01")
    };
    let report = scan(&rows)?;
    assert_eq!(report.input.rows, 7);
    assert_eq!(report.fit.visible.positive_rate, None);
    assert_eq!(report.fit.excluded.rows, 2);
    assert_eq!(report.fit.excluded.positive_rate, Some(0.5));
    assert_eq!(report.validation.visible.positive_rate, Some(0.5));
    assert_eq!(report.validation.eventual.positive_rate, Some(2. / 3.));
    assert_eq!(report.validation.excluded.positives, 1);
    assert_eq!(report.validation.unobserved, 1);
    assert_eq!(report.test.visible.positives, 1);
    assert_eq!(report.test.excluded.rows, 0);
    rows.reverse();
    let reversed = scan(&rows)?;
    assert_ne!(reversed.input.sha256, report.input.sha256);
    assert_eq!(reversed.fit, report.fit);
    assert_eq!(reversed.validation, report.validation);
    assert_eq!(reversed.test, report.test);
    Ok(())
}

#[test]
fn label_audit_rejects_ambiguous_outcomes_and_clocks() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("labels.csv");
    let mut audit = LabelAudit::new("o", "a", "y");
    for record in [
        "",
        "00,01",
        "00,,1",
        "00,01,",
        "01,00,1",
        "02,03,2",
        "02,02,NaN",
        "00, 0,0",
        "1,12,1",
        ",,",
        "00,001,0",
        "03,\"04\"x,1",
    ] {
        fs::write(&path, format!("o,a,y\n{record}"))?;
        assert!(audit.report(&path, "01", "02").is_err(), "{record}");
    }
    fs::write(&path, "o,a,y\n00,01,0")?;
    for (a, b) in [("01", "01"), ("02", "01"), ("1", "02"), ("01", "0\t")] {
        assert!(audit.report(&path, a, b).is_err());
    }
    for bad in [
        LabelAudit::new("o", "o", "y"),
        LabelAudit::new("o", "a", "z"),
    ] {
        assert!(bad.report(&path, "01", "02").is_err());
    }
    audit.order = TimeOrder::Integer;
    assert!(audit.report(&path, "01", "1").is_err());
    assert!(audit.report(&path, "-1", "9223372036854775808").is_err());
    Ok(())
}

// These ranges come from scikit-learn 1.8.0, independent of the Rust
// implementation. See benchmarks/README.md for the replay recipe.
#[test]
fn sklearn_time_series_split_windows() -> Result<()> {
    #[derive(serde::Deserialize)]
    struct Case {
        n_samples: u64,
        n_splits: Option<usize>,
        test_size: Option<u64>,
        gap: Option<u64>,
        max_train_size: Option<u64>,
        windows: String,
    }
    let mut cases = csv::Reader::from_path("benchmarks/results/sklearn-time-folds.csv")?;
    let mut count = 0;
    for case in cases.deserialize::<Case>() {
        let case = case?;
        let plan = TimeSplit {
            folds: case.n_splits.unwrap_or(TimeSplit::default().folds),
            test_rows: case.test_size,
            gap: case.gap.unwrap_or_default(),
            max_train_rows: case.max_train_size,
            selection_rows: 0,
        };
        let windows = plan.plan(case.n_samples)?;
        count += windows.len();
        let ranges = windows
            .iter()
            .map(|w| format!("{:?}:{:?}", w.train, w.test))
            .collect::<Vec<_>>();
        assert_eq!(ranges.join(" "), case.windows, "{plan:?}");
    }
    assert_eq!(count, 871);
    Ok(())
}

#[test]
fn default_remainder_and_capped_history_do_not_change_evaluation() -> Result<()> {
    let mut options = TimeSplit::default();
    let plain = options.plan(20)?;
    assert_eq!(plain[0].train, 0..5);
    assert_eq!(plain[4].test, 17..20);
    options.selection_rows = 2;
    options.gap = 1;
    options.max_train_rows = Some(3);
    let mut next = 5;
    for (i, w) in options.plan(20)?.iter().enumerate() {
        assert_eq!(w.test, plain[i].test);
        assert_eq!(w.test.start, next);
        next = w.test.end;
        let selection = w.selection.clone().unwrap();
        assert_eq!(w.train.end + 1, selection.start);
        assert_eq!(selection.end + 1, w.test.start);
        assert_eq!(selection.end - selection.start, 2);
        assert_eq!(w.train.end - w.train.start, if i == 0 { 1 } else { 3 });
    }
    assert_eq!(next, 20);
    Ok(())
}

#[test]
fn range_limits_fail_before_partitioning_or_overflow() -> Result<()> {
    let defaults = TimeSplit::default();
    for options in [
        TimeSplit {
            folds: 1,
            ..defaults
        },
        TimeSplit {
            folds: 1025,
            ..defaults
        },
        TimeSplit {
            test_rows: Some(0),
            ..defaults
        },
        TimeSplit {
            test_rows: Some(1 << 63),
            ..defaults
        },
        TimeSplit {
            max_train_rows: Some(0),
            ..defaults
        },
        TimeSplit {
            gap: u64::MAX,
            ..defaults
        },
        TimeSplit {
            selection_rows: u64::MAX,
            ..defaults
        },
    ] {
        assert!(options.plan(u64::MAX).is_err());
    }
    assert!(defaults.plan(5).is_err());
    let options = TimeSplit {
        folds: 2,
        test_rows: Some(1),
        selection_rows: 1,
        gap: 4,
        ..defaults
    };
    assert!(options.plan(11).is_err());
    assert_eq!(options.plan(12)?[0].train, 0..1);
    assert_eq!(options.plan(u64::MAX)?[1].test.end, u64::MAX);
    Ok(())
}

fn axis() -> TimeAxis {
    let mut axis = TimeAxis::new("t").with_origin("o");
    axis.order = TimeOrder::Integer;
    axis
}

fn options() -> TimeSplit {
    TimeSplit {
        folds: 2,
        test_rows: Some(1),
        selection_rows: 1,
        ..Default::default()
    }
}

#[test]
fn compare_origins_at_both_edges_even_for_a_single_selection_row() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("clock.csv");
    let check = |text| -> Result<_> {
        fs::write(&input, text)?;
        CsvTimeFolds::from_csv(&input, axis(), options())
    };
    check("t,o\n-1,-8\n2,-1\n10,2\n1000,10\n")?;
    for (text, msg) in [
        ("t,o\n1,0\n2,0\n3,2\n4,3", "first selection origin"),
        ("t,o\n1,0\n2,1\n3,1\n4,3", "first test origin"),
        ("t,o\n1,0\n2,1\n3,2\n4,2", "fold 1"),
        ("t,o\n1,0\n2,1\n3,0\n4,3", "backwards"),
        ("t,o\n1,0\n2,1\n3,4\n4,4", "later than target"),
        ("t,o\n1,0\n2,1\n02,2\n4,3", "strictly increase"),
        ("t,o\n1,0\n2,1\n10,2\n4,3", "strictly increase"),
        ("t,o\n1,0\n2,1\n3.5,2\n4,3", "integer time"),
    ] {
        let err = check(text).unwrap_err();
        assert!(format!("{err:#}").contains(msg), "{err:#}");
    }
    // A large gap leaves several boundary checks pending at the same time.
    fs::write(
        &input,
        "t,o\n1,-2\n2,-1\n3,0\n4,1\n5,2\n6,3\n7,4\n8,5\n9,6\n10,7",
    )?;
    CsvTimeFolds::from_csv(
        &input,
        axis(),
        TimeSplit {
            gap: 2,
            ..options()
        },
    )?;
    assert!(
        CsvTimeFolds::from_csv(
            &input,
            axis(),
            TimeSplit {
                gap: 1,
                ..options()
            }
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn two_way_raw_csv_checks_all_rows_and_preserves_decoded_fields() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let file = tmp.path().join("data.csv");
    let dir = tmp.path().join("out");
    let options = TimeSplit {
        max_train_rows: Some(1),
        selection_rows: 0,
        gap: 1,
        ..options()
    };
    let read = || CsvTimeFolds::from_csv(&file, TimeAxis::new("t"), options);
    let source = " t ,value\r\n01,old\r\n02,\"one,\ntwo\"\r\n03,gap\r\n04, 4 \r\n05,future\r\n";
    fs::write(&file, source)?;
    let plan = read()?;
    assert!(plan.write(2, &dir).is_err());
    fs::write(&file, source.replace("future", "modified"))?;
    assert!(plan.write(0, &dir).is_err());
    assert!(!dir.exists());
    fs::write(&file, source)?;
    plan.write(0, &dir)?;
    assert_eq!(
        fs::read_to_string(dir.join("train.csv"))?,
        " t ,value\n02,\"one,\ntwo\"\n"
    );
    assert_eq!(
        fs::read_to_string(dir.join("test.csv"))?,
        " t ,value\n04, 4 \n"
    );
    assert!(!dir.join("validation.csv").exists());
    assert!(!dir.join("config.yaml").exists());
    assert!(plan.write(0, &dir).is_err());
    for bad in ["00", "02", " 03", "", "3", "β3", "03,extra", "03\""] {
        fs::write(&file, source.replace("03,gap", &format!("{bad},gap")))?;
        assert!(read().is_err(), "accepted {bad:?}");
    }
    Ok(())
}

#[test]
fn recipe_only_fits_the_past_and_requires_disjoint_clock_columns() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("rows.csv");
    fs::write(
        &input,
        "t,o,x,y\n1,0,1,0\n2,1,3,1\n3,2,100,2\n4,3,200,?\n5,4,300,?\n",
    )?;
    let mut config = Config::new(
        Schema::new(Task::Regression, "y", vec!["x".into()]),
        &input,
        "unopened.csv",
    );
    let plan = CsvTimeFolds::from_config(&config, axis(), options())?;
    let output = tmp.path().join("first");
    plan.write(0, &output)?;
    let recipe = Config::load(&output.join("config.yaml"))?;
    let report = inspect(&recipe)?;
    assert_eq!(report.inputs.train.rows, 2);
    assert_eq!(report.inputs.validation.rows, 1);
    assert_eq!(report.profile.columns[0].mean, 2.);
    assert_eq!(
        fs::read_to_string(output.join("test.csv"))?,
        "t,o,x,y\n4,3,200,?\n"
    );
    let bad = tmp.path().join("bad");
    assert!(plan.write(1, &bad).is_err());
    assert!(!bad.exists());
    assert!(CsvTimeFolds::from_config(&config, axis(), TimeSplit::default()).is_err());
    for name in ["x", "y", "t", "missing"] {
        assert!(
            CsvTimeFolds::from_config(&config, TimeAxis::new("t").with_origin(name), options())
                .is_err()
        );
    }
    config.training.weight_column = Some("o".into());
    assert!(CsvTimeFolds::from_config(&config, axis(), options()).is_err());
    let ranking = Config::load("examples/cars/ranking.yaml".as_ref())?;
    assert!(CsvTimeFolds::from_config(&ranking, axis(), options()).is_err());
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn backtest_snapshot_matches_single_splits_across_multiline_and_buffer_boundaries() -> Result<()> {
    use sha2::{Digest, Sha256};
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let file = root.join("history.csv");
    let mut input = String::from(" t ,x,y,note\r\n");
    for i in 0..30 {
        let note = if i == 20 {
            "x".repeat(150_000)
        } else {
            String::new()
        };
        input.push_str(&format!("{i:02}, {i} ,{i},\"{note}a,\"\"b\"\"\nc\"\r\n"));
    }
    fs::write(&file, input.trim_end())?;
    let recipe = Config::new(
        Schema::new(Task::Regression, "y", vec!["x".into()]),
        file,
        "unused.csv",
    );
    // At gap zero many boundaries coincide. At four, even the gaps
    // are wider than a test window, with several overlapping histories.
    for (gap, cap) in [(0, None), (4, Some(5))] {
        let options = TimeSplit {
            folds: 4,
            test_rows: Some(3),
            gap,
            selection_rows: 3,
            max_train_rows: cap,
        };
        let plan = CsvTimeFolds::from_config(&recipe, TimeAxis::new("t"), options)?;
        let mut snapshot = plan.snapshot(root, None, || Ok(()))?;
        for i in (0..4).rev() {
            let expected = root.join(format!("single-{gap}-{i}"));
            let actual = root.join(format!("backtest-{gap}-{i}"));
            plan.write(i, &expected)?;
            let inputs = snapshot.write(i, &actual, || Ok(()))?;
            for (name, dataset) in ["train.csv", "validation.csv", "test.csv"]
                .into_iter()
                .zip(inputs)
            {
                let bytes = fs::read(expected.join(name))?;
                assert_eq!(bytes, fs::read(actual.join(name))?);
                assert_eq!(dataset.sha256, hex::encode(Sha256::digest(bytes)));
            }
        }
    }
    Ok(())
}
