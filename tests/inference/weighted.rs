use super::*;
use serde_json::Value;
use std::process::Command;
use tabrivet::Metrics;

fn near(a: &Metrics, b: &Metrics) -> Result<()> {
    let (a, b) = (serde_json::to_value(a)?, serde_json::to_value(b)?);
    assert_eq!(a["kind"], b["kind"]);
    for (field, x) in a.as_object().unwrap() {
        if field != "rows" && field != "kind" {
            assert!(
                (x.as_f64().unwrap() - b[field].as_f64().unwrap()).abs() < 1e-12,
                "{a} vs {b}"
            );
        }
    }
    Ok(())
}

#[test]
fn weighted_matches_replication_across_empty_batches_and_partial_tails() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let model = dir.path().join("model");
    let input = dir.path().join("test.csv");
    let copies = dir.path().join("copies.csv");
    fs::write(
        &input,
        "w,x,y,unit\n0,1,1,1\n0,2,0,1\n1,3,0,1\n3,4,1,1\n2,5,1,1",
    )?;
    fs::write(&copies, "x,y\n3,0\n4,1\n4,1\n4,1\n5,1\n5,1\n")?;
    for (task, logits) in [
        ("regression", &[2.][..]),
        ("poisson", &[0.25]),
        ("quantile", &[0.25]),
        ("binary", &[100.]),
        ("multiclass", &[0.5, 0.5, -2.]),
    ] {
        ensemble::constant(&model, task, logits)?;
        let p = Predictor::load(&model, Backend::Cpu)?;
        let replicated = p.evaluate(&copies, 3)?;
        let unweighted = p.evaluate(&input, 2)?;
        for size in [1, 2, 4, 5, 10] {
            let report = p.evaluate_weighted(&input, "w", size)?;
            assert_eq!(
                (
                    report.metrics.rows(),
                    report.positive_rows,
                    report.zero_rows
                ),
                (5, 3, 2)
            );
            near(&report.metrics, &replicated)?;
            near(
                &p.evaluate_weighted(&input, "unit", size)?.metrics,
                &unweighted,
            )?;
        }
        for name in ["x", "y", " w ", "", "absent"] {
            assert!(p.evaluate_weighted(&input, name, 2).is_err());
        }
        assert!(p.evaluate_weighted(&input, "w", 0).is_err());
    }
    ensemble::constant(&model, "ranking", &[1.])?;
    let p = Predictor::load(&model, Backend::Cpu)?;
    let err = p.evaluate_weighted(&input, "w", 2).unwrap_err();
    assert!(err.to_string().contains("ranking"));
    Ok(())
}

#[test]
fn cli_scores_groups_from_labels_instead_of_a_weight_column() -> Result<()> {
    let score = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_tabrivet"))
            .args([
                "score-predictions",
                "examples/stops/train.csv",
                "--target",
                "minutes",
                "--prediction",
                "forecast",
                "--equal-groups",
                "stop",
            ])
            .args(extra)
            .output()
    };
    let out = score(&[])?;
    assert!(out.status.success(), "{out:?}");
    let r: Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(r["rows"], 9);
    assert_eq!(r["group_column"], "stop");
    assert_eq!(r["groups"], 2);
    assert_eq!(r["weight_sum"], 2.);
    assert_eq!(r["rmse"], 5.);
    assert_eq!(score(&["--weight-column", "share"])?.status.code(), Some(2));
    Ok(())
}

#[test]
fn cli_weights_require_an_explicit_compatible_mode_and_match_exports() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let model = dir.path().join("model");
    ensemble::constant(&model, "regression", &[8.])?; // restore -17 + 3 × 8 = 7
    let file = dir.path().join("input");
    let cli = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_tabrivet"))
            .current_dir(dir.path())
            .args(args)
            .output()
    };
    let eval = ["evaluate", "model", "input", "--weight-column", "w"];
    let score = [
        "score-predictions",
        "input",
        "--target",
        "y",
        "--weight-column",
        "w",
    ];
    fs::write(
        &file,
        "x,y,w,p,probability_0,probability_1\n1,0,1,7,0.5,0.5\n2,1,3,7,0.1,0.9",
    )?;
    for extra in [
        &["--detailed"][..],
        &["--calibration", "x"],
        &["--review-percent", "1"],
        &["--threshold", "x"],
        &["--group-by", "x"],
        &["--top-k", "1"],
        &["--temperature", "x"],
    ] {
        let output = cli(&[eval.as_slice(), extra].concat())?;
        assert_eq!(output.status.code(), Some(2), "{extra:?}: {output:?}");
    }
    let read = |args: &[&str]| -> Result<Value> {
        let out = cli(args)?;
        assert!(out.status.success(), "{out:?}");
        Ok(serde_json::from_slice(&out.stdout)?)
    };
    let direct = read(&eval)?;
    let exported = read(&[score.as_slice(), &["--prediction", "p"]].concat())?;
    assert_eq!(direct["mae"], 6.25);
    for key in [
        "weight_column",
        "weight_sum",
        "rows",
        "rmse",
        "mae",
        "r2",
        "effective_rows",
    ] {
        assert_eq!(direct[key], exported[key], "{key}");
    }
    for extra in [
        ["--classes", "2"],
        ["--probabilities", "probability_0,probability_1"],
    ] {
        let r = read(&[score.as_slice(), &extra].concat())?;
        assert_eq!(r["accuracy"], 1.);
    }
    for extra in [
        &[][..],
        &["--prediction", "p", "--classes", "2"],
        &["--poisson", "--classes", "2"],
        &["--quantile", "0.5", "--probabilities", "a,b"],
        &["--quantile", "0.5", "--poisson", "--prediction", "p"],
        &["--prediction", "p", "--row-id", "x"],
    ] {
        assert_eq!(
            cli(&[score.as_slice(), extra].concat())?.status.code(),
            Some(2),
            "{extra:?}"
        );
    }
    for bad in ["1,0,1e-400,7", "1,0,-0.5,7", "x,0,0,7", "0,1,0,7\""] {
        fs::write(&file, format!("x,y,w,p\n1,0,1,7\n{bad}"))?;
        let result = cli(&eval)?;
        assert!(!result.status.success() && result.stdout.is_empty());
    }
    Ok(())
}
