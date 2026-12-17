//! Small exports with no checkpoints or training support. Rebind CSV hashes
//! in selected cases so the alignment checks have to stand on their own.
use super::{Path, Result, fs};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::process::Command;
use tabrivet::{FoldExport, Metrics};

fn hash(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

fn save(run: &Path, report: &Value) -> Result<()> {
    fs::write(run.join("report.json"), serde_json::to_vec(report)?)?;
    Ok(())
}

fn predictions(text: &str) -> Value {
    json!({"path":"old/run/out-of-fold.csv","rows":2,"bytes":text.len(),"sha256":hash(text)})
}

#[test]
fn rescore_a_moved_backtest_and_check_the_unscored_history() -> Result<()> {
    let root = tempfile::tempdir()?;
    let run = root.path();
    let input = run.join("original");
    let file = run.join("out-of-fold.csv");
    let labels =
        "t,y,w,note\r\n1,,,\"first\nrow\"\r\n2,,,b\r\n3,,,c\r\n4,,,d\r\n5,9,0,é\r\n6,6,2,\"a,b\"";
    let csv = "source_row,fold,prediction\n5,0,8\n6,1,9\n";
    let report = json!({
        "source":{"rows":6,"sha256":hash(labels)},
        "out_of_fold":predictions(csv),
        "pooled":{"kind":"regression","rows":2,"rmse":5_f64.sqrt(),"mae":2.,"r2":-1.2222222222222223},
        "options":{"folds":2,"test_rows":1,"selection_rows":1,"gap":0,"max_train_rows":null},
        "folds":[
            {"fold":0,"outer":{"rows":1,"sha256":hash("t,y,w,note\n5,9,0,é\n")},
             "window":{"train":{"start":0,"end":3},"selection":{"start":3,"end":4},"test":{"start":4,"end":5}}},
            {"fold":1,"outer":{"rows":1,"sha256":hash("t,y,w,note\n6,6,2,\"a,b\"\n")},
             "window":{"train":{"start":0,"end":4},"selection":{"start":4,"end":5},"test":{"start":5,"end":6}}}
        ]
    });
    fs::write(&input, labels)?;
    fs::write(&file, csv)?;
    assert!(FoldExport::open(run).is_err());
    save(run, &report)?;
    let export = FoldExport::open(run)?;
    let read = || export.score_predictions(&input, "y", None);
    assert_eq!(export.first_source_row(), 5);
    assert_eq!(read()?.report.metrics.score(), 5_f64.sqrt());
    let weighted = export.score_predictions(&input, "y", Some("w"))?;
    assert_eq!(
        (weighted.report.zero_rows, weighted.report.weight_sum),
        (1, 2.)
    );
    assert!(matches!(
        weighted.report.metrics,
        Metrics::Regression {
            rmse: 3.,
            r2: None,
            ..
        }
    ));
    assert!(export.score_ranking(&input, "y", &[1]).is_err());

    let cli = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_tabrivet"))
            .current_dir(run)
            .args(["score-folds", ".", "original", "--target", "y"])
            .args(args)
            .output()
    };
    let out = cli(&["--weight-column", "w"])?;
    assert!(out.status.success(), "{out:?}");
    let summary: Value = serde_json::from_slice(&out.stdout)?;
    for (k, v) in serde_json::to_value(&weighted)?.as_object().unwrap() {
        assert_eq!(&summary[k], v);
    }
    assert_eq!(summary["first_source_row"], 5);
    assert_eq!(summary["last_source_row"], 6);
    assert_eq!(summary["folds"], 2);
    assert_eq!(summary["target"], "y");
    assert!(!cli(&["--top-k", "5"])?.status.success());
    for bad in [
        labels.replace("first", "other"),
        labels.replace("2,,,b", "2,,b"),
        labels.replace("3,,,c", "3,,,c\""),
        format!("{labels}\n7,6,1,c"),
        labels.split("\r\n6,").next().unwrap().to_owned(),
    ] {
        fs::write(&input, bad)?;
        assert!(read().is_err());
    }
    fs::write(&input, labels)?;
    fs::write(&file, csv.replace("6,1,9", "6,1,8"))?;
    let out = cli(&[])?;
    assert!(!out.status.success() && out.stdout.is_empty());
    assert!(String::from_utf8(out.stderr)?.contains("differs from fold report"));
    for bad in [
        csv.replace("5,0,8", "4,0,8"),
        csv.replace("6,1,9", "5,1,9"),
        csv.replace("5,0,8\n6,1,9", "5,1,8\n6,0,9"),
        csv.replace("5,0,8", "5,0,NaN"),
        csv.replace("source_row", "id"),
        csv.replace("6,1,9\n", ""),
        format!("{csv}7,1,9\n"),
    ] {
        let mut rebound = report.clone();
        rebound["out_of_fold"] = predictions(&bad);
        save(run, &rebound)?;
        fs::write(&file, &bad)?;
        assert!(
            FoldExport::open(run)?
                .score_predictions(&input, "y", Some("w"))
                .is_err(),
            "{bad}"
        );
    }
    for (field, value) in [
        ("/out_of_fold", Value::Null),
        ("/folds/0/window/selection/end", json!(5)),
        ("/options/folds", json!(1025)),
        ("/folds/1/outer/rows", json!(u64::MAX)),
        ("/pooled/rows", json!(1)),
        ("/out_of_fold/rows", json!(0)),
    ] {
        let mut bad = report.clone();
        *bad.pointer_mut(field).unwrap() = value;
        save(run, &bad)?;
        assert!(FoldExport::open(run).is_err(), "{field}");
    }
    Ok(())
}

#[test]
fn grouped_fingerprints_reject_size_preserving_fold_swaps() -> Result<()> {
    let root = tempfile::tempdir()?;
    let run = root.path();
    let input = run.join("labels");
    let file = run.join("out-of-fold.csv");
    let labels = "id,count\na,0\nb,1\n";
    let csv = "source_row,fold,prediction\n1,1,1\n2,0,1\n";
    fs::write(&input, labels)?;
    fs::write(&file, csv)?;
    let mut report = json!({
        "source":{"rows":2,"groups":2,"sha256":hash(labels)},
        "out_of_fold":predictions(csv),
        "group":"id",
        "pooled":{"kind":"poisson","rows":2,"mean_deviance":1.,"rmse":0.5_f64.sqrt(),"mae":0.5},
        "folds":[
            {"fold":0,"outer":{"rows":1,"groups":1,"sha256":hash("id,count\nb,1\n")}},
            {"fold":1,"outer":{"rows":1,"groups":1,"sha256":hash("id,count\na,0\n")}}
        ]
    });
    save(run, &report)?;
    let read = || FoldExport::open(run)?.score_predictions(&input, "count", None);
    assert!(matches!(
        read()?.report.metrics,
        Metrics::Poisson {
            mean_deviance: 1.,
            ..
        }
    ));
    let swapped = "source_row,fold,prediction\n1,0,1\n2,1,1\n";
    fs::write(&file, swapped)?;
    report["out_of_fold"] = predictions(swapped);
    save(run, &report)?;
    let err = read().unwrap_err();
    assert!(err.to_string().contains("held-out rows differ"), "{err}");
    Ok(())
}

#[test]
fn class_must_have_a_maximal_probability_even_when_distinct_logits_round_to_a_tie() -> Result<()> {
    let root = tempfile::tempdir()?;
    let run = root.path();
    let labels = "id,label\na,0\nb,1\n";
    let input = run.join("labels");
    fs::write(&input, labels)?;
    let score = |first: &str| -> Result<_> {
        let csv = format!(
            "source_row,fold,prediction,probability_0,probability_1\n1,0,{first}\n2,1,1,0.25,0.75\n"
        );
        fs::write(run.join("out-of-fold.csv"), &csv)?;
        save(
            run,
            &json!({
                "source":{"rows":2,"groups":2,"sha256":hash(labels)},
                "out_of_fold":predictions(&csv),
                "group":"id",
                "pooled":{"kind":"classification","rows":2,"log_loss":0.49,"accuracy":0.5,"macro_f1":1./3.},
                "folds":[
                    {"fold":0,"outer":{"rows":1,"groups":1,"sha256":hash("id,label\na,0\n")}},
                    {"fold":1,"outer":{"rows":1,"groups":1,"sha256":hash("id,label\nb,1\n")}}
                ]
            }),
        )?;
        FoldExport::open(run)?.score_predictions(&input, "label", None)
    };
    // Positive binary logits near zero can give label 1 and two 0.5s.
    // Rescoring the probabilities themselves breaks this tie in favor of 0.
    assert!(matches!(
        score("1,0.5,0.5")?.report.metrics,
        Metrics::Classification { accuracy: 1., .. }
    ));
    for bad in ["1,0.6,0.4", "2,0.5,0.5", "+0,0.5,0.5", "1,0.5,0.8"] {
        assert!(score(bad).is_err(), "{bad}");
    }
    Ok(())
}
