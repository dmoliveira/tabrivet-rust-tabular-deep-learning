use super::*;
use sha2::{Digest, Sha256};
use std::fs;

fn close(x: f64, y: f64) {
    assert!((x - y).abs() <= 1e-12 * y.abs().max(1.), "{x} vs {y}");
}

#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_equal_class_accuracy_matches_weighted_scores() -> Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "EqualGroups.lean"])
        .output()?;
    ensure!(
        out.status.success(),
        "Lean failed\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::str::from_utf8(&out.stdout)?;
    let mut lines = text.lines();
    for a in 1..=6 {
        for b in 1..=6 {
            for x in 0..=a {
                for y in 0..=b {
                    let line = lines.next().expect("missing rational accuracy");
                    let row = line
                        .split_ascii_whitespace()
                        .map(str::parse::<usize>)
                        .collect::<Result<Vec<_>, _>>()?;
                    assert_eq!(&row[..4], &[a, b, x, y]);
                    let mut scores = WeightedScores::classification(2)?;
                    for (label, (size, hits)) in [(a, x), (b, y)].into_iter().enumerate() {
                        for i in 0..size {
                            let z = if (i < hits) == (label == 1) { 1. } else { -1. };
                            scores.push_logits(label, &[z], 1. / size as f64)?;
                        }
                    }
                    let Metrics::Classification { accuracy, .. } = scores.finish()?.metrics else {
                        panic!()
                    };
                    close(accuracy, row[4] as f64 / row[5] as f64);
                }
            }
        }
    }
    assert!(lines.next().is_none());
    Ok(())
}

#[test]
fn scales_offsets_and_omitted_rehearsals() -> Result<()> {
    for scale in [1e-6, 0.125, 1., 250_000.] {
        for offset in [0., 1e15] {
            let mut scores = WeightedScores::regression();
            scores.push(f64::MAX, f64::MIN, 0.)?;
            scores.push(offset + 3., offset + 8., scale)?;
            scores.push(offset + 9., offset + 8., 3. * scale)?;
            let report = scores.finish()?;
            assert_eq!((report.positive_rows, report.zero_rows), (2, 1));
            close(report.weight_sum, 4. * scale);
            close(report.effective_rows, 1.6);
            let Metrics::Regression {
                rows,
                rmse,
                mae,
                r2,
            } = report.metrics
            else {
                panic!()
            };
            assert_eq!(rows, 3);
            close(rmse, 7_f64.sqrt());
            close(mae, 2.);
            close(r2.unwrap(), 1. - 28. / 27.);
        }
    }
    for scale in [1e-200, 1e200] {
        let mut s = WeightedScores::regression();
        s.push(-scale, 0., 1.)?;
        s.push(scale, 0., 1.)?;
        let Metrics::Regression { rmse, r2, .. } = s.finish()?.metrics else {
            panic!()
        };
        close(rmse / scale, 1.);
        close(r2.unwrap(), 0.);
    }
    Ok(())
}

#[test]
fn invalid_rows_do_not_change_the_stream_or_lock_its_type() -> Result<()> {
    let mut s = WeightedScores::regression();
    s.push(0., 1., 0.)?;
    assert!(s.finish().is_err());
    let mut s = WeightedScores::regression();
    for w in [-1., 1e-7, 1e6 + 1., f64::NAN, f64::INFINITY] {
        assert!(s.push(0., 1., w).is_err());
    }
    assert!(s.push(f64::INFINITY, 1., 0.).is_err());
    assert!(s.push(1., f64::NAN, 0.).is_err());
    assert!(s.push(f64::MIN, f64::MAX, 1.).is_err());
    assert!(s.push_logits(0, &[0.], 1.).is_err());
    s.push(1., 0., 1e-6)?;
    assert!(s.push(0., f64::MAX, 2.).is_err());
    s.push(1., 0., 1e6)?;
    s.push(2., 2., 0.)?;
    let r = s.finish()?;
    assert_eq!(
        (r.positive_rows, r.zero_rows, r.min_positive, r.max_weight),
        (2, 1, 1e-6, 1e6)
    );
    assert!(matches!(
        r.metrics,
        Metrics::Regression {
            rows: 3,
            r2: None,
            rmse: 1.,
            ..
        }
    ));

    let mut s = WeightedScores::classification(2)?;
    assert!(s.push(0., 0., 1.).is_err());
    assert!(s.push_logits(2, &[0.], 1.).is_err());
    assert!(s.push_logits(0, &[0., 0.], 1.).is_err());
    assert!(s.push_logits(1, &[f32::NAN], 0.).is_err());
    for p in [&[1.][..], &[1., 0.1], &[1., -1e-9], &[f64::NAN, 1.]] {
        assert!(s.push_probabilities(0, p, 0.).is_err());
    }
    s.push_probabilities(1, &[0.5, 0.5 + f64::EPSILON], 0.125)?;
    assert!(s.push_logits(1, &[0.], 0.).is_err());
    s.push_probabilities(0, &[0.5, 0.5], 0.125)?;
    let report = s.finish()?;
    assert!(matches!(
        report.metrics,
        Metrics::Classification {
            rows: 2,
            accuracy: 1.,
            macro_f1: 1.,
            ..
        }
    ));
    Ok(())
}

#[test]
fn weighted_class_counts_include_absent_classes_and_use_fractional_mass() -> Result<()> {
    let mut s = WeightedScores::classification(3)?;
    s.push_logits(0, &[2., 2., 1.], 0.125)?;
    s.push_logits(1, &[1., 0., 0.], 0.25)?;
    s.push_logits(1, &[1., 2., 0.], 0.125)?;
    s.push_logits(2, &[1., 2., 0.], 0.)?;
    let Metrics::Classification {
        macro_f1, accuracy, ..
    } = s.finish()?.metrics
    else {
        panic!()
    };
    close(accuracy, 0.5);
    close(macro_f1, (0.5 + 0.5 + 0.) / 3.);

    let mut logits = WeightedScores::classification(2)?;
    logits.push_logits(0, &[1000.], 1.)?;
    assert_eq!(logits.finish()?.metrics.score(), 1000.);
    let mut probabilities = WeightedScores::classification(2)?;
    probabilities.push_probabilities(0, &[0., 1.], 1.)?;
    close(probabilities.finish()?.metrics.score(), -1e-15_f64.ln());
    Ok(())
}

#[test]
fn count_and_quantile_boundaries_use_one_denominator() -> Result<()> {
    let mut s = WeightedScores::poisson();
    for (y, rate) in [(-1., 1.), (0.5, 1.), (16_777_217., 1.), (0., 0.), (1., -1.)] {
        assert!(s.push(y, rate, 0.).is_err());
    }
    s.push(0., 2., 3.)?;
    s.push(4., 4., 1.)?;
    let Metrics::Poisson {
        mean_deviance,
        rmse,
        mae,
        ..
    } = s.finish()?.metrics
    else {
        panic!()
    };
    close(mean_deviance, 3.);
    close(rmse, 3_f64.sqrt());
    close(mae, 1.5);
    let mut s = WeightedScores::poisson();
    s.push(32., f64::from_bits(1), 1.)?;
    assert!(s.finish()?.metrics.score().is_finite());
    for q in [0., 1., f64::NAN] {
        assert!(WeightedScores::quantile(q).is_err());
    }
    let mut s = WeightedScores::quantile(0.9)?;
    s.push(1., 2., 1.)?;
    s.push(3., 2., 2.)?;
    s.push(2., 2., 1.)?;
    let Metrics::Quantile {
        pinball, coverage, ..
    } = s.finish()?.metrics
    else {
        panic!()
    };
    close(pinball, 1.9 / 4.);
    close(coverage, 0.5);
    Ok(())
}

#[test]
fn strict_exports_consume_the_same_rows_and_exact_ids() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.csv");
    let scores = dir.path().join("scores.csv");
    let a = "id,y,w,p0,p1\r\n\"01,x\",1,3,0.2,0.8\r\n2,0,1,0.1,0.9";
    let b = "p1,id,p0\n0.8,\"01,x\",0.2\n0.9,2,0.1\n";
    fs::write(&input, a)?;
    fs::write(&scores, b)?;
    let mut csv = PredictionCsv::new("y", PredictionColumns::Probabilities(&["p0", "p1"]));
    assert_eq!(csv.report(&input)?.report.weight_sum, 2.);
    csv.weight_column = Some("w");
    let combined = csv.report(&input)?;
    assert_eq!(combined.input_sha256, hex::encode(Sha256::digest(a)));
    assert!(matches!(
        combined.report.metrics,
        Metrics::Classification { accuracy: 0.75, .. }
    ));
    csv.row_id = Some("id");
    assert!(csv.report(&input).is_err());
    csv.scores = Some(&scores);
    let separate = csv.report(&input)?;
    assert_eq!(separate.report, combined.report);
    assert_eq!(separate.scores_sha256, Some(hex::encode(Sha256::digest(b))));
    for bad in [
        "id,p0,p1\n\"01,x\",0.2,0.8",
        "id,p0,p1\n2,0.1,0.9\n\"01,x\",0.2,0.8",
        "id,p0,p1\n\"01,x\",0.2,0.8\n2 ,0.1,0.9",
        "id,p0,p1\n\"01,x\",0.2,0.8\n2,0.1,0.9\n3,0,1",
    ] {
        fs::write(&scores, bad)?;
        assert!(csv.report(&input).is_err());
    }
    Ok(())
}

#[test]
fn interleaved_groups_pool_losses_before_rmse_and_keep_exact_ids() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.csv");
    let text = "g,y,p,w\n01,1,0,0.5\n1,7,0,1\n01,3,0,0.5\n";
    fs::write(&input, text)?;
    let mut csv = PredictionCsv::new("y", PredictionColumns::Regression("p"));
    let result = csv.report_equal_groups(&input, "g")?;
    assert_eq!(result.group_column, "g");
    assert_eq!(result.groups, 2);
    assert_eq!(result.input_sha256, hex::encode(Sha256::digest(text)));
    assert_eq!(result.scores_sha256, None);
    let Metrics::Regression { rmse, mae, .. } = result.report.metrics else {
        panic!()
    };
    close(rmse, 27_f64.sqrt());
    close(mae, 4.5);
    for bad in ["y", "p", "missing"] {
        assert!(csv.report_equal_groups(&input, bad).is_err());
    }
    csv.weight_column = Some("w");
    assert_eq!(csv.report(&input)?.report, result.report);
    assert!(csv.report_equal_groups(&input, "g").is_err());
    csv.weight_column = None;
    fs::write(&input, "g,y,p\none,0,2\none,2,2")?;
    let single = csv.report_equal_groups(&input, "g")?;
    assert_eq!(single.groups, 1);
    assert_eq!(single.report.weight_sum, 1.);
    assert_eq!(single.report.metrics, csv.report(&input)?.report.metrics);
    for invalid in ["", " one", "one ", "a\tb"] {
        fs::write(&input, format!("g,y,p\none,0,2\n{invalid},2,2"))?;
        assert!(csv.report_equal_groups(&input, "g").is_err());
    }
    Ok(())
}

#[test]
fn equal_group_classification_checks_alignment_and_weights_confusion_counts() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.csv");
    let scores = dir.path().join("scores.csv");
    fs::write(&input, "id,g,y\n1,\"a,b\",0\n2,c,1\n3,\"a,b\",0")?;
    let text = "id,p0,p1\n1,1,0\n2,1,0\n3,1,0";
    fs::write(&scores, text)?;
    let mut csv = PredictionCsv::new("y", PredictionColumns::Probabilities(&["p0", "p1"]));
    csv.row_id = Some("id");
    csv.scores = Some(&scores);
    let result = csv.report_equal_groups(&input, "g")?;
    assert_eq!(
        result.scores_sha256,
        Some(hex::encode(Sha256::digest(text)))
    );
    let Metrics::Classification {
        accuracy, macro_f1, ..
    } = result.report.metrics
    else {
        panic!()
    };
    close(accuracy, 0.5);
    close(macro_f1, 1. / 3.);
    assert!(csv.report_equal_groups(&input, "id").is_err());
    fs::write(&scores, "id,p0,p1\n1,1,0\n3,1,0\n2,1,0")?;
    assert!(csv.report_equal_groups(&input, "g").is_err());
    Ok(())
}

#[test]
fn csv_rejects_invalid_or_overlapping_columns_even_at_zero_weight() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.csv");
    let mut csv = PredictionCsv::new("y", PredictionColumns::Regression("p"));
    csv.weight_column = Some("w");
    for bad in [
        "1,1e-400,2,x",
        "1,-1,2,x",
        "1,0,NaN,x",
        "1,0,1,x\"x",
        "0,1,2",
        "inf,0,2,x",
    ] {
        fs::write(&input, format!("y,w,p,other\n0,1,0,x\n{bad}"))?;
        assert!(csv.report(&input).is_err(), "{bad}");
    }
    fs::write(&input, "y,w,p,other\n0,1,0.5,0.5\n1,0e3,1,0\n")?;
    assert_eq!(csv.report(&input)?.report.zero_rows, 1);
    for mapping in [
        PredictionColumns::Regression("y"),
        PredictionColumns::Regression("w"),
        PredictionColumns::Probabilities(&["p", "p"]),
        PredictionColumns::Probabilities(&["p"]),
    ] {
        csv.prediction = mapping;
        assert!(csv.report(&input).is_err());
    }
    Ok(())
}
