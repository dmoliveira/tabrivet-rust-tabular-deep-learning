use super::*;
use tabrivet::GroupedClassificationScores;

#[test]
fn singleton_ranks_by_logits_but_scores_decoded_probabilities() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let model = dir.path().join("single");
    let csv = dir.path().join("labels.csv");
    let tiny = f32::MIN_POSITIVE;
    for (task, logits) in [
        ("binary", vec![tiny]),
        ("multiclass", vec![0., 2. * tiny, tiny]),
    ] {
        constant(&model, task, &logits)?;
        let (labels, probabilities, hits) = if task == "binary" {
            ("0,1,a\n0,0,b\n0,1,a\n", vec![0.5; 2], vec![2, 3])
        } else {
            // Each probability rounds to 1/3. The true order is 1, 2, 0.
            (
                "0,1,a\n0,0,b\n0,2,a\n0,2,a\n",
                vec![1. / 3.; 3],
                vec![1, 3, 4],
            )
        };
        fs::write(&csv, format!("x,y,site\n{labels}"))?;
        for models in [Ensemble::load(&[&model])?, Ensemble::stream(&[&model])?] {
            let row = Row::new(&[Some(0.)], &[]);
            let expected = if task == "binary" {
                vec![1, 0]
            } else {
                vec![1, 2, 0]
            };
            for k in 1..=expected.len() {
                let list = models.top_classes(row, k)?;
                assert_eq!(
                    list.iter().map(|s| s.class).collect::<Vec<_>>(),
                    expected[..k]
                );
                assert!(list.iter().all(|s| s.probability == probabilities[0]));
                if models.resident_members().is_some() {
                    assert_eq!(models.class_session(k)?.top_classes(row)?, list);
                }
            }
            let class = Prediction::Classification {
                prediction: 1,
                probabilities: probabilities.clone(),
            };
            assert_eq!(models.predict_batch(&[[Some(0.)]])?, [class]);
            let report = models.classification_report(&csv, 2)?;
            assert_eq!(report.metrics, models.evaluate(&csv, 2)?);
            assert_eq!(
                report,
                models
                    .grouped_classification_report(&csv, "site", 1, &[])?
                    .overall
            );
            assert_eq!(report.per_class[1].predicted, report.metrics.rows());
            assert_eq!(
                report
                    .top_k_accuracy
                    .iter()
                    .map(|k| k.hits)
                    .collect::<Vec<_>>(),
                hits
            );
        }
    }
    constant(&model, "binary", &[tiny])?;
    fs::write(&csv, "x,y\n0,1\n")?;
    let output = dir.path().join("tiny.csv");
    Ensemble::load(&[&model])?.predict_csv(&csv, &output, 1)?;
    assert_eq!(
        fs::read_to_string(output)?.lines().nth(1),
        Some("1,0.5,0.5")
    );
    constant(&model, "binary", &[-1000.])?;
    let mean = Ensemble::load(&[&model])?;
    assert_eq!(
        mean.classification_report(&csv, 1)?.metrics.score(),
        -1e-15_f64.ln()
    );
    Ok(())
}

#[test]
fn winner_can_be_absent_from_every_members_top_one() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let paths = ["a", "b"].map(|name| p.join(name));
    // Each member assigns about 47% to class 2. Splitting the other
    // probability between two different winners puts class 2 first.
    constant(&paths[0], "multiclass", &[0., -1000., -0.125])?;
    constant(&paths[1], "multiclass", &[-1000., 0., -0.125])?;
    let row = Row::new(&[None], &[]);
    let csv = p.join("unlabeled.csv");
    fs::write(&csv, "x\nNA\n1\n2\n")?;
    let resident = Ensemble::load(&paths)?;
    let [a, b] = resident.resident_members().unwrap() else {
        unreachable!()
    };
    assert_eq!(a.top_classes(row, 1)?[0].class, 0);
    assert_eq!(b.top_classes(row, 1)?[0].class, 1);
    let Prediction::Classification { probabilities, .. } =
        resident.predict_mixed_batch(&[row])?.remove(0)
    else {
        unreachable!()
    };
    assert_eq!(probabilities[0], probabilities[1]);
    assert!((0.46..0.48).contains(&probabilities[2]));
    let expected = [2, 0, 1].map(|class| tabrivet::ClassScore {
        class,
        probability: probabilities[class],
    });
    let dense = a.transform_batch(&[row])?;
    let csr = a.transform_sparse(&[row], 128)?;
    for k in 1..=3 {
        assert_eq!(resident.class_session(k)?.top_classes(row)?, &expected[..k]);
    }
    let streamed = Ensemble::stream(&paths)?;
    for (i, models) in [&resident, &streamed].into_iter().enumerate() {
        for k in 1..=3 {
            assert_eq!(models.top_classes(row, k)?, expected[..k]);
            assert_eq!(models.top_classes_transformed(&dense, k)?[0], expected[..k]);
            assert_eq!(models.top_classes_sparse(&csr, k)?[0], expected[..k]);
        }
        let out = p.join(format!("top-{i}.csv"));
        assert_eq!(models.top_classes_csv(&csv, &out, 2, 2)?, 3);
        let mut reader = csv::Reader::from_path(&out)?;
        assert_eq!(
            reader.headers()?.iter().collect::<Vec<_>>(),
            [
                "class_rank_1",
                "probability_rank_1",
                "class_rank_2",
                "probability_rank_2"
            ]
        );
        let pairs = reader
            .deserialize::<(usize, f64, usize, f64)>()
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(pairs, [(2, probabilities[2], 0, probabilities[0]); 3]);
        assert!(models.top_classes_csv(&csv, &out, 1, 1).is_err());
        for k in [0, 4, usize::MAX] {
            assert!(models.top_classes(row, k).is_err());
            assert!(models.top_classes_transformed(&dense, k).is_err());
            assert!(models.top_classes_sparse(&csr, k).is_err());
            assert!(
                models
                    .top_classes_csv(&csv, &p.join("bad.csv"), 1, k)
                    .is_err()
            );
        }
        assert!(!p.join("bad.csv").exists());
    }
    constant(&paths[1], "regression", &[0.])?;
    let regression = Ensemble::load(&paths[1..])?;
    assert!(regression.class_session(1).is_err());
    assert!(regression.top_classes(row, 1).is_err());
    for err in [
        streamed.top_classes(row, 1).unwrap_err(),
        streamed.top_classes_transformed(&dense, 1).unwrap_err(),
        streamed.top_classes_sparse(&csr, 1).unwrap_err(),
        streamed
            .top_classes_csv(&csv, &p.join("stale.csv"), 2, 1)
            .unwrap_err(),
    ] {
        assert!(err.to_string().contains("member 2: content changed"));
    }
    assert!(!p.join("stale.csv").exists());
    assert_eq!(resident.top_classes(row, 1)?, expected[..1]);
    Ok(())
}

#[test]
fn mixed_shortlists_match_each_full_route_with_missing_and_hashed_values() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let paths = ["a", "b", "c"].map(|name| dir.path().join(name));
    let mut header = piecewise::mixed();
    header["profile"]["schema"]["task"] = json!("binary");
    for (path, factor) in paths.iter().zip([1., -0.25, 0.5]) {
        let weights = (1..=24).map(|i| i as f32 * factor / 32.).collect();
        write_fixture(path, &header.to_string(), weights, None)?;
    }
    let rows = [
        Row::new(&[None, Some(3.), Some(-5.)], &[Some("foo")]),
        Row::new(&[Some(8.), None, None], &[Some("hello")]),
        Row::new(&[Some(10.), Some(3.), None], &[None]),
    ];
    let first = Predictor::load(&paths[0], Backend::Cpu)?;
    let dense = first.transform_batch(&rows)?;
    let sparse = first.transform_sparse(&rows, 512)?;
    for models in [Ensemble::load(&paths)?, Ensemble::stream(&paths)?] {
        let check = |full: Vec<Prediction>, top: Vec<Vec<tabrivet::ClassScore>>| {
            assert_eq!(full.len(), top.len());
            for (p, list) in full.into_iter().zip(top) {
                let Prediction::Classification {
                    prediction,
                    probabilities,
                } = p
                else {
                    unreachable!()
                };
                assert_eq!([list[0].class, list[1].class], [prediction, 1 - prediction]);
                for item in list {
                    assert_eq!(
                        item.probability.to_bits(),
                        probabilities[item.class].to_bits()
                    );
                }
            }
        };
        for row in rows {
            check(
                models.predict_mixed_batch(&[row])?,
                vec![models.top_classes(row, 2)?],
            );
        }
        check(
            models.predict_mixed_batch(&rows)?,
            models.top_classes_batch(&rows, 2)?,
        );
        check(
            models.predict_transformed(&dense)?,
            models.top_classes_transformed(&dense, 2)?,
        );
        check(
            models.predict_sparse(&sparse)?,
            models.top_classes_sparse(&sparse, 2)?,
        );
        let invalid = Row::new(rows[0].numeric, &[Some("bad\nkey")]);
        assert!(models.top_classes_batch(&[rows[0], invalid], 1).is_err());
        assert!(models.top_classes_batch(&[], 1).is_err());
        assert!(models.top_classes_batch(&vec![rows[0]; 65_537], 1).is_err());
        let wrong = DenseMatrix::from_flat(1, vec![1.])?;
        assert!(models.top_classes_transformed(&wrong, 1).is_err());
        assert!(models.top_classes_sparse(&wrong.to_sparse(64)?, 1).is_err());
    }
    Ok(())
}

fn slope(path: &Path, weight: f32, bias: f32) -> Result<()> {
    write_layers(
        path,
        r#"{"version":1,"profile":{
          "schema":{"task":"binary","target":"y","features":["x"]},
          "model":{"width":1,"blocks":0},"columns":[{"mean":0.0,"std":1.0}],
          "target":{"mean":0.0,"std":1.0}},"progress":null}"#,
        [
            ("model.input.weight", vec![1, 2], vec![32., 0.]),
            ("model.input.bias", vec![1], vec![0.]),
            ("model.output.weight", vec![1, 1], vec![weight / 32.]),
            ("model.output.bias", vec![1], vec![bias]),
        ],
        None,
    )
}

#[test]
fn saturated_singleton_probabilities_tie_for_review_even_when_logits_do_not() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("slope");
    slope(&path, 10., 40.)?;
    let input = dir.path().join("test.csv");
    fs::write(&input, "x,y,site\n0,0,a\n1,1,a\n")?;
    let direct = Predictor::load(&path, Backend::Cpu)?.classification_report(&input, 2)?;
    assert_eq!(
        (direct.roc_auc, direct.average_precision),
        (Some(1.), Some(1.))
    );
    // Logits 40 and 50 both decode to p1 = 1. The ensemble ranks that
    // probability rather than p0, the unrounded logit or the input row.
    let mean = Ensemble::stream(&[&path])?;
    let report = mean.classification_report_with_review(&input, 1, &[50])?;
    assert_eq!(
        report,
        mean.grouped_classification_report(&input, "site", 2, &[50])?
            .overall
    );
    assert_eq!(
        (report.roc_auc, report.average_precision),
        (Some(0.5), Some(0.5))
    );
    let b = &report.review.as_ref().unwrap().budgets[0];
    assert_eq!(b.tie.unwrap().rows, 2);
    assert_eq!(
        (b.min_positives, b.expected_positives, b.max_positives),
        (0, 0.5, 1)
    );
    Ok(())
}

#[test]
fn probability_means_keep_near_ties_and_bound_exact_review_ties() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let paths = ["constant", "slope"].map(|p| dir.path().join(p));
    constant(&paths[0], "binary", &[-100.])?;
    // Two probabilities near zero logit are equal only in f32.
    // At x=1 the logit is -50; its probability is below the loss floor.
    slope(&paths[1], -50., 0.)?;
    let rows = [
        ("01", 0, 1e-9_f32),
        ("1", 1, 0.),
        ("01", 1, 1.),
        ("01", 0, 2.),
        ("1", 0, 0.),
        ("01", 1, 0.),
    ];
    let input = dir.path().join("test.csv");
    let mut text = "g,y,x\n".to_string();
    for (g, y, x) in rows {
        text.push_str(&format!("{g},{y},{x}\n"));
    }
    fs::write(&input, text)?;
    let x = rows.map(|(_, _, x)| [Some(x)]);
    let [a, b] = paths
        .each_ref()
        .map(|p| Predictor::load(p, Backend::Cpu)?.predict_batch(&x));
    let budgets = [25, 50, 75, 100];
    let mut expected = GroupedClassificationScores::new(2)?.with_review(&budgets)?;
    let mut p1 = vec![];
    for (((key, actual, _), left), right) in rows.into_iter().zip(a?).zip(b?) {
        let probabilities = |p| match p {
            Prediction::Classification { probabilities, .. } => probabilities,
            _ => panic!(),
        };
        let (left, right) = (probabilities(left), probabilities(right));
        let p = [0, 1].map(|i| (left[i] + right[i]) / 2.);
        expected.push_probabilities_f64(key, actual, &p)?;
        p1.push(p[1]);
    }
    assert!(p1[0] < p1[1] && p1[0] as f32 == p1[1] as f32);
    assert!(p1[3] < p1[2] && p1[2] < 1e-15);
    let expected = expected.finish()?;
    let review = expected.overall.review.as_ref().unwrap();
    assert_eq!(review.budgets[0].tie.unwrap().rows, 3);
    assert_eq!(review.budgets[1].tie, None);
    for mean in [Ensemble::load(&paths)?, Ensemble::stream(&paths)?] {
        for size in [1, 4, 6] {
            let grouped = mean.grouped_classification_report(&input, "g", size, &budgets)?;
            assert_eq!(grouped, expected);
            assert_eq!(grouped.overall.metrics, mean.evaluate(&input, size)?);
            assert_eq!(
                grouped.overall,
                mean.classification_report_with_review(&input, size, &budgets)?
            );
        }
        assert!(
            mean.grouped_classification_report(&input, "y", 3, &[])
                .is_err()
        );
        assert!(
            mean.classification_report_with_review(&input, 2, &[10, 10])
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn multiclass_mean_checks_all_heads_before_scoring_or_publishing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let paths = ["a", "b", "c"].map(|p| dir.path().join(p));
    for (path, z) in paths
        .iter()
        .zip([[0., 2., -1.], [1., -3., 2.], [0., -5., 1.]])
    {
        constant(path, "multiclass", &z)?;
    }
    let input = dir.path().join("labels.csv");
    fs::write(&input, "x,y,g\n0,1,b\n1,2,a\n0,0,b\n1,2,a\n0,1,a\n")?;
    let mean = Ensemble::load(&paths)?;
    let streamed = Ensemble::stream(&paths)?;
    let mut sums = [0.; 3];
    for model in mean.resident_members().unwrap() {
        let Prediction::Classification { probabilities, .. } =
            model.predict_batch(&[[Some(0.)]])?.remove(0)
        else {
            panic!()
        };
        for (sum, p) in sums.iter_mut().zip(probabilities) {
            *sum += p;
        }
    }
    let p = sums.map(|v| v / 3.);
    let mut expected = GroupedClassificationScores::new(3)?;
    for (g, y) in [("b", 1), ("a", 2), ("b", 0), ("a", 2), ("a", 1)] {
        expected.push_probabilities_f64(g, y, &p)?;
    }
    let expected = expected.finish()?;
    for model in [&mean, &streamed] {
        assert_eq!(model.classification_report(&input, 2)?, expected.overall);
        assert_eq!(
            model.grouped_classification_report(&input, "g", 3, &[])?,
            expected
        );
        assert!(
            model
                .classification_report_with_review(&input, 2, &[10])
                .is_err()
        );
    }
    constant(&paths[1], "multiclass", &[2., 0., -3.])?;
    let output = dir.path().join("should-not-exist.csv");
    for error in [
        streamed.classification_report(&input, 2).unwrap_err(),
        streamed
            .grouped_classification_report(&input, "g", 3, &[])
            .unwrap_err(),
        streamed.predict_csv(&input, &output, 2).unwrap_err(),
    ] {
        assert!(error.to_string().contains("member 2: content changed"));
    }
    assert!(!output.exists());
    assert_eq!(mean.classification_report(&input, 2)?, expected.overall);
    Ok(())
}

#[test]
#[cfg(not(feature = "torch"))]
fn group_and_pool_ties_across_the_wide_sort_boundary() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let paths = ["a", "b"].map(|p| dir.path().join(p));
    for (path, z) in paths.iter().zip([-1., 1.]) {
        constant(path, "binary", &[z])?;
    }
    let input = dir.path().join("spill.csv");
    let mut text = "x,y,g\n".to_string();
    text.push_str(&"0,1,1\n0,0,01\n0,1,01\n0,1,1\n".repeat(1 << 17));
    text.push_str("0,0,01\n0,1,1\n");
    fs::write(&input, text)?;
    let mean = Ensemble::load(&paths)?;
    let report = mean.grouped_classification_report(&input, "g", 4096, &[50])?;
    assert_eq!(
        report.overall,
        mean.classification_report_with_review(&input, 8192, &[50])?
    );
    assert_eq!(
        report.overall.review.as_ref().unwrap().budgets[0]
            .tie
            .unwrap()
            .rows,
        524_290
    );
    for (i, name) in ["01", "1"].into_iter().enumerate() {
        let mut expected = tabrivet::ClassificationScores::new(2)?.with_review(&[50])?;
        for row in 0..262_145 {
            expected.push_probabilities_f64(if i == 0 { row % 2 } else { 1 }, &[0.5, 0.5])?;
        }
        assert_eq!(report.groups[i].group, name);
        assert_eq!(report.groups[i].scores, expected.finish()?);
    }
    Ok(())
}
