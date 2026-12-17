use super::*;

#[path = "shared/scratch.rs"]
mod scratch;

// The three logits are 6, -2, -2 for a centered input. The mean logit
// predicts class 1; the mean probability predicts class 0.
fn fixture(path: &Path, factors: Vec<f32>, digest: Option<&str>) -> Result<()> {
    let header = r#"{"version":1,"profile":{"schema":{"task":"binary","target":"y","features":["x"],"classes":null},"model":{"width":1,"blocks":0,"shared_members":3},"columns":[{"mean":3.0,"std":2.0}],"target":{"mean":0.0,"std":1.0}},"progress":null}"#;
    write_layers(
        path,
        header,
        [
            ("model.input.weight", vec![1, 2], vec![1., 2.]),
            ("model.input.bias", vec![1], vec![0.]),
            ("model.head.0.weight", vec![1, 1], vec![1.]),
            ("model.head.0.bias", vec![1], vec![6.]),
            ("model.head.1.weight", vec![1, 1], vec![2.]),
            ("model.head.1.bias", vec![1], vec![-2.]),
            ("model.head.2.weight", vec![1, 1], vec![-1.]),
            ("model.head.2.bias", vec![1], vec![-2.]),
            ("model.input_factors", vec![3, factors.len() / 3], factors),
        ],
        digest,
    )
}

#[test]
fn shared_members_restore_factors_and_average_probabilities_before_selection() -> Result<()> {
    let d = tempfile::tempdir()?;
    let p = d.path().join("shared.safetensors");
    let mut factors = vec![1., 1., -1., 0.5, 2., -2.];
    fixture(&p, factors.clone(), None)?;
    let model = Predictor::load(&p, Backend::Cpu)?;
    assert_eq!(model.profile().parameter_count(), 15);
    let raw = [[Some(3.)], [Some(5.)], [None]];
    let rows = raw.iter().map(|x| Row::new(x, &[])).collect::<Vec<_>>();
    let mean = model.predict_batch(&raw)?;
    let dense = model.transform_batch(&rows)?;
    let sparse = model.transform_sparse(&rows, 256)?;
    assert_eq!(mean, model.predict_mixed_batch(&rows)?);
    assert_eq!(mean, model.predict_transformed(&dense)?);
    assert_eq!(mean, model.predict_sparse(&sparse)?);
    assert_eq!(mean[0], model.predict(&raw[0])?);
    let silu = |z: f32| z / (1. + (-z).exp());
    let logits = [
        [6., 6. + silu(1.), 6. + silu(2.)],
        [-2., -2. + 2. * silu(-1.), -2. + 2. * silu(1.)],
        [-2., -2. - silu(2.), -2. - silu(-4.)],
    ];
    let mut expected = [0.; 3];
    for (i, scores) in logits.iter().enumerate() {
        let values = model.predict_member_batch(i, &rows)?;
        for (j, &z) in scores.iter().enumerate() {
            let Prediction::Classification { probabilities, .. } = &values[j] else {
                unreachable!()
            };
            let probability = 1. / (1. + (-f64::from(z)).exp());
            assert!((probabilities[1] - probability).abs() < 1e-15);
            expected[j] += probabilities[1];
        }
    }
    for (value, sum) in mean.iter().zip(expected) {
        let Prediction::Classification {
            prediction,
            probabilities,
        } = value
        else {
            unreachable!()
        };
        assert_eq!(probabilities[1], sum / 3.);
        assert_eq!(*prediction, usize::from(sum > 1.5));
    }
    assert!(matches!(
        mean[0],
        Prediction::Classification { prediction: 0, .. }
    ));
    let top = model.top_classes_batch(&rows, 1)?;
    assert_eq!(top, model.top_classes_transformed(&dense, 1)?);
    assert_eq!(top, model.top_classes_sparse(&sparse, 1)?);
    assert_eq!(top[0], model.top_classes(rows[0], 1)?);
    assert_eq!(top[0][0].class, 0);
    assert!(model.predict_member_batch(3, &rows).is_err());
    assert!(model.predict_member_batch(usize::MAX, &rows).is_err());
    assert!(model.embed_batch(&rows).is_err());
    assert!(
        model
            .predict_embeddings(&DenseMatrix::from_flat(1, vec![1.])?)
            .is_err()
    );
    assert!(tabrivet::Ensemble::load(&[&p]).is_err());

    let input = d.path().join("input.csv");
    let output = d.path().join("shortlist.csv");
    fs::write(&input, "id,g,x,y,w\na,A,3,0,0\nb,A,5,1,2\nc,A,,1,3\n")?;
    let baseline = model.evaluate(&input, 3)?;
    let masking = model.importance(&input, 2)?;
    assert_eq!(masking.baseline, baseline);
    // Zeroing x and its missing indicator maps every row to the first input.
    let positive = expected[0] / 3.;
    let masked_loss = -((1. - positive).ln() + 2. * positive.ln()) / 3.;
    assert!((baseline.score() + masking.features[0].loss_increase - masked_loss).abs() < 1e-14);
    let permutation = model.permutation_importance(&input, 1, Default::default())?;
    assert_eq!(permutation.baseline, baseline);
    assert_eq!(model.benchmark(&input, 2, 2)?.rows, 6);
    let missing = d.path().join("not-an-input");
    for err in [
        model.calibrate(&missing, 1, 80).unwrap_err(),
        model.embed_csv(&missing, &output, 1).unwrap_err(),
    ] {
        assert!(err.to_string().contains("shared_members"), "{err}");
    }
    assert!(!output.exists());
    let weighted = model.evaluate_weighted(&input, "w", 2)?;
    let loss = -(2. * (expected[1] / 3.).ln() + 3. * (expected[2] / 3.).ln()) / 5.;
    assert!((weighted.metrics.score() - loss).abs() < 1e-14);
    assert_eq!(model.recommend_csv(&input, &output, 1, "g", "id", 2)?, 2);
    let mut ranking = expected.into_iter().enumerate().collect::<Vec<_>>();
    ranking.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (result, (i, sum)) in csv::Reader::from_path(output)?.records().zip(ranking) {
        let record = result?;
        assert_eq!(&record[2], ["a", "b", "c"][i]);
        assert_eq!(record[3].parse::<f64>()?, sum / 3.);
    }
    factors[3] = 7.;
    fixture(&p, factors, Some(model.content_sha256()))?;
    assert!(
        artifact::inspect(&p)
            .unwrap_err()
            .to_string()
            .contains("checksum")
    );
    fixture(&p, vec![1.; 3], None)?;
    assert!(
        artifact::inspect(&p)
            .unwrap_err()
            .to_string()
            .contains("shape")
    );
    Ok(())
}

#[test]
fn temperature_fits_the_served_mean_and_keeps_binary_review_order() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let file = path.join("shared.safetensors");
    fixture(&file, vec![1., 1., -1., 0.5, 2., -2.], None)?;
    let model = Predictor::load(&file, Backend::Cpu)?;
    let cal = path.join("cal.csv");
    let test = path.join("test.csv");
    fs::write(&cal, "x,y,g\n3,0,a\n3,1,b\n3,0,b\n3,0,a\n")?;
    fs::write(&test, "x,y,g\n5,1,b\n3,1,a\n,0,a\n3,0,b\n")?;
    let (t, fit) = model.fit_temperature(&cal, 3)?;
    assert_eq!(model.fit_temperature(&cal, 1)?, (t.clone(), fit.clone()));
    // At x=3, mean probability predicts class 0, mean logit predicts 1.
    // Three zeros and a one imply calibrated odds 3:1, an interior optimum.
    let p = (1. / (1. + (-6_f64).exp()) + 2. / (1. + 2_f64.exp())) / 3.;
    let expected = ((1. - p) / p).ln() / 3_f64.ln();
    assert!((t.value() - expected).abs() < 1e-7);
    assert_eq!(fit.log_loss_before, model.evaluate(&cal, 2)?.score());
    let sidecar = path.join("temperature.json");
    t.save(&sidecar)?;
    let saved = tabrivet::Temperature::load(&sidecar)?;
    assert_eq!(t, saved);
    assert!(t.save(&sidecar).is_err());
    let scaled = model.temperature_scaled(&saved)?;
    let embeddings = DenseMatrix::from_flat(1, vec![1.])?;
    assert!(scaled.predict_embeddings(&embeddings).is_err());
    assert!(scaled.top_classes_embeddings(&embeddings, 1).is_err());
    assert!(scaled.evaluate(&cal, 2).is_err());
    assert!(scaled.classification_report(&cal, 1).is_err());
    assert!(
        scaled
            .grouped_classification_report(&cal, "g", 3, &[])
            .is_err()
    );
    let raw = [[Some(5.)], [Some(3.)], [None], [Some(3.)]];
    let rows: Vec<_> = raw.iter().map(|x| Row::new(x, &[])).collect();
    let dense = model.transform_batch(&rows)?;
    let sparse = model.transform_sparse(&rows, 256)?;
    let adjusted = scaled.predict_batch(&rows)?;
    assert_eq!(adjusted, scaled.predict_transformed(&dense)?);
    assert_eq!(adjusted, scaled.predict_sparse(&sparse)?);
    let top = scaled.top_classes_batch(&rows, 2)?;
    assert_eq!(top, scaled.top_classes_transformed(&dense, 2)?);
    assert_eq!(top, scaled.top_classes_sparse(&sparse, 2)?);
    let mut expected = tabrivet::GroupedClassificationScores::new(2)?.with_review(&[25, 50])?;
    for (i, original) in model.predict_batch(&raw)?.into_iter().enumerate() {
        assert_eq!(adjusted[i], scaled.predict(rows[i])?);
        assert_eq!(top[i], scaled.top_classes(rows[i], 2)?);
        let Prediction::Classification { probabilities, .. } = original else {
            unreachable!()
        };
        let Prediction::Classification {
            probabilities: q,
            prediction,
        } = &adjusted[i]
        else {
            unreachable!()
        };
        let a = probabilities[0].powf(1. / t.value());
        let b = probabilities[1].powf(1. / t.value());
        assert!((q[1] - b / (a + b)).abs() < 1e-14);
        assert_eq!(*prediction, top[i][0].class);
        assert_eq!(q[*prediction], top[i][0].probability);
        expected.push_probabilities_f64(["b", "a", "a", "b"][i], usize::from(i < 2), q)?;
    }
    let plain = model.classification_report_with_review(&test, 1, &[25, 50])?;
    let report = scaled.classification_report_with_review(&test, 3, &[25, 50])?;
    assert_eq!(report.review, plain.review);
    assert_eq!(report.roc_auc, plain.roc_auc);
    assert_ne!(report.brier_score, plain.brier_score);
    assert_eq!(report.metrics, scaled.evaluate(&test, 1)?);
    let groups = scaled.grouped_classification_report(&test, "g", 2, &[25, 50])?;
    assert_eq!(groups.overall, report);
    assert_eq!(groups, expected.finish()?);
    // A valid checksum for the single-logit format cannot change the
    // calibration domain, even when it names this model.
    let old = serde_json::to_string(&saved)?.replace("\"version\":2", "\"version\":1");
    let parameters = old.strip_prefix("{\"parameters\":").unwrap();
    let (canonical, _) = parameters.split_once(",\"sha256\":").unwrap();
    use sha2::{Digest, Sha256};
    let mut wrong: serde_json::Value = serde_json::from_str(&old)?;
    let checksum = Sha256::digest(format!("tabrivet-temperature-v1\0{canonical}"));
    wrong["sha256"] = hex::encode(checksum).into();
    fs::write(&sidecar, serde_json::to_vec(&wrong)?)?;
    let obsolete = tabrivet::Temperature::load(&sidecar)?;
    assert!(model.temperature_scaled(&obsolete).is_err());
    fixture(&file, vec![1.; 6], None)?;
    let other = Predictor::load(&file, Backend::Cpu)?;
    assert!(other.temperature_scaled(&saved).is_err());
    Ok(())
}

#[test]
fn shared_multiclass_keeps_raw_top_k_when_scaling_erases_the_tail() -> Result<()> {
    let d = tempfile::tempdir()?;
    let path = d.path().join("shared.safetensors");
    let header = r#"{"version":1,"profile":{"schema":{"task":"multiclass","target":"y","features":["x"],"classes":4},"model":{"width":1,"blocks":0,"shared_members":2},"columns":[{"mean":0.0,"std":1.0}],"target":{"mean":0.0,"std":1.0}},"progress":null}"#;
    let bias = vec![-1000., -300., 0.1, 0.];
    write_layers(
        &path,
        header,
        [
            ("model.input.weight", vec![1, 2], vec![0.; 2]),
            ("model.input.bias", vec![1], vec![0.]),
            ("model.head.0.weight", vec![4, 1], vec![0.; 4]),
            ("model.head.0.bias", vec![4], bias.clone()),
            ("model.head.1.weight", vec![4, 1], vec![0.; 4]),
            ("model.head.1.bias", vec![4], bias),
            ("model.input_factors", vec![2, 2], vec![1.; 4]),
        ],
        None,
    )?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let cal = d.path().join("cal.csv");
    let test = d.path().join("test.csv");
    fs::write(&cal, "x,y\n0,2\n0,2\n0,3\n")?;
    fs::write(&test, "x,y\n0,1\n")?;
    let (t, _) = model.fit_temperature(&cal, 1)?;
    assert_eq!(t.value(), 0.25);
    let scaled = model.temperature_scaled(&t)?;
    let row = Row::new(&[Some(0.)], &[]);
    assert!(model.top_classes(row, 3)?[2].probability > 0.);
    let top = scaled.top_classes(row, 4)?;
    assert_eq!(
        top.iter().map(|c| c.class).collect::<Vec<_>>(),
        [2, 3, 1, 0]
    );
    assert_eq!([top[2].probability, top[3].probability], [0., 0.]);
    assert_eq!(scaled.class_session(4)?.top_classes(row)?, top);
    let dense = model.transform_batch(&[row; 65])?;
    let parallel = Predictor::load(&path, Backend::Cpu)?.with_threads(2)?;
    for predictor in [&model, &parallel] {
        let lists = predictor
            .temperature_scaled(&t)?
            .top_classes_transformed(&dense, 3)?;
        assert_eq!(lists.len(), 65);
        assert!(lists.iter().all(|list| list == &top[..3]));
    }
    let report = scaled.classification_report(&test, 1)?;
    assert_eq!(report.metrics.score(), -1e-15_f64.ln());
    assert_eq!(report.top_k_accuracy[2].hits, 1);
    assert_eq!(report.top_k_accuracy[1].hits, 0);
    let csv = d.path().join("list.csv");
    scaled.top_classes_csv(&test, &csv, 1, 4)?;
    assert!(fs::read_to_string(csv)?.ends_with(",1,0.0,0,0.0\n"));
    Ok(())
}

#[test]
fn shared_reports_rank_the_served_mean_even_when_f32_would_tie() -> Result<()> {
    let d = tempfile::tempdir()?;
    let path = d.path().join("shared.safetensors");
    // Only head zero responds to x. A tiny change in its logit reaches
    // the averaged probability, but would disappear on conversion to f32.
    fixture(&path, vec![1e-6, 0., 0., 0., 0., 0.], None)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let probability = |x| -> Result<_> {
        let Prediction::Classification { probabilities, .. } = model.predict(&[Some(x)])? else {
            unreachable!()
        };
        Ok(probabilities[1])
    };
    let (low, high) = (probability(3.)?, probability(5.)?);
    assert!(low < high);
    assert_eq!(low as f32, high as f32);
    let input = d.path().join("rows.csv");
    fs::write(&input, "x,y,g\n3,0,b\n5,1,a\n5,1,b\n3,0,a\n5,0,01\n")?;
    let budgets = [20, 50, 100];
    let plain = model.classification_report_with_review(&input, 2, &budgets)?;
    assert_eq!(plain.metrics, model.evaluate(&input, 1)?);
    assert_eq!(plain.roc_auc, Some(5. / 6.));
    assert_eq!(plain.average_precision, Some(2. / 3.));
    let first = &plain.review.as_ref().unwrap().budgets[0];
    assert_eq!(first.expected_positives, 2. / 3.);
    assert_eq!(first.tie.unwrap().rows, 3);
    let report = model.grouped_classification_report(&input, "g", 3, &budgets)?;
    assert_eq!(report.overall, plain);
    assert_eq!(report.groups[0].group, "01");
    assert_eq!(report.groups[0].scores.roc_auc, None);
    let part = d.path().join("part.csv");
    assert_eq!(report.groups.len(), 3);
    for (g, csv) in report.groups.iter().zip(["5,0", "5,1\n3,0", "3,0\n5,1"]) {
        fs::write(&part, format!("x,y\n{csv}\n"))?;
        assert_eq!(
            g.scores,
            model.classification_report_with_review(&part, 1, &budgets)?
        );
    }
    assert!(
        model
            .grouped_classification_report(&input, "y", 1, &[])
            .is_err()
    );
    Ok(())
}

#[test]
fn shared_size_limits_include_the_heads_and_factors() -> Result<()> {
    use tabrivet::{Schema, Task, config::Model};
    let mut m = Model::default();
    let ordinary = serde_json::to_value(m)?;
    assert_eq!(ordinary, serde_json::json!({"width":32,"blocks":1}));
    let mut schema = Schema::new(Task::Multiclass, "y", vec!["a".into()]);
    schema.classes = Some(256);
    m.width = 512;
    m.validate(&schema)?;
    for k in [0, 32, 33, usize::MAX] {
        m.shared_members = k;
        assert!(m.validate(&schema).is_err());
    }
    m.width = 32;
    m.shared_members = 32;
    m.validate(&schema)?;
    let count = Schema::new(Task::Poisson, "y", vec!["x".into()]);
    assert!(m.validate(&count).is_err());
    Ok(())
}
