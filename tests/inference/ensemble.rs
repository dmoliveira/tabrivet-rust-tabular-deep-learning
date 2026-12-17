use super::*;
use serde_json::json;
use tabrivet::{Ensemble, Metrics};

#[path = "ensemble/classification.rs"]
mod classification;

// Fixed head biases let us check the reducer independently of training.
pub(super) fn constant(path: &Path, task: &str, output: &[f32]) -> Result<()> {
    let n = output.len();
    let mut header = json!({"version":1,"progress":null,"profile":{
        "schema":{"task":task,"target":"y","features":["x"],"classes":(n > 1).then_some(n)},
        "model":{"width":1,"blocks":0},"columns":[{"mean":0.,"std":1.}],
        "target":{"mean":0.,"std":1.}
    }});
    match task {
        "regression" => header["profile"]["target"] = json!({"mean":-17.,"std":3.}),
        "quantile" => header["profile"]["schema"]["quantile"] = json!(0.5),
        "ranking" => header["profile"]["schema"]["group"] = json!("g"),
        _ => {}
    }
    write_layers(
        path,
        &header.to_string(),
        [
            ("model.input.weight", vec![1, 2], vec![0.; 2]),
            ("model.input.bias", vec![1], vec![0.]),
            ("model.output.weight", vec![n, 1], vec![0.; n]),
            ("model.output.bias", vec![n], output.to_vec()),
        ],
        None,
    )
}

#[test]
fn average_probabilities_instead_of_votes_or_logits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let paths = ["a", "b", "c"].map(|s| dir.path().join(s));
    let x = [[Some(2.)], [None], [Some(-1.)]];
    let input = dir.path().join("input.csv");
    fs::write(&input, "x,y\n2,0\n,1\n-1,0\n")?;
    for logits in [[0.1, 0.2, -100.], [2., 2.1, -7.]] {
        for (file, z) in paths.iter().zip(logits) {
            constant(file, "binary", &[z])?;
        }
        // First case: two votes for class 1, probability mean picks 0.
        // Second case: mean logit is negative, probability mean picks 1.
        let prob = logits
            .map(|z| 1. / (1. + (-f64::from(z)).exp()))
            .iter()
            .sum::<f64>()
            / 3.;
        let expected = usize::from(logits[0] > 1.);
        for mean in [Ensemble::load(&paths)?, Ensemble::stream(&paths)?] {
            for row in mean.predict_batch(&x)? {
                let Prediction::Classification {
                    prediction,
                    probabilities: p,
                } = row
                else {
                    panic!()
                };
                assert_eq!(prediction, expected);
                assert!((p[1] - prob).abs() < 1e-15 && (p[0] + p[1] - 1.).abs() < 1e-15);
            }
            let Metrics::Classification {
                rows,
                log_loss,
                accuracy,
                ..
            } = mean.evaluate(&input, 2)?
            else {
                panic!()
            };
            assert_eq!(rows, 3);
            assert!((log_loss + (prob.ln() + 2. * (1. - prob).ln()) / 3.).abs() < 1e-14);
            assert_eq!(accuracy, (2 - expected) as f64 / 3.);
        }
    }
    // A single model's positive logit wins before probability rounding.
    constant(&paths[0], "binary", &[f32::MIN_POSITIVE])?;
    let single = Ensemble::stream(&paths[..1])?.predict_batch(&x[..1])?;
    assert_eq!(
        single,
        [Prediction::Classification {
            prediction: 1,
            probabilities: vec![0.5, 0.5]
        }]
    );
    Ok(())
}

#[test]
fn multiclass_mean_preserves_ids_and_prefers_the_first_maximum() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let paths = ["a", "b"].map(|s| dir.path().join(s));
    constant(&paths[0], "multiclass", &[-1000., 1000., 0.])?;
    constant(&paths[1], "multiclass", &[-1000., 0., 1000.])?;
    let input = dir.path().join("rows.csv");
    fs::write(&input, "x,y\n3,2\n4,0\n5,1\n")?;
    let mean = Ensemble::stream(&paths)?;
    let out = dir.path().join("out.csv");
    assert_eq!(mean.predict_csv(&input, &out, 2)?, 3);
    assert_eq!(
        fs::read_to_string(&out)?,
        "prediction,probability_0,probability_1,probability_2\n1,0.0,0.5,0.5\n1,0.0,0.5,0.5\n1,0.0,0.5,0.5\n"
    );
    assert!(mean.predict_csv(&input, &out, 1).is_err());
    let metrics = mean.evaluate(&input, 1)?;
    assert!((metrics.score() + (2. * 0.5_f64.ln() + 1e-15_f64.ln()) / 3.).abs() < 1e-14);
    Ok(())
}

#[test]
fn ensemble_restores_units_and_checks_streamed_content_before_publication() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let paths = ["a", "b", "c"].map(|s| p.join(s));
    for (path, z) in paths.iter().zip([-5., 2., 6.]) {
        constant(path, "regression", &[z])?;
    }
    let mean = Ensemble::load(&paths)?;
    let disk = Ensemble::stream(&paths)?;
    assert_eq!(mean.member_sha256(), disk.member_sha256());
    assert!(disk.resident_members().is_none());
    assert!(
        mean.resident_members()
            .unwrap()
            .iter()
            .map(Predictor::content_sha256)
            .eq(mean.member_sha256())
    );
    let input = p.join("rows.csv");
    let out = p.join("out.csv");
    fs::write(&input, "y,x\n-12,3\n-16,1\n")?;
    assert_eq!(
        disk.evaluate(&input, 1)?,
        Metrics::Regression {
            rows: 2,
            rmse: 2.,
            mae: 2.,
            r2: Some(0.)
        }
    );
    assert_eq!(
        disk.predict_batch(&[[Some(0.)]])?,
        [Prediction::Regression { prediction: -14. }]
    );
    constant(&paths[2], "regression", &[7.])?;
    for batch in [1, 2] {
        let x = vec![[Some(3.)]; batch];
        let err = disk.predict_batch(&x).unwrap_err();
        assert!(err.to_string().contains("member 3: content changed"));
        assert_eq!(mean.predict_batch(&x)?.len(), batch);
    }
    let err = disk.predict_csv(&input, &out, 1).unwrap_err();
    assert!(err.to_string().contains("member 3: content changed"));
    assert!(!out.exists());
    assert_eq!(mean.predict_csv(&input, &out, 2)?, 2);
    assert_eq!(fs::read_to_string(&out)?, "prediction\n-14.0\n-14.0\n");
    assert!(Ensemble::load(&[&paths[0], &paths[0]]).is_err());
    assert!(Ensemble::stream(&paths[..0]).is_err());
    assert!(Ensemble::load(&vec![&paths[0]; 257]).is_err());
    assert!(mean.predict_batch(&[[Some(f32::INFINITY)]]).is_err());
    assert!(mean.predict_mixed_batch(&[]).is_err());
    fs::write(&input, "y,x\n5,0\n1,broken\n")?;
    assert!(mean.predict_csv(&input, &p.join("partial.csv"), 1).is_err());
    assert!(!p.join("partial.csv").exists());
    constant(&paths[0], "regression", &[0.])?;
    let err = disk.predict_batch(&[[Some(f32::NAN)]]).unwrap_err();
    assert!(err.to_string().contains("member 1: content changed"));
    Ok(())
}

#[test]
fn encoded_means_require_the_same_fitted_layout_not_just_width() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let paths = ["a", "b"].map(|s| dir.path().join(s));
    let h = piecewise::mixed();
    for (path, factor) in paths.iter().zip([1., -1.]) {
        write_fixture(
            path,
            &h.to_string(),
            (1..=24).map(|i| i as f32 * factor / 32.).collect(),
            None,
        )?;
    }
    let rows = [
        Row::new(&[Some(3.), Some(1.), Some(4.)], &[Some("ab")]),
        Row::new(&[None, Some(3.), Some(-5.)], &[Some("foo")]),
        Row::new(&[Some(8.), None, None], &[Some("hello")]),
        Row::new(&[Some(10.), Some(3.), None], &[None]),
    ];
    let a = Predictor::load(&paths[0], Backend::Cpu)?;
    let b = Predictor::load(&paths[1], Backend::Cpu)?;
    let dense = a.transform_batch(&rows)?;
    let sparse = b.transform_sparse(&rows, 512)?;
    let raw = |p: Prediction| match p {
        Prediction::Regression { prediction } => prediction,
        _ => panic!(),
    };
    let want: Vec<_> = a
        .predict_mixed_batch(&rows)?
        .into_iter()
        .zip(b.predict_mixed_batch(&rows)?)
        .map(|(x, y)| (raw(x) + raw(y)) / 2.)
        .collect();
    for mean in [Ensemble::load(&paths)?, Ensemble::stream(&paths)?] {
        for row in rows {
            let one = [row];
            let expected = (raw(a.predict_mixed_batch(&one)?.remove(0))
                + raw(b.predict_mixed_batch(&one)?.remove(0)))
                / 2.;
            assert_eq!(raw(mean.predict_mixed_batch(&one)?.remove(0)), expected);
        }
        let bad = Row::new(rows[0].numeric, &[Some("bad\nkey")]);
        for input in [&[bad][..], &[rows[0], bad]] {
            let error = mean.predict_mixed_batch(input).unwrap_err();
            let message = format!("{error:#}");
            assert!(
                message.contains(&format!(
                    "scoring member 1: row {}: invalid hashed input",
                    input.len()
                )),
                "{message}"
            );
        }
        let oversized = vec![rows[0]; 65_537];
        let err = mean.predict_mixed_batch(&oversized).unwrap_err();
        assert!(format!("{err:#}").contains("batch_size must be"));
        for values in [
            mean.predict_mixed_batch(&rows)?,
            mean.predict_transformed(&dense)?,
            mean.predict_sparse(&sparse)?,
        ] {
            assert_eq!(values.len(), want.len());
            for (value, expected) in values.into_iter().zip(&want) {
                assert!((raw(value) - expected).abs() < 1e-5);
            }
        }
    }
    for (ptr, v) in [
        ("/profile/schema/features", json!(["c", "b", "a"])),
        ("/profile/columns/1/std", json!(1.)),
        ("/profile/piecewise_edges/0/edges/1", json!(3.)),
        ("/profile/vocabularies/0/hash_ids", json!([2, 0, 3, 1])),
        ("/profile/target/mean", json!(-7.)),
    ] {
        let mut changed = h.clone();
        *changed.pointer_mut(ptr).unwrap() = v;
        write_fixture(&paths[1], &changed.to_string(), vec![0.; 24], None)?;
        let other = Predictor::load(&paths[1], Backend::Cpu)?;
        assert_eq!(a.profile().inputs(), other.profile().inputs());
        assert!(Ensemble::stream(&paths).is_err());
    }
    for task in ["poisson", "quantile"] {
        constant(&paths[0], task, &[1.])?;
        Predictor::load(&paths[0], Backend::Cpu)?;
        assert!(Ensemble::load(&paths[..1]).is_err());
    }
    Ok(())
}

#[test]
fn rank_the_mean_in_f64_before_truncating_or_splitting_a_query() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let files = ["bias", "x", "cancel"].map(|s| p.join(s));
    // In f32, the +1 from the middle member would disappear on addition.
    let big = 33_554_432.;
    constant(&files[0], "ranking", &[big])?;
    constant(&files[2], "ranking", &[-big])?;
    write_layers(
        &files[1],
        r#"{"version":1,"profile":{
          "schema":{"task":"ranking","group":"g","target":"y","features":["x"]},
          "model":{"width":1,"blocks":0},"columns":[{"mean":0.0,"std":1.0}],
          "target":{"mean":0.0,"std":1.0}},"progress":null}"#,
        [
            // SiLU(32) rounds to exactly 32 in f32 on both CPU backends.
            ("model.input.weight", vec![1, 2], vec![32., 0.]),
            ("model.input.bias", vec![1], vec![0.]),
            ("model.output.weight", vec![1, 1], vec![1. / 32.]),
            ("model.output.bias", vec![1], vec![0.]),
        ],
        None,
    )?;
    let rows = [[Some(0.)], [Some(1.)], [Some(1.)]];
    let mixed = rows.each_ref().map(|r| Row::new(r, &[]));
    let model = Predictor::load(&files[1], Backend::Cpu)?;
    let dense = model.transform_batch(&mixed)?;
    let sparse = dense.to_sparse(128)?;
    let expected = [0., 1. / 3., 1. / 3.].map(|score| Prediction::Ranking { score });
    let input = p.join("visits.csv");
    fs::write(
        &input,
        "g,item,x,y\na,z,0,0\na,x,1,2\na,y,1,1\nb,t,1,0\nc,o,0,1\nc,p,1,0\n",
    )?;
    let single = Ensemble::load(&files[1..2])?;
    assert_eq!(
        single.rank_session(2)?.rank(&mixed)?,
        model.rank_session(2)?.rank(&mixed)?
    );
    assert!(Ensemble::stream(&files)?.rank_session(1).is_err());
    let loaded = Ensemble::load(&files)?;
    for bad in [0, 65_537, usize::MAX] {
        assert!(loaded.rank_session(bad).is_err());
    }
    let mut session = loaded.rank_session(1)?;
    let best = [RankedRow {
        index: 1,
        score: 1. / 3.,
    }];
    assert_eq!(session.rank(&mixed)?, best);
    assert_eq!(session.rank_transformed(&dense)?, best);
    assert_eq!(session.rank_sparse(&sparse)?, best);
    assert_eq!(
        single.ranking_report(&input, 1, &[1, 2])?,
        model.ranking_report(&input, 1, &[1, 2])?
    );
    for (i, mean) in [Ensemble::load(&files)?, Ensemble::stream(&files)?]
        .into_iter()
        .enumerate()
    {
        assert_eq!(mean.predict_batch(&rows)?, expected);
        assert_eq!(mean.predict_mixed_batch(&mixed)?, expected);
        assert_eq!(mean.predict_transformed(&dense)?, expected);
        assert_eq!(mean.predict_sparse(&sparse)?, expected);
        let report = mean.ranking_report(&input, 2, &[2, 1])?;
        assert_eq!(report, model.ranking_report(&input, 6, &[1, 2])?);
        assert_eq!(report.metrics, mean.evaluate(&input, 1)?);
        assert_eq!(report.positive_rows, 3);
        assert_eq!(report.at_k[0].hit_rate, 0.5);
        assert_eq!(report.at_k[1].map, 0.75);
        assert!(mean.ranking_report(&input, 1, &[2, 2]).is_err());
        let scores = p.join(format!("scores-{i}"));
        assert_eq!(mean.predict_csv(&input, &scores, 2)?, 6);
        assert_eq!(
            fs::read_to_string(scores)?,
            format!("score\n0.0\n{0}\n{0}\n{0}\n0.0\n{0}\n", 1. / 3.)
        );
        let out = p.join(format!("top-{i}"));
        assert_eq!(mean.recommend_csv(&input, &out, 1, "g", "item", 1)?, 3);
        assert_eq!(
            fs::read_to_string(&out)?,
            format!(
                "group,rank,item,score\na,1,x,{0}\nb,1,t,{0}\nc,1,p,{0}\n",
                1. / 3.
            )
        );
        assert!(mean.recommend_csv(&input, &out, 2, "g", "item", 1).is_err());
    }
    let bad = p.join("bad.csv");
    let out = p.join("incomplete");
    fs::write(&bad, "g,item,x,y\na,x,1,1\nc,t,0,0\nb,z,1,2\n")?;
    let mean = Ensemble::stream(&files)?;
    assert!(mean.recommend_csv(&bad, &out, 1, "g", "item", 3).is_err());
    assert!(!out.exists());
    assert!(mean.evaluate(&bad, 1).is_err());
    constant(&files[2], "ranking", &[-2.])?;
    assert!(mean.recommend_csv(&input, &out, 1, "g", "item", 1).is_err());
    assert!(!out.exists());
    assert!(mean.ranking_report(&input, 1, &[3]).is_err());
    Ok(())
}

#[test]
fn a_candidate_below_every_individual_cutoff_can_win_the_mean() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let files = ["first", "second"].map(|name| dir.path().join(name));
    let header = r#"{"version":1,"progress":null,"profile":{
        "schema":{"task":"ranking","group":"g","target":"y","features":["a","b"]},
        "model":{"width":1,"blocks":0},"columns":[{"mean":0.0,"std":1.0},{"mean":0.0,"std":1.0}],
        "target":{"mean":0.0,"std":1.0}}}"#;
    let rows = [
        [Some(4.), Some(0.)],
        [Some(0.), Some(4.)],
        [Some(3.), Some(3.)],
    ];
    let rows = rows.each_ref().map(|x| Row::new(x, &[]));
    for (i, path) in files.iter().enumerate() {
        let mut w = vec![0.; 4];
        w[i] = 32.;
        write_layers(
            path,
            header,
            [
                ("model.input.weight", vec![1, 4], w),
                ("model.input.bias", vec![1], vec![0.]),
                ("model.output.weight", vec![1, 1], vec![1. / 32.]),
                ("model.output.bias", vec![1], vec![0.]),
            ],
            None,
        )?;
        let member = Predictor::load(path, Backend::Cpu)?;
        assert_eq!(member.rank_session(1)?.rank(&rows)?[0].index, i);
    }
    let mean = Ensemble::load(&files)?;
    let mut session = mean.rank_session(1)?;
    assert_eq!(
        session.rank(&rows)?,
        [RankedRow {
            index: 2,
            score: 3.
        }]
    );
    // The second member overflows after a successful candidate. No result
    // can be returned for this query, even if the first member was finite.
    let bad = Row::new(&[None, Some(f32::MAX)], &[]);
    let err = session.rank(&[rows[2], bad]).unwrap_err();
    assert!(format!("{err:#}").contains("member 2"));
    assert_eq!(
        session.rank(&rows[..2])?,
        [RankedRow {
            index: 0,
            score: 2.
        }]
    );
    Ok(())
}

#[test]
fn ensemble_session_reuses_mixed_scratch_and_checks_inputs_after_errors() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let files = ["one", "two", "three"].map(|name| dir.path().join(name));
    let mut h = piecewise::mixed();
    h["profile"]["schema"]["task"] = json!("ranking");
    h["profile"]["schema"]["group"] = json!("q");
    for (path, factor) in files.iter().zip([1., -1., 3.]) {
        write_fixture(
            path,
            &h.to_string(),
            (1..=24).map(|i| (i as f32 * factor) / 32.).collect(),
            None,
        )?;
    }
    let first = Predictor::load(&files[0], Backend::Cpu)?;
    let mean = Ensemble::load(&files)?;
    let rows = [
        Row::new(&[Some(3.), Some(1.), Some(4.)], &[Some("ab")]),
        Row::new(&[None, Some(3.), Some(-5.)], &[Some("foo")]),
        Row::new(&[Some(8.), None, None], &[Some("hello")]),
        Row::new(&[Some(10.), Some(3.), None], &[None]),
        Row::new(&[Some(-1.), Some(3.), Some(7.)], &[Some("foo")]),
    ];
    let dense = first.transform_batch(&rows)?;
    let csr = first.transform_sparse(&rows, 512)?;
    assert!(csr.row(4)?.is_empty());
    // Sparse batch prediction uses the same serial arithmetic with both
    // native and LibTorch models. Sort every mean outside the selector.
    let mut expected = mean
        .predict_sparse(&csr)?
        .into_iter()
        .enumerate()
        .map(|(index, p)| {
            let Prediction::Ranking { score } = p else {
                panic!()
            };
            RankedRow { index, score }
        })
        .collect::<Vec<_>>();
    expected.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let mut session = mean.rank_session(10)?;
    let capacity = session.buffer_bytes();
    for _ in 0..2 {
        assert_eq!(session.rank(&rows)?, expected);
        assert_eq!(session.rank_transformed(&dense)?, expected);
        assert_eq!(session.rank_sparse(&csr)?, expected);
        let bad = Row::new(rows[0].numeric, &[Some("bad\nkey")]);
        assert!(session.rank(&[rows[0], bad]).is_err());
        assert!(session.rank(&[]).is_err());
        assert!(session.rank(&vec![rows[0]; 65_537]).is_err());
        let wrong = DenseMatrix::from_flat(3, vec![0.; 6])?;
        assert!(session.rank_transformed(&wrong).is_err());
        assert!(session.rank_sparse(&wrong.to_sparse(128)?).is_err());
        assert_eq!(session.buffer_bytes(), capacity);
    }
    constant(&files[0], "regression", &[0.])?;
    assert!(Ensemble::load(&files[..1])?.rank_session(1).is_err());
    assert_eq!(session.rank(&rows)?, expected);
    Ok(())
}

#[test]
fn shortlist_uses_decoded_means_on_unlabeled_rows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let files = [p.join("one"), p.join("two")];
    let input = p.join("rows.csv");
    fs::write(&input, "g,item,x\na,\"a,b\",1\na,other,2\n")?;
    for task in ["binary", "regression", "multiclass"] {
        for (path, z) in files.iter().zip([-8., 2.]) {
            if task == "multiclass" {
                constant(path, task, &[z, 1., 0.])?;
            } else {
                constant(path, task, &[z])?;
            }
        }
        let mean = Ensemble::load(&files)?;
        assert!(mean.ranking_report(&input, 2, &[1]).is_err());
        let out = p.join(task);
        let result = mean.recommend_csv(&input, &out, 1, "g", "item", 1);
        if task == "multiclass" {
            assert!(result.is_err() && !out.exists());
            continue;
        }
        assert_eq!(result?, 1);
        let mut r = csv::Reader::from_path(&out)?;
        let row = r.records().next().unwrap()?;
        assert_eq!(&row[2], "a,b");
        let expected = match &mean.predict_batch(&[[Some(1.)]])?[0] {
            Prediction::Classification { probabilities, .. } => probabilities[1],
            Prediction::Regression { prediction } => *prediction,
            _ => unreachable!(),
        };
        assert_eq!(row[3].parse::<f64>()?, expected);
    }
    Ok(())
}
