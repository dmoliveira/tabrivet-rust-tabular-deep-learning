//! The two-worker, full-file path still scores one member at a time.
//! Use those answers to check row scratch, including the last short shard.
use super::*;
use serde_json::json;
use std::collections::BTreeMap;
use tabrivet::ClassScore;

fn mixed(path: &Path, width: usize, columns: usize) -> Result<()> {
    let levels = (0..columns - 4)
        .map(|i| (format!("k{i:03}"), i + 2))
        .collect::<BTreeMap<_, _>>();
    let header = json!({"version":1,"progress":null,"profile":{
        "schema":{"task":"multiclass","target":"y","features":["x"],
            "categorical":["key"],"classes":4},
        "model":{"width":width,"blocks":1,"shared_members":2},
        "columns":[{"mean":3.0,"std":7.0}],
        "vocabularies":[{"levels":levels,"width":columns-2}],
        "target":{"mean":0.,"std":1.}
    }});
    classifier(path, width, columns, &header)
}

fn classifier(path: &Path, width: usize, columns: usize, header: &serde_json::Value) -> Result<()> {
    let weights = |len: usize, step: usize| {
        (0..len)
            .map(|i| ((i * step % 131) as f32 - 65.) / 317.)
            .collect()
    };
    write_layers(
        path,
        &header.to_string(),
        [
            (
                "model.input.weight",
                vec![width, columns],
                weights(width * columns, 7),
            ),
            ("model.input.bias", vec![width], weights(width, 23)),
            (
                "model.block.0.weight",
                vec![width, width],
                weights(width * width, 31),
            ),
            ("model.block.0.bias", vec![width], weights(width, 17)),
            (
                "model.head.0.weight",
                vec![4, width],
                weights(4 * width, 43),
            ),
            ("model.head.0.bias", vec![4], vec![1., -2., 0.25, -1.]),
            (
                "model.head.1.weight",
                vec![4, width],
                weights(4 * width, 59),
            ),
            ("model.head.1.bias", vec![4], vec![-1., 3., 0.5, 1.]),
            (
                "model.input_factors",
                vec![2, columns],
                weights(2 * columns, 67),
            ),
        ],
        None,
    )
}

fn bits(values: &[Prediction]) -> Vec<(usize, Vec<u64>)> {
    values
        .iter()
        .map(|value| {
            let Prediction::Classification {
                prediction,
                probabilities,
            } = value
            else {
                panic!("expected a classifier")
            };
            (
                *prediction,
                probabilities.iter().map(|p| p.to_bits()).collect(),
            )
        })
        .collect()
}

fn ranks(values: &[Vec<ClassScore>]) -> Vec<Vec<(usize, u64)>> {
    values
        .iter()
        .map(|list| {
            list.iter()
                .map(|s| (s.class, s.probability.to_bits()))
                .collect()
        })
        .collect()
}

#[test]
fn request_local_scratch_matches_parallel_heads_across_both_inline_limits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("mixed.safetensors");
    let cal = dir.path().join("cal.csv");
    fs::write(&cal, "x,key,y\n3,k000,3\n-1,,2\n,k001,3\n5,absent,2\n")?;
    for (width, columns) in [(17, 6), (48, 114), (128, 256), (129, 257)] {
        mixed(&path, width, columns)?;
        let serial = Predictor::load(&path, Backend::Cpu)?;
        let parallel = Predictor::load(&path, Backend::Cpu)?.with_threads(2)?;
        let last = format!("k{:03}", columns - 5);
        let keys = [Some(last.as_str())];
        let pattern = [
            Row::new(&[None], &[None]),
            Row::new(&[Some(3.)], &[Some("unseen")]),
            Row::new(&[Some(-11.5)], &keys),
            Row::new(&[Some(0.25)], &[Some("k000")]),
        ];
        let rows: Vec<_> = pattern.into_iter().cycle().take(65).collect();
        let dense = parallel.transform_batch(&rows)?;
        let sparse = parallel.transform_sparse(&rows, 8192)?;
        assert_eq!(dense.shape(), (65, columns));
        assert!(sparse.row(1)?.is_empty());
        let raw = bits(&parallel.predict_transformed(&dense)?);
        assert_ne!(raw[0], raw[1]);
        assert_eq!(bits(&serial.predict_sparse(&sparse)?), raw);
        if width == 48 || columns == 257 {
            let lists = parallel.top_classes_sparse(&sparse, 1)?;
            crate::class_session::routes(serial.class_session(1)?, &rows, &dense, &sparse, &lists)?;
            for n in [63, 64, 65] {
                assert_eq!(
                    ranks(&serial.top_classes_batch(&rows[..n], 1)?),
                    ranks(&lists[..n])
                );
                assert_eq!(
                    ranks(&parallel.top_classes_batch(&rows[..n], 1)?),
                    ranks(&lists[..n])
                );
            }
        }
        for j in 0..2 {
            assert_eq!(
                bits(&serial.predict_member_batch(j, &rows)?),
                bits(&parallel.predict_member_batch(j, &rows)?)
            );
        }
        let (t, _) = parallel.fit_temperature(&cal, 2)?;
        assert_ne!(t.value(), 1.);
        let scaled = parallel.temperature_scaled(&t)?;
        let expected = bits(&scaled.predict_sparse(&sparse)?);
        assert_eq!(
            bits(&serial.temperature_scaled(&t)?.predict_transformed(&dense)?),
            expected
        );
        for n in [1, 2, 31, 32, 63, 64, 65] {
            assert_eq!(bits(&parallel.predict_mixed_batch(&rows[..n])?), raw[..n]);
            assert_eq!(bits(&scaled.predict_batch(&rows[..n])?), expected[..n]);
        }
        std::thread::scope(|scope| {
            let tasks: Vec<_> = (1..=4)
                .map(|k| {
                    let oracle = ranks(&scaled.top_classes_sparse(&sparse, k)?);
                    let local = serial.temperature_scaled(&t)?;
                    let (rows, dense, sparse) = (&rows, &dense, &sparse);
                    Ok(scope.spawn(move || -> Result<()> {
                        let expected = local.top_classes_sparse(sparse, k)?;
                        crate::class_session::routes(
                            local.class_session(k)?,
                            rows,
                            dense,
                            sparse,
                            &expected,
                        )?;
                        assert_eq!(ranks(&local.top_classes_batch(rows, k)?), oracle);
                        assert_eq!(ranks(&local.top_classes_transformed(dense, k)?), oracle);
                        assert_eq!(ranks(&expected), oracle);
                        for i in 0..4 {
                            assert_eq!(ranks(&[local.top_classes(rows[i], k)?])[0], oracle[i]);
                        }
                        Ok(())
                    }))
                })
                .collect::<Result<_>>()?;
            for task in tasks {
                task.join().unwrap()?;
            }
            Ok::<_, anyhow::Error>(())
        })?;
    }
    Ok(())
}

#[test]
fn mixed_shared_inputs_match_dense_at_numeric_and_category_limits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("many.safetensors");
    for (numeric, fields) in [(256, 32), (257, 32), (256, 33)] {
        // 127 numbers plus flags. Give x0 three or four fitted ramps.
        let bins = numeric - 253;
        let columns = numeric + 4 + 3 * (fields - 1);
        let names =
            |prefix: &str, n: usize| (0..n).map(|i| format!("{prefix}{i}")).collect::<Vec<_>>();
        let mut vocab = vec![json!({"levels":{"kept":2,"pooled":1},"width":3}); fields];
        vocab[0] = json!({"levels":{},"width":4,"hash_ids":[0,2,3,1]});
        let header = json!({"version":1,"progress":null,"profile":{
            "schema":{"task":"multiclass","target":"y","classes":4,"features":names("x",127),
                "categorical":names("c",fields),"min_frequency":2,
                "piecewise_bins":{"x0":bins},"hash_buckets":{"c0":4}},
            "model":{"width":16,"blocks":1,"shared_members":2},
            "columns":vec![json!({"mean":0.,"std":1.});127],
            "piecewise_edges":[{"feature":0,"edges":(0..=bins).collect::<Vec<_>>()}],
            "vocabularies":vocab,"target":{"mean":0.,"std":1.}
        }});
        classifier(&path, 16, columns, &header)?;
        let model = Predictor::load(&path, Backend::Cpu)?;
        let pool = Predictor::load(&path, Backend::Cpu)?.with_threads(2)?;
        assert_eq!(model.profile().numeric_width(), numeric);
        let mut numbers = [Some(0.); 127];
        numbers[0] = Some(1.5);
        numbers[126] = Some(-0.75);
        let mut active = vec![Some("kept"); fields];
        active[0] = Some("ab");
        let mut unseen = vec![Some("new"); fields];
        unseen[0] = Some("foo");
        let mut pooled = vec![Some("pooled"); fields];
        pooled[0] = Some("hello");
        pooled[1] = Some("unknown"); // later IDs must retain their absolute offsets
        let missing = vec![None; fields];
        let pattern = [
            Row::new(&numbers, &active),
            Row::new(&[Some(0.); 127], &unseen),
            Row::new(&[None; 127], &missing),
            Row::new(&numbers, &pooled),
        ];
        let rows: Vec<_> = pattern.into_iter().cycle().take(65).collect();
        let dense = model.transform_batch(&rows)?;
        let csr = model.transform_sparse(&rows, 1 << 20)?;
        assert!(csr.row(1)?.is_empty());
        assert_eq!(csr.row(0)?.last().unwrap().0 as usize, columns - 1);
        assert_eq!(csr.row(3)?.last().unwrap().0 as usize, columns - 2);
        let expected = bits(&pool.predict_transformed(&dense)?);
        let ranked = ranks(&pool.top_classes_sparse(&csr, 3)?);
        assert_ne!(expected[0], expected[3]);
        for (i, row) in pattern.into_iter().enumerate() {
            assert_eq!(
                bits(&[model.predict_mixed(row.numeric, row.categorical)?])[0],
                expected[i]
            );
            assert_eq!(ranks(&[model.top_classes(row, 3)?])[0], ranked[i]);
        }
        for n in [63, 64, 65] {
            for m in [&model, &pool] {
                assert_eq!(bits(&m.predict_mixed_batch(&rows[..n])?), expected[..n]);
                assert_eq!(ranks(&m.top_classes_batch(&rows[..n], 3)?), ranked[..n]);
            }
        }
        for j in 0..2 {
            assert_eq!(
                bits(&model.predict_member_batch(j, &rows)?),
                bits(&pool.predict_member_batch(j, &rows)?)
            );
        }
    }
    Ok(())
}

#[test]
fn categories_only_validate_every_row_even_after_an_earlier_projection_error() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("categories.safetensors");
    let levels = (0..251)
        .map(|i| (format!("k{i:03}"), i + 2))
        .collect::<BTreeMap<_, _>>();
    let header = json!({"version":1,"progress":null,"profile":{
        "schema":{"task":"regression","target":"y","features":[],
            "categorical":["key","code"],"hash_buckets":{"code":4},"min_frequency":2},
        "model":{"width":1,"blocks":0,"shared_members":2},
        "columns":[],"vocabularies":[{"levels":levels,"width":253},
            {"levels":{},"width":4,"hash_ids":[0,2,3,1]}],
        "target":{"mean":-4.,"std":2.}
    }});
    let mut factors = vec![1.; 514];
    factors[257 + 2] = f32::MAX;
    write_layers(
        &path,
        &header.to_string(),
        [
            ("model.input.weight", vec![1, 257], vec![2.; 257]),
            ("model.input.bias", vec![1], vec![0.]),
            ("model.head.0.weight", vec![1, 1], vec![1.]),
            ("model.head.0.bias", vec![1], vec![-1.]),
            ("model.head.1.weight", vec![1, 1], vec![2.]),
            ("model.head.1.bias", vec![1], vec![1.]),
            ("model.input_factors", vec![2, 257], factors),
        ],
        None,
    )?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let rows = [
        Row::new(&[], &[Some("k250"), None]),
        Row::new(&[], &[Some("other"), Some("foo")]),
    ];
    let expected = model.predict_transformed(&model.transform_batch(&rows)?)?;
    assert_eq!(model.predict_mixed_batch(&rows)?, expected);
    assert_eq!(
        model.predict_mixed(&[], rows[1].categorical)?,
        Prediction::Regression { prediction: -4. }
    );
    let overflow = Row::new(&[], &[Some("k000"), None]);
    assert!(
        model
            .predict_mixed_batch(&[overflow])
            .unwrap_err()
            .to_string()
            .contains("non-finite model")
    );
    for (bad, error) in [
        (
            Row::new(&[], &[None, Some("bad\nkey")]),
            "row 2: invalid hashed input",
        ),
        (Row::new(&[], &[None]), "row 2 category count"),
        (Row::new(&[None], &[None, None]), "row 2 width"),
    ] {
        for err in [
            model.predict_mixed_batch(&[overflow, bad]).unwrap_err(),
            model.predict_member_batch(1, &[overflow, bad]).unwrap_err(),
        ] {
            assert!(err.to_string().contains(error), "{err}");
        }
    }
    Ok(())
}

#[test]
fn factor_underflow_preserves_negative_zero_and_bad_rows_precede_overflow() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("zero.safetensors");
    let header = r#"{"version":1,"profile":{"schema":{"task":"regression","target":"y","features":["x"]},"model":{"width":1,"blocks":0,"shared_members":2},"columns":[{"mean":0.0,"std":1.0}],"target":{"mean":-0.0,"std":1.0}},"progress":null}"#;
    write_layers(
        &path,
        header,
        [
            ("model.input.weight", vec![1, 2], vec![1., 0.]),
            ("model.input.bias", vec![1], vec![-0.]),
            ("model.head.0.weight", vec![1, 1], vec![1.]),
            ("model.head.0.bias", vec![1], vec![-0.]),
            ("model.head.1.weight", vec![1, 1], vec![1.]),
            ("model.head.1.bias", vec![1], vec![-0.]),
            ("model.input_factors", vec![2, 2], vec![0.25, 1., 0.125, 1.]),
        ],
        None,
    )?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let raw = [[Some(f32::from_bits(1))], [Some(-0.)]];
    let rows = raw.each_ref().map(|r| Row::new(r, &[]));
    let csr = model.transform_sparse(&rows, 128)?;
    assert_eq!(csr.row(0)?.len(), 1);
    assert!(csr.row(1)?.is_empty());
    for p in model
        .predict_batch(&raw)?
        .into_iter()
        .chain(model.predict_sparse(&csr)?)
        .chain([model.predict(&raw[0])?])
    {
        let Prediction::Regression { prediction } = p else {
            unreachable!()
        };
        assert_eq!(prediction.to_bits(), (-0_f64).to_bits());
    }
    super::fixture(&path, vec![1., 1., f32::MAX, 1., 1., 1.], None)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let bad = Row::new(&[Some(9.)], &[]);
    let other = Row::new(&[Some(f32::NAN)], &[]);
    assert!(
        model
            .predict_mixed_batch(&[bad])
            .unwrap_err()
            .to_string()
            .contains("non-finite model")
    );
    assert!(model.top_classes(bad, 1).is_err());
    for err in [
        model.predict_mixed_batch(&[bad, other]).unwrap_err(),
        model.top_classes_batch(&[bad, other], 1).unwrap_err(),
        model.predict_member_batch(1, &[bad, other]).unwrap_err(),
    ] {
        assert!(
            err.to_string().contains("non-finite input in row 2"),
            "{err}"
        );
    }
    assert!(model.predict_batch(&[[Some(3.)]]).is_ok());
    Ok(())
}
