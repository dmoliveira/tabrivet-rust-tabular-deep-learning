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
        if width == 48 {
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
