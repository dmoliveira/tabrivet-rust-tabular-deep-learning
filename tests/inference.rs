//! Independent v1 fixture for both build modes. No trainer or download required.
use anyhow::Result;
use safetensors::{
    Dtype,
    tensor::{self, TensorView},
};
use std::{collections::HashMap, fs, path::Path};
use tabrivet::{Calibration, Predictor, Region, artifact, device::Backend, metrics::Prediction};

fn fixture(path: &Path) -> Result<()> {
    // Fixed bytes and digest keep the loader test independent of the writer.
    let header = r#"{"version":1,"profile":{"schema":{"task":"regression","target":"y","features":["x"],"classes":null},"model":{"width":2,"blocks":1},"columns":[{"mean":3.0,"std":2.0}],"target":{"mean":10.0,"std":2.0}},"progress":null}"#;
    let metadata = HashMap::from([
        ("tabrivet".to_owned(), header.to_owned()),
        (
            "sha256".to_owned(),
            "e9009ceb0ab29f4a4f6457315762c4a3d9a680e7a6f485aa4c92f8cd44936a72".to_owned(),
        ),
    ]);
    let tensors = [
        ("model.input.weight", vec![2, 2], vec![1., 2., 3., 4.]),
        ("model.input.bias", vec![2], vec![0.5, -1.]),
        ("model.block.0.weight", vec![2, 2], vec![0., 1., 1., 0.]),
        ("model.block.0.bias", vec![2], vec![0., 0.]),
        ("model.output.weight", vec![1, 2], vec![0.25, -0.5]),
        ("model.output.bias", vec![1], vec![1.]),
    ]
    .map(|(name, shape, data)| {
        (
            name,
            shape,
            data.into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
    });
    let mut views = Vec::new();
    for (name, shape, bytes) in &tensors {
        views.push((*name, TensorView::new(Dtype::F32, shape.clone(), bytes)?));
    }
    fs::write(path, tensor::serialize(views, Some(metadata))?)?;
    Ok(())
}

#[test]
fn scores_a_portable_model_with_missing_values_and_a_short_final_batch() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let predictor = Predictor::load(&path, Backend::Cpu)?;
    let rows = [[Some(5.)], [None], [Some(1.)]];
    // Scalar float64 evaluation of the two hidden units, residual and output.
    let expected = [10.65506726836, 9.54695138936, 12.04572315888];
    let batch = predictor.predict_batch(&rows)?;
    let csv = dir.path().join("input.csv");
    fs::write(&csv, "x,y\n5,10\nNA,9\n1,12\n")?;
    assert_eq!(predictor.evaluate(&csv, 2)?.rows(), 3);
    assert!(predictor.classification_report(&csv, 2).is_err());
    let stats = predictor.benchmark(&csv, 2, 5)?;
    assert_eq!((stats.rows, stats.batches), (15, 10));
    assert!(stats.p50_us <= stats.p95_us && stats.p95_us <= stats.p99_us);
    assert!(stats.rows_per_second > 0. && stats.rows_per_second.is_finite());
    assert!(predictor.benchmark(&csv, 2, 0).is_err());
    let output = dir.path().join("predictions.csv");
    assert_eq!(predictor.predict_csv(&csv, &output, 2)?, 3);
    let results = fs::read_to_string(output)?;
    let mut lines = results.lines().skip(1);
    for ((row, item), expected) in rows.iter().zip(batch).zip(expected) {
        let csv_value: f64 = lines.next().unwrap().parse()?;
        assert!((csv_value - expected).abs() < 2e-6);
        for prediction in [predictor.predict(row)?, item] {
            let Prediction::Regression { prediction } = prediction else {
                panic!("wrong task")
            };
            assert!((prediction - expected).abs() < 2e-6);
        }
    }
    Ok(())
}

#[test]
fn finite_sample_interval_uses_original_units_and_detects_reused_data() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let model = Predictor::load(&path, Backend::Cpu)?;
    let calibration = dir.path().join("calibration.csv");
    fs::write(&calibration, "x,y\n5,20\n5,10\n5,12\n5,11\n")?;
    assert!(model.calibrate(&calibration, 2, 90).is_err());
    // n=4, 60% requires the third residual: 12 - 10.655067...
    let cutoff = model.calibrate(&calibration, 3, 60)?;
    assert_eq!(cutoff.rows(), 4);
    assert!((cutoff.threshold() - 1.34493273164).abs() < 2e-6);
    let file = dir.path().join("radius.json");
    cutoff.save(&file)?;
    assert!(cutoff.save(&file).is_err());
    let loaded = Calibration::load(&file)?;
    assert_eq!(loaded, cutoff);
    let calibrated = model.calibrated(&loaded)?;
    let Region::Interval {
        prediction,
        lower,
        upper,
    } = calibrated.predict(&[Some(5.)])?
    else {
        panic!("expected interval")
    };
    assert!((upper - 12.).abs() < 2e-6);
    assert!((lower + upper - 2. * prediction).abs() < 1e-12);
    let test = dir.path().join("test.csv");
    fs::copy(&calibration, &test)?;
    assert!(calibrated.evaluate(&test, 2).is_err());
    fs::write(&test, "x,y\n5,8\n5,11\n5,15\n")?;
    let report = calibrated.evaluate(&test, 2)?;
    assert_eq!((report.covered, report.rows), (1, 3));
    assert!((report.mean_width.unwrap() - 2. * cutoff.threshold()).abs() < 1e-12);
    let mut bytes: serde_json::Value = serde_json::from_slice(&fs::read(&file)?)?;
    bytes["parameters"]["threshold"] = 42.into();
    fs::write(&file, serde_json::to_vec(&bytes)?)?;
    assert!(Calibration::load(&file).is_err());
    Ok(())
}

#[test]
fn refuses_damaged_weights_in_both_builds() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    fixture(&path)?;
    let mut bytes = fs::read(&path)?;
    let index = bytes.len() - 4;
    bytes[index] ^= 1;
    fs::write(&path, bytes)?;
    assert!(artifact::inspect(&path).is_err());
    assert!(Predictor::load(&path, Backend::Cpu).is_err());
    Ok(())
}

#[cfg(not(feature = "torch"))]
#[test]
fn standalone_is_shareable_and_never_claims_an_accelerator() -> Result<()> {
    fn shareable<T: Send + Sync>() {}
    shareable::<Predictor>();
    assert_eq!(Backend::Auto.resolve()?, Backend::Cpu);
    assert!(Backend::Mps.resolve().is_err());
    assert!(Backend::Cuda.resolve().is_err());
    Ok(())
}
