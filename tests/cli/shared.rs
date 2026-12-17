use super::*;
use tabrivet::{Config, Row};

#[test]
fn zero_mass_batches_and_previous_checkpoint_recovery_keep_the_shared_fit() -> Result<()> {
    check_zero_weight_batches(3)
}

#[test]
fn history_blends_the_shared_mean_even_for_a_short_last_batch() -> Result<()> {
    check_history_blend(3)
}

#[test]
fn shared_temperature_uses_the_mean_across_cli_commands() -> Result<()> {
    check_temperature("shared.yaml", 2)
}

// A transpose preserves the payload length and checksum. Every checkpoint
// group must validate its own shapes before returning any model bytes.
fn check_transposes(file: &Path, output: &Path) -> Result<()> {
    let bytes = fs::read(file)?;
    let n = u64::from_le_bytes(bytes[..8].try_into()?) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + n])?;
    for name in [
        "model.input_factors",
        "adam.first.head.1.weight",
        "adam.second.input_factors",
        "best.head.2.weight",
    ] {
        let mut wrong = header.clone();
        let shape = wrong[name]["shape"].as_array_mut().unwrap();
        assert_ne!(shape[0], shape[1]);
        shape.swap(0, 1);
        let mut raw = serde_json::to_vec(&wrong)?;
        raw.resize(raw.len().next_multiple_of(8), b' ');
        let mut changed = (raw.len() as u64).to_le_bytes().to_vec();
        changed.extend(raw);
        changed.extend_from_slice(&bytes[8 + n..]);
        fs::write(output, changed)?;
        let err = artifact::inspect(output).unwrap_err().to_string();
        assert!(err.contains("shape") && err.contains(name), "{err}");
    }
    Ok(())
}

#[test]
fn joint_fit_resumes_all_moments_and_selects_the_mean_on_validation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let mut config = Config::load(Path::new("examples/iris/shared.yaml"))?;
    config.training.epochs = 5;
    config.training.patience = 0;
    config.training.dropout = 0.25;
    config.training.clip_norm = Some(0.1);
    config.training.class_weights = Some(vec![1., 2., 3.]);
    config.write_new(&path.join("joint.yaml"))?;
    let full = run(path, &["train", "joint.yaml", "--run", "full"])?;
    let pause = run(
        path,
        &["train", "joint.yaml", "--run", "part", "--max-steps", "8"],
    )?;
    assert_eq!(pause["completed_epochs"], 1);
    assert_eq!(pause["rows_in_epoch"], 32);
    check_transposes(
        &path.join("part/latest.safetensors"),
        &path.join("invalid.safetensors"),
    )?;
    let end = run(path, &["resume", "part"])?;
    assert_eq!(end["updates"], 30);
    assert_eq!(end["best"], full["best"]);
    for file in ["latest.safetensors", "best.safetensors"] {
        same_tensors(&path.join("full").join(file), &path.join("part").join(file))?;
    }
    let file = "part/best.safetensors";
    let input = config.data.validation.to_str().unwrap();
    assert_eq!(
        run(path, &["evaluate", file, input, "--batch-size", "7"])?,
        full["best"]["metrics"]
    );
    let predict = |output: &str, member: Option<&str>| {
        let mut args = vec!["predict", file, input, "-o", output, "--batch-size", "11"];
        if let Some(j) = member {
            args.extend(["--member", j]);
        }
        run(path, &args)
    };
    assert_eq!(predict("mean.csv", None)?["rows"], 30);
    let read = |name: &str| -> Result<Vec<Vec<f64>>> {
        csv::Reader::from_path(path.join(name))?
            .deserialize()
            .collect::<Result<_, _>>()
            .map_err(Into::into)
    };
    let mean = read("mean.csv")?;
    let detailed = run(
        path,
        &[
            "evaluate",
            file,
            input,
            "--detailed",
            "--reliability",
            "bands.svg",
        ],
    )?;
    let grouped = run(
        path,
        &[
            "evaluate",
            file,
            input,
            "--group-by",
            "petal_width",
            "--batch-size",
            "7",
            "--group-chart",
            "groups.svg",
        ],
    )?;
    assert_eq!(grouped["overall"], detailed);
    assert_eq!(detailed["log_loss"], full["best"]["metrics"]["log_loss"]);
    let mut expected = tabrivet::GroupedClassificationScores::new(3)?;
    for (row, record) in mean.iter().zip(csv::Reader::from_path(input)?.records()) {
        let record = record?;
        expected.push_probabilities_f64(&record[3], record[4].parse()?, &row[1..])?;
    }
    let expected = expected.finish()?;
    assert_eq!(grouped, serde_json::to_value(&expected)?);
    assert_eq!(
        fs::read_to_string(path.join("bands.svg"))?,
        expected.overall.reliability_svg()?
    );
    assert_eq!(
        fs::read_to_string(path.join("groups.svg"))?,
        expected.loss_svg()?
    );
    reject(
        path,
        &["evaluate", file, input, "--review-percent", "50"],
        "binary classifier",
    )?;
    run(
        path,
        &["predict", file, input, "--top-k", "2", "-o", "top.csv"],
    )?;
    let top = read("top.csv")?;
    assert_eq!(top.len(), mean.len());
    for (row, ranks) in mean.iter().zip(top) {
        let labels = tabrivet::ranking::top_k(&row[1..], 2)?;
        assert_eq!(
            ranks,
            labels
                .iter()
                .flat_map(|&i| [i as f64, row[1 + i]])
                .collect::<Vec<_>>()
        );
    }
    let mut predictions = vec![];
    for j in 0..3 {
        let output = format!("head-{j}.csv");
        let report = predict(&output, Some(&j.to_string()))?;
        assert_eq!(report["member"], j);
        assert_eq!(report["shared_members"], 3);
        predictions.push(read(&output)?);
    }
    assert_ne!(predictions[0], predictions[1]);
    for (i, row) in mean.iter().enumerate() {
        for (j, &p) in row.iter().enumerate().skip(1) {
            let sum: f64 = predictions.iter().map(|head| head[i][j]).sum();
            assert_eq!(p, sum / 3.);
        }
    }
    reject(
        path,
        &["predict", file, input, "-o", "bad.csv", "--member", "3"],
        "zero-based",
    )?;
    assert!(!path.join("bad.csv").exists());
    let warm = run(
        path,
        &[
            "train",
            "joint.yaml",
            "--run",
            "warm",
            "--from",
            file,
            "--max-steps",
            "1",
        ],
    )?;
    assert_eq!(warm["updates"], 1);
    config.model.shared_members = 1;
    config.write_new(&path.join("single.yaml"))?;
    assert!(
        !exec(
            path,
            &["train", "single.yaml", "--run", "bad", "--from", file]
        )?
        .status
        .success()
    );
    assert!(!path.join("bad").exists());
    Ok(())
}

#[test]
fn shared_regression_uses_restored_values_for_mixed_dense_and_sparse_inputs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut config = Config::load(Path::new("examples/mpg/regression.yaml"))?;
    config.model.shared_members = 4;
    config.schema.piecewise_bins.insert("weight".into(), 5);
    config.training.epochs = 2;
    config.training.huber_cutoff = Some(2.);
    let model = tabrivet::fit(&config, dir.path().join("mixed"))?;
    assert!(
        model
            .fit_temperature(&config.data.validation, 32)
            .unwrap_err()
            .to_string()
            .contains("requires a classifier")
    );
    assert!(!model.profile().piecewise_edges.is_empty());
    let row = Row::new(
        &[
            Some(4.),
            Some(105.),
            None,
            Some(2200.),
            Some(15.),
            Some(80.),
        ],
        &[Some("2")],
    );
    let rows = [row, Row::new(&[None; 6], &[Some("unknown")])];
    let mean = model.predict_mixed_batch(&rows)?;
    let dense = model.transform_batch(&rows)?;
    let sparse = model.transform_sparse(&rows, 512)?;
    assert_eq!(mean, model.predict_transformed(&dense)?);
    assert_eq!(mean, model.predict_sparse(&sparse)?);
    assert_eq!(mean[0], model.predict_mixed(row.numeric, row.categorical)?);
    let mut sums = [0.; 2];
    for j in 0..4 {
        for (s, value) in sums.iter_mut().zip(model.predict_member_batch(j, &rows)?) {
            let Prediction::Regression { prediction } = value else {
                unreachable!()
            };
            *s += prediction;
        }
    }
    for (prediction, sum) in mean.iter().zip(sums) {
        assert_eq!(
            prediction,
            &Prediction::Regression {
                prediction: sum / 4.
            }
        );
    }
    Ok(())
}
