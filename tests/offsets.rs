#![cfg(feature = "train")]
use anyhow::Result;
use std::{fs, path::Path};
use tabrivet::{
    Backend, Config, Ensemble, FoldOptions, FoldOutputs, Metrics, PermutationOptions, Prediction,
    Predictor, Row, Schema, TargetTransform, Task, WeightedScores, data,
    train::{self, Options},
};

fn recipe(p: &Path) -> Result<Config> {
    let mut s = Schema::new(Task::Regression, "end", vec!["x".into()]);
    s.offset_column = Some("start".into());
    let mut c = Config::new(s, p.join("train.csv"), p.join("valid.csv"));
    c.training.epochs = 3;
    c.training.batch_size = 3;
    c.training.weight_column = Some("w".into());
    c.model.width = 8;
    fs::write(
        &c.data.train,
        "id,x,start,end,w\na,0,10,9,0.5\nb,1,20,21,1\nc,2,30,32,1\na,3,40,43,2\nb,4,50,50,0\nc,5,60,66,0.5\na,6,70,66,1\n",
    )?;
    fs::write(
        &c.data.validation,
        "id,x,start,end,w\nz,0,10,10,0.5\nz,1,20,21,1\nz,2,30,32,1.5\nz,3,40,43,2\n",
    )?;
    Ok(c)
}

fn value(pred: &Prediction) -> f64 {
    let Prediction::Regression { prediction } = pred else {
        panic!()
    };
    *prediction
}

// Compare by name: the direct correction and offset fits have different
// schemas and source hashes. Include AdamW moments and the selected weights.
fn same_tensors(expected: &Path, actual: &Path) -> Result<()> {
    let a = fs::read(expected)?;
    let b = fs::read(actual)?;
    let a = safetensors::SafeTensors::deserialize(&a)?;
    let b = safetensors::SafeTensors::deserialize(&b)?;
    assert_eq!(a.len(), b.len());
    let mut names = a.names();
    names.sort_unstable();
    for name in names {
        let left = a.tensor(name)?;
        let right = b.tensor(name)?;
        assert_eq!(left.dtype(), safetensors::Dtype::F32, "{name}");
        assert_eq!(left.dtype(), right.dtype(), "{name}");
        assert_eq!(left.shape(), right.shape(), "{name}");
        let left = left.data().as_chunks::<4>().0;
        let right = right.data().as_chunks::<4>().0;
        for (index, (&x, &y)) in left.iter().zip(right).enumerate() {
            assert!(
                x == y,
                "{} vs {}: {name}[{index}] differs: {:?} vs {:?}",
                expected.display(),
                actual.display(),
                f32::from_le_bytes(x),
                f32::from_le_bytes(y)
            );
        }
    }
    Ok(())
}

#[test]
fn shuffled_training_and_streaming_reconstruct_the_original_target() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let p = tmp.path();
    let c = recipe(p)?;
    let mut direct = c.clone();
    direct.schema.offset_column = None;
    direct.data.train = p.join("delta.csv");
    direct.data.validation = p.join("delta-validation.csv");
    fs::write(
        &direct.data.train,
        "x,end,w\n0,-1,0.5\n1,1,1\n2,2,1\n3,3,2\n4,0,0\n5,6,0.5\n6,-4,1\n",
    )?;
    fs::write(&direct.data.validation, "x,end\n0,0\n1,1\n2,2\n3,3\n")?;
    let baseline = train::train(&direct, &p.join("direct"), None, Options::default())?;
    let dir = p.join("aligned");
    train::train(
        &c,
        &dir,
        None,
        Options {
            max_steps: Some(2),
            ..Default::default()
        },
    )?;
    let report = train::resume(&dir, None, Options::default())?;
    let continuous = train::train(&c, &p.join("continuous"), None, Options::default())?;
    assert_eq!(report.updates, 9);
    same_tensors(&continuous.checkpoint, &report.checkpoint)?;
    assert_eq!(continuous.best, report.best);
    assert_eq!(continuous.last, report.last);
    same_tensors(&baseline.checkpoint, &continuous.checkpoint)?;
    assert_eq!(
        baseline.best.as_ref().unwrap().epoch,
        report.best.as_ref().unwrap().epoch
    );
    let m = Predictor::load(&report.best_model.unwrap(), Backend::Cpu)?;
    let d = Predictor::load(&baseline.best_model.unwrap(), Backend::Cpu)?;
    assert_eq!(m.profile().target, d.profile().target);
    assert_eq!(m.profile().schema.offset_column.as_deref(), Some("start"));
    let x = [[Some(0.)], [Some(1.)], [Some(2.)], [Some(3.)]];
    let rows = x.each_ref().map(|v| Row::new(v, &[]));
    let offsets = [10., 20., 30., 40.];
    let input = std::array::from_fn::<_, 4, _>(|i| (rows[i], offsets[i]));
    let result = m.predict_with_offsets(&input)?;
    // Isolate row pairing and reconstruction from training and checkpoint
    // selection. Keep the batch shape identical for both predictions.
    let zero = m.predict_with_offsets(&input.map(|(row, _)| (row, 0.)))?;
    let corrections = d.predict_batch(&x)?;
    let mut wrong = input;
    wrong.reverse();
    let reordered = m.predict_with_offsets(&wrong)?;
    for i in 0..4 {
        let reconstructed = offsets[i] + value(&zero[i]);
        assert_eq!(value(&result[i]), reconstructed);
        assert_eq!(value(&reordered[3 - i]), reconstructed);
        let single = value(&m.predict_with_offset(rows[i], offsets[i])?);
        assert_eq!(
            single,
            offsets[i] + value(&m.predict_with_offset(rows[i], 0.)?)
        );
        let estimate = offsets[i] + value(&corrections[i]);
        assert_eq!(value(&result[i]), estimate);
        assert_eq!(value(&reordered[3 - i]), estimate);
        assert_eq!(single, offsets[i] + value(&d.predict(&x[i])?));
        assert_ne!(
            value(&m.predict_with_offset(rows[i], offsets[3 - i])?),
            estimate
        );
    }
    assert!(m.predict(&x[0]).is_err());
    assert!(m.predict_batch(&x).is_err());
    assert!(m.predict_with_offset(rows[0], f64::INFINITY).is_err());
    // Compare the two CSV paths with the same uneven batches: LibTorch
    // can choose different matrix reductions for one and four rows.
    let mut reference = WeightedScores::regression();
    let mut weighted = WeightedScores::regression();
    let out = p.join("served.csv");
    let delta = p.join("changes.csv");
    m.predict_csv(&c.data.validation, &out, 3)?;
    d.predict_csv(&direct.data.validation, &delta, 3)?;
    let served = fs::read_to_string(&out)?;
    let changes = fs::read_to_string(&delta)?;
    assert_eq!(served.lines().count(), 5);
    for (i, (row, change)) in served.lines().zip(changes.lines()).skip(1).enumerate() {
        let y = offsets[i] + i as f64;
        let estimate = offsets[i] + change.parse::<f64>()?;
        assert_eq!(estimate, row.parse::<f64>()?);
        reference.push(y, estimate, 1.)?;
        weighted.push(y, estimate, (i + 1) as f64 / 2.)?;
    }
    let expected = reference.finish()?.metrics;
    let actual = m.evaluate(&c.data.validation, 3)?;
    let Metrics::Regression { rmse, mae, r2, .. } = actual else {
        panic!()
    };
    let Metrics::Regression {
        rmse: r,
        mae: a,
        r2: q,
        ..
    } = expected
    else {
        panic!()
    };
    assert!(
        (rmse - r).abs() < 1e-10
            && (mae - a).abs() < 1e-10
            && (r2.unwrap() - q.unwrap()).abs() < 1e-10
    );
    assert_eq!(actual, report.best.unwrap().metrics);
    assert_eq!(actual, m.importance(&c.data.validation, 3)?.baseline);
    assert_eq!(
        actual,
        m.permutation_importance(&c.data.validation, 3, PermutationOptions::default())?
            .baseline
    );
    assert_eq!(
        m.evaluate_weighted(&c.data.validation, "w", 3)?,
        weighted.finish()?
    );
    for invalid in [
        "x\n1\n",
        "x,start,start\n1,10,10\n",
        "x,start\n0,10\n1,\n",
        "x,start\n0,NaN\n",
        "x,start\n1,inf\n",
    ] {
        let path = p.join("bad.csv");
        fs::write(&path, invalid)?;
        let out = p.join("bad-output.csv");
        assert!(m.predict_csv(&path, &out, 1).is_err() && !out.exists());
    }
    Ok(())
}

#[test]
fn independent_and_shared_members_add_each_start_once() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let p = tmp.path();
    let mut c = recipe(p)?;
    let x = [[Some(0.)], [Some(1.)], [Some(2.)], [Some(3.)]];
    let input = std::array::from_fn::<_, 4, _>(|i| (Row::new(&x[i], &[]), (i + 1) as f64 * 10.));
    let mut paths = vec![];
    let mut means = [0.; 4];
    for seed in [2, 7] {
        c.training.seed = seed;
        let fit = train::train(&c, &p.join(format!("seed{seed}")), None, Options::default())?;
        let file = fit.best_model.unwrap();
        let model = Predictor::load(&file, Backend::Cpu)?;
        let zeros = input.map(|(r, _)| (r, 0.));
        for (mean, correction) in means.iter_mut().zip(model.predict_with_offsets(&zeros)?) {
            *mean += value(&correction) / 2.;
        }
        paths.push(file);
    }
    for (i, models) in [Ensemble::load(&paths)?, Ensemble::stream(&paths)?]
        .into_iter()
        .enumerate()
    {
        let values = models.predict_with_offsets(&input)?;
        assert!(models.predict_batch(&x).is_err());
        for j in 0..4 {
            assert_eq!(value(&values[j]), input[j].1 + means[j]);
        }
        let csv = p.join(format!("ensemble{i}.csv"));
        models.predict_csv(&c.data.validation, &csv, 4)?;
        for (row, prediction) in fs::read_to_string(&csv)?.lines().skip(1).zip(&values) {
            assert_eq!(row.parse::<f64>()?, value(prediction));
        }
    }
    #[cfg(not(feature = "torch"))]
    {
        c.model.shared_members = 3;
        let model = tabrivet::fit(&c, p.join("shared"))?;
        let output = model.predict_with_offsets(&input)?;
        let mut sum = [0.; 4];
        for j in 0..3 {
            for (s, member) in sum
                .iter_mut()
                .zip(model.predict_member_with_offsets(j, &input)?)
            {
                *s += value(&member);
            }
        }
        for (given, expected) in output.iter().zip(sum) {
            assert!((value(given) - expected / 3.).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn offset_validation_precision_and_constant_corrections() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut c = recipe(tmp.path())?;
    for name in ["x", "end", "w", ""] {
        c.schema.offset_column = Some(name.into());
        assert!(c.validate().is_err());
    }
    c.schema.offset_column = Some("start".into());
    c.schema.target_transform = TargetTransform::Log1p;
    assert!(c.validate().is_err());
    c.schema.target_transform = TargetTransform::Identity;
    fs::write(
        &c.data.train,
        "x,start,end,w\n0,100000000,100000001,1\n1,100000000,100000001,1\n",
    )?;
    assert_eq!(data::inspect(&c)?.profile.target.mean, 1.);
    fs::write(&c.data.train, "x,start,end,w\n0,12,12,1\n1,12,12,1\n")?;
    assert_eq!(data::inspect(&c)?.profile.target.mean, 0.);
    fs::write(&c.data.validation, "x,end\n0,0\n")?;
    assert!(data::inspect(&c).is_err());
    Ok(())
}

#[test]
fn held_predictions_retain_the_offset_of_each_original_record() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let c = recipe(tmp.path())?;
    assert!(data::CsvFolds::from_config(&c, Some("start"), 3, 42).is_err());
    let opts = FoldOptions {
        group: Some("id"),
        folds: 3,
        split_seed: 42,
        weight_column: Some("w"),
    };
    let report = opts.run_with(
        &c,
        &tmp.path().join("cv"),
        FoldOutputs {
            equal_groups: false,
            out_of_fold: true,
        },
        None,
    )?;
    let csv = fs::read_to_string(report.out_of_fold.unwrap().path)?;
    assert_eq!(csv.lines().count(), 8);
    for (i, row) in csv.lines().skip(1).enumerate() {
        let fields: Vec<_> = row.split(',').collect();
        let model = Predictor::load(
            &report.folds[fields[1].parse::<usize>()?].model,
            Backend::Cpu,
        )?;
        let pred =
            model.predict_with_offset(Row::new(&[Some(i as f32)], &[]), 10. * (i + 1) as f64)?;
        assert!((fields[2].parse::<f64>()? - value(&pred)).abs() < 1e-4);
    }
    Ok(())
}
