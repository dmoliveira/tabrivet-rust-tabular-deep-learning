use super::*;
use crate::{
    config::{Model, Schema},
    data::{Batch, Scale},
};
use tch::Device;

fn predictor(
    task: Task,
    features: usize,
    width: usize,
    blocks: usize,
    classes: Option<usize>,
) -> Result<Predictor> {
    let profile = Profile {
        schema: Schema {
            classes,
            ..Schema::new(task, "y", (0..features).map(|i| format!("x{i}")).collect())
        },
        vocabularies: vec![],
        piecewise_edges: vec![],
        columns: (0..features)
            .map(|i| Scale {
                mean: i as f64 * 0.1,
                std: (i + 1) as f64,
            })
            .collect(),
        target: Scale { mean: 19., std: 8. },
        model: Model {
            width,
            blocks,
            ..Model::default()
        },
    };
    let net = Network::new(&profile, 42, Device::Cpu)?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("fixture.safetensors");
    let header = artifact::Header::new(profile, None);
    artifact::save(&path, &header, &net.weights, None, None)?;
    Predictor::load(&path, Backend::Cpu)
}

fn close(left: &Prediction, right: &Prediction) {
    match (left, right) {
        (Prediction::Regression { prediction: a }, Prediction::Regression { prediction: b }) => {
            assert!((a - b).abs() < 1e-4, "{a} != {b}");
        }
        (
            Prediction::Classification {
                prediction: a,
                probabilities: p,
            },
            Prediction::Classification {
                prediction: b,
                probabilities: q,
            },
        ) => {
            assert_eq!(a, b);
            assert_eq!(p.len(), q.len());
            for (x, y) in p.iter().zip(q) {
                assert!((x - y).abs() < 2e-6, "{x} != {y}");
            }
        }
        _ => panic!("prediction task changed"),
    }
}

fn check_embedding(model: &Predictor, row: &[Option<f32>]) -> Result<()> {
    let rows = [Row::new(row, &[])];
    let x = model.transform_sparse(&rows, 2048)?;
    let packed = model.embed_sparse(&x)?;
    let torch = model.embed_batch(&rows)?;
    let expected = model.predict_transformed(&model.transform_batch(&rows)?)?;
    assert_eq!(model.predict_embeddings(&torch)?, expected);
    close(&model.predict_embeddings(&packed)?[0], &expected[0]);
    assert_eq!(packed.shape(), torch.shape());
    for (&a, &b) in packed.as_flat().iter().zip(torch.as_flat()) {
        assert!((a - b).abs() < 1e-5 * (1. + b.abs()), "{a} != {b}");
    }
    Ok(())
}

#[test]
fn single_cpu_kernel_matches_csv_transform_and_libtorch() -> Result<()> {
    for (task, classes) in [
        (Task::Regression, None),
        (Task::Binary, None),
        (Task::Multiclass, Some(7)),
    ] {
        for (features, width, blocks) in [
            (1, 1, 0),
            (4, 32, 1),
            (13, 23, 8),
            (61, 64, 1),
            (128, 128, 1),
        ] {
            let model = predictor(task, features, width, blocks, classes)?;
            assert!(model.single.is_some());
            for missing in 0..5 {
                let row = (0..features)
                    .map(|i| {
                        ((i + missing) % 4 != 0 && missing != 4).then_some((i as f32 * 1.35).cos())
                    })
                    .collect::<Vec<_>>();
                let raw: Vec<_> = row.iter().map(|v| v.unwrap_or(f32::NAN)).collect();
                let mut csv = Batch::default();
                csv.append(model.profile(), &raw, 0.)?;
                let reference = metrics::decode(model.profile(), &model.net.logits(&csv)?);
                let one = model.predict(&row)?;
                let packed = model.single.as_ref().unwrap().score(&csv.x, 1)?;
                assert_eq!(one, metrics::decode(model.profile(), &packed));
                let sparse = model.transform_sparse(&[Row::new(&row, &[])], 2048)?;
                assert_eq!(model.predict_sparse(&sparse)?, std::slice::from_ref(&one));
                check_embedding(&model, &row)?;
                close(&one, &reference);
                assert_eq!(model.predict_batch(&[&row])?, [one]);
                close(&model.predict_batch(&[&row, &row])?[1], &reference);
            }
        }
    }
    Ok(())
}

#[test]
fn overlapping_sessions_share_large_cpu_weights_until_last_drop() -> Result<()> {
    let model = predictor(Task::Multiclass, 129, 32, 1, Some(3))?;
    let values = vec![Some(0.25); 129];
    let row = Row::new(&values, &[]);
    let sparse = model.transform_sparse(&[row], 2048)?;
    let expected = model.top_classes_sparse(&sparse, 3)?;
    let payload = model
        .net
        .weights
        .iter()
        .map(tch::Tensor::numel)
        .sum::<usize>()
        * size_of::<f32>();
    let live = || model.packed.lock().unwrap().strong_count();
    assert_eq!(live(), 0);
    let mut a = model.class_session(3)?;
    let mut b = model.class_session(1)?;
    assert_eq!(live(), 2);
    assert_eq!(a.packed_weight_bytes(), payload);
    assert_eq!(b.packed_weight_bytes(), payload);
    assert_eq!(a.top_classes(row)?, expected[0]);
    assert!(model.compact().is_none());
    drop(a);
    assert_eq!(live(), 1);
    assert_eq!(b.top_classes(row)?, &expected[0][..1]);
    drop(b);
    assert_eq!(live(), 0);
    let small = predictor(Task::Binary, 4, 16, 1, None)?;
    assert_eq!(small.class_session(1)?.packed_weight_bytes(), 0);
    Ok(())
}

#[test]
fn large_cpu_models_fall_back_to_libtorch() -> Result<()> {
    for (features, width, blocks, classes) in [
        (129, 32, 1, 3),
        (2, 129, 1, 3),
        (2, 32, 1, 129),
        (2, 128, 8, 3),
    ] {
        let model = predictor(Task::Multiclass, features, width, blocks, Some(classes))?;
        assert!(model.single.is_none());
        let row = vec![Some(0.25); features];
        let logits = model.score(&[&row])?;
        let sparse = model.transform_sparse(&[Row::new(&row, &[])], 2048)?;
        check_embedding(&model, &row)?;
        close(
            &model.predict_sparse(&sparse)?[0],
            &metrics::decode(model.profile(), &logits),
        );
        assert_eq!(
            model.predict(&row)?,
            metrics::decode(model.profile(), &logits)
        );
    }
    Ok(())
}

#[test]
fn large_cpu_calibration_uses_one_row_order_across_batches() -> Result<()> {
    let model = predictor(Task::Binary, 1, 129, 1, None)?;
    let tmp = tempfile::tempdir()?;
    let csv = tmp.path().join("cal.csv");
    std::fs::write(&csv, "x0,y\n0.25,0\n0.25,1\n")?;
    let cutoff = model.calibrate(&csv, 2, 60)?;
    let view = model.calibrated(&cutoff)?;
    let row = [Some(0.25)];
    let single = view.predict(&row)?;
    assert!(matches!(&single, super::Region::Classes { classes, .. } if classes == &[0, 1]));
    assert_eq!(view.predict_batch(&[row; 7])?, vec![single; 7]);
    Ok(())
}

#[test]
fn both_call_shapes_reject_invalid_rows_and_overflow() -> Result<()> {
    let mut model = predictor(Task::Binary, 2, 16, 1, None)?;
    let valid = &[None, Some(0.)][..];
    for x in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let bad = &[Some(x), None][..];
        assert!(model.predict(bad).is_err());
        assert!(model.predict_batch(&[valid, bad]).is_err());
    }
    assert!(model.predict(&[None]).is_err());
    assert!(model.predict_batch(&[valid, &[None]]).is_err());
    model.profile.columns[1].std = f64::MIN_POSITIVE;
    let overflow = &[None, Some(1.)][..];
    assert!(model.predict(overflow).is_err());
    assert!(model.predict_batch(&[valid, overflow]).is_err());
    assert!(
        model
            .transform_sparse(&[Row::new(overflow, &[])], 256)
            .is_err()
    );
    Ok(())
}
