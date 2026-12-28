use super::*;
use crate::{
    Schema,
    config::Model,
    data::{
        Scale,
        multi_binary::{Cells, Target},
    },
    model::initialize_outputs,
};

#[test]
fn weighted_masked_gradient_matches_finite_differences_across_shards() -> Result<()> {
    let scale = Scale { mean: 0., std: 1. };
    let profile = Profile {
        schema: Schema::new(Task::Binary, "a", vec!["x".into()]),
        model: Model {
            width: 3,
            blocks: 1,
            ..Default::default()
        },
        columns: vec![scale],
        vocabularies: vec![],
        piecewise_edges: vec![],
        target: scale,
    };
    let targets = [("a", 1.), ("b", 0.25), ("c", 2.), ("d", 1.)].map(|(s, weight)| Target {
        name: s.to_owned(),
        mask: None,
        weight,
    });
    let mut labels = Vec::new();
    let mut batch = Batch::default();
    for i in 0..259 {
        let x = (i % 19) as f32 / 10. - 0.9;
        batch.x.extend([x, 0.]);
        batch.y.push(0.);
        batch.weights.push((i % 5) as f32);
        labels.extend([
            (i >= 65).then_some(x > 0.),
            (i % 3 != 0).then_some(x < -0.3),
            (i % 7 == 0).then_some(i % 2 == 0),
            None,
        ]);
    }
    let settings = Training::default();
    let step = TrainingStep::masked(
        &settings,
        0,
        Cells::new(&labels, &batch.weights, &targets).unwrap(),
    );
    let weights: Vec<_> = initialize_outputs(&profile, 7, 4).map(|(_, v)| v).collect();
    let mut net = Trainer::load(weights.clone(), 4)?;
    let loss = net.backward(&profile, &batch, step)?.value()?;
    assert_eq!(net.workers.len(), 4);
    let gradients = net.workers[0].gradients.clone();
    let mut serial = Trainer::load(weights, 1)?;
    let single = serial.backward(&profile, &batch, step)?.value()?;
    assert!((single - loss).abs() < 1e-6);
    for (&a, &b) in gradients
        .iter()
        .flatten()
        .zip(serial.workers[0].gradients.iter().flatten())
    {
        assert!((a - b).abs() < 1e-6);
    }
    assert_eq!(&gradients[4][9..], &[0.; 3]);
    assert_eq!(gradients[5][3], 0.);
    assert!(gradients[5][..3].iter().all(|g| g.abs() > 1e-5));
    // Independent scalar objective on the inference implementation. Logits
    // here are small enough to evaluate the exponential directly in f64.
    let reference = |net: &Trainer| -> Result<f64> {
        let logits = net.scorer().logits(&batch)?;
        let (mut total, mut mass) = (0., 0.);
        for (i, label) in labels.iter().enumerate() {
            if let Some(y) = label {
                let w = f64::from(batch.weights[i / 4]) * f64::from(targets[i % 4].weight);
                let z = f64::from(logits[i]);
                total += w * (1. + (if *y { -z } else { z }).exp()).ln();
                mass += w;
            }
        }
        Ok(total / mass)
    };
    assert!((reference(&net)? - loss).abs() < 1e-6);
    for (i, layer) in gradients.iter().enumerate() {
        for (j, &gradient) in layer.iter().enumerate() {
            let original = net.weights[i][j];
            net.weights[i][j] = original + 0.002;
            let plus = reference(&net)?;
            net.weights[i][j] = original - 0.002;
            let minus = reference(&net)?;
            net.weights[i][j] = original;
            let error = ((plus - minus) / 0.004 - f64::from(gradient)).abs();
            assert!(error < 1e-4, "tensor {i}, element {j}: {error}");
        }
    }
    Ok(())
}
