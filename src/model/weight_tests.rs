//! Compare both backends to analytic losses and output-bias derivatives.
use super::{AdamW, Trainer, TrainingStep};
use crate::{
    Schema, Task,
    config::Training,
    data::{Batch, Profile, Scale},
};
use anyhow::Result;

// A single SiLU unit gives known activations. The negative output weight
// orders them in CSV order, so we can compute all three swaps by hand.
#[test]
fn swap_weighted_head_receives_the_frozen_score_derivative() -> Result<()> {
    let mut schema = Schema::new(Task::Ranking, "y", vec!["x".into()]);
    schema.group = Some("q".into());
    let scale = Scale { mean: 0., std: 1. };
    let profile = Profile {
        schema,
        columns: vec![scale],
        target: scale,
        model: crate::config::Model {
            width: 1,
            blocks: 0,
            ..Default::default()
        },
        vocabularies: vec![],
        piecewise_edges: vec![],
    };
    let mut batch = Batch::default();
    for (x, y) in [(0., 0.), (1., 2.), (2., 1.)] {
        batch.append(&profile, &[x], y)?;
    }
    let settings = Training {
        rank_weighting: crate::RankWeighting::NdcgAt10,
        ..Default::default()
    };
    let step = TrainingStep::for_batch(&settings, 0, None, &batch)?.unwrap();
    #[cfg(not(feature = "torch"))]
    let mut net = Trainer::load(vec![vec![1., 0.], vec![0.], vec![-1.], vec![0.]], 1)?;
    #[cfg(feature = "torch")]
    let mut net = {
        use tch::{Device, Tensor};
        let weights = vec![
            Tensor::f_from_slice(&[1_f32, 0.])?.f_view([1, 2])?,
            Tensor::f_from_slice(&[0_f32])?,
            Tensor::f_from_slice(&[-1_f32])?.f_view([1, 1])?,
            Tensor::f_from_slice(&[0_f32])?,
        ];
        Trainer::load(weights, Device::Cpu, true)?
    };
    let mut opt = AdamW::new(&net)?;
    let loss = net.backward(&profile, &batch, step)?;
    #[cfg(not(feature = "torch"))]
    let loss = loss.value()?;
    opt.step(&mut net, &settings, 1)?;
    #[cfg(not(feature = "torch"))]
    let slope = f64::from(opt.first[2][0]) * 10.;
    #[cfg(feature = "torch")]
    let slope = opt.first[2].f_double_value(&[0, 0])? * 10.;
    let a = 1. / (1. + (-1_f64).exp());
    let b = 2. / (1. + (-2_f64).exp());
    let second = 3_f64.log2().recip();
    let (mut sum, mut gradient, mut mass) = (0., 0., 0.);
    for (w, d) in [
        (3. * (1. - second), a),
        (0.5, b),
        (2. * (second - 0.5), a - b),
    ] {
        sum += w * d.exp().ln_1p();
        gradient -= w * d / (1. + (-d).exp());
        mass += w;
    }
    assert!((loss - sum / mass).abs() < 1e-6);
    assert!((slope - gradient / mass).abs() < 1e-6);
    Ok(())
}

// At zero input the head starts at zero (Poisson mean 1). Adam's first
// moments expose the gradient magnitude that inspecting step 1 can hide.
fn check(
    task: Task,
    labels: &[f32],
    rows: &[f32],
    mut settings: Training,
    expected_loss: f64,
    gradient: &[f64],
) -> Result<()> {
    let mut schema = Schema::new(task, "y", vec!["x".into()]);
    schema.classes = (task == Task::Multiclass).then_some(3);
    schema.quantile = (task == Task::Quantile).then_some(0.25);
    let profile = Profile {
        schema,
        columns: vec![Scale { mean: 0., std: 1. }],
        target: Scale {
            mean: f64::from(task == Task::Poisson),
            std: 1.,
        },
        model: Default::default(),
        vocabularies: vec![],
        piecewise_edges: vec![],
    };
    settings.weight_column = Some("w".into());
    let huber = profile.validate_training(&settings)?;
    let batch = Batch {
        x: vec![0.; labels.len() * profile.inputs()],
        y: labels.to_owned(),
        weights: rows.to_owned(),
        ..Default::default()
    };
    let step = TrainingStep::for_batch(&settings, 0, huber, &batch)?.unwrap();
    #[cfg(feature = "torch")]
    let mut net = Trainer::new(&profile, 42, tch::Device::Cpu)?;
    #[cfg(not(feature = "torch"))]
    let mut net = Trainer::new(&profile, 42, 1)?;
    let mut opt = AdamW::new(&net)?;
    let loss = net.backward(&profile, &batch, step)?;
    #[cfg(not(feature = "torch"))]
    let loss = loss.value()?;
    assert!((loss - expected_loss).abs() < 1e-6, "{task:?}: loss {loss}");
    opt.step(&mut net, &settings, 1)?;
    let bias = opt.first.last().unwrap();
    for (i, &expected) in gradient.iter().enumerate() {
        #[cfg(feature = "torch")]
        let moment = bias.f_double_value(&[i as i64])?;
        #[cfg(not(feature = "torch"))]
        let moment = f64::from(bias[i]);
        assert!(
            (10. * moment - expected).abs() < 1e-6,
            "{task:?}: bias {i}, first moment {moment}"
        );
    }
    Ok(())
}

#[test]
fn row_weight_losses_and_gradients() -> Result<()> {
    // The inactive row would overflow a float32 square.
    check(
        Task::Regression,
        &[-1., 2., f32::MAX],
        &[0.5, 1.5, 0.],
        Training::default(),
        13. / 4.,
        &[-2.5],
    )?;
    check(
        Task::Regression,
        &[-0.5, 3.],
        &[1., 3.],
        Training {
            huber_cutoff: Some(1.),
            ..Default::default()
        },
        61. / 32.,
        &[-0.625],
    )?;
    // The last row has positive mass but sits exactly at the pinball kink.
    check(
        Task::Quantile,
        &[2., -1., 0.],
        &[1., 3., 4.],
        Training::default(),
        11. / 32.,
        &[0.25],
    )?;
    // Constant factors cancel, but an exact hit still has zero slope
    // when a weight column is supplied, even in a singleton batch.
    check(Task::Quantile, &[0.], &[1.], Training::default(), 0., &[0.])?;
    check(
        Task::Poisson,
        &[0., 3., 4.],
        &[1., 3., 0.],
        Training::default(),
        1.,
        &[-1.25],
    )?;
    check(
        Task::Binary,
        &[0., 1.],
        &[2., 0.5],
        Training {
            label_smoothing: 0.2,
            class_weights: Some(vec![1., 8.]),
            ..Default::default()
        },
        2_f64.ln(),
        &[-2. / 15.],
    )?;
    check(
        Task::Multiclass,
        &[0., 1., 2.],
        &[1., 0., 2.],
        Training {
            label_smoothing: 0.3,
            class_weights: Some(vec![2., 7., 3.]),
            ..Default::default()
        },
        3_f64.ln(),
        &[7. / 120., 7. / 30., -7. / 24.],
    )
}
