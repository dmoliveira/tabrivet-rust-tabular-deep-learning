//! Shared network layout for training, inference and artifact validation.
use crate::data::Profile;
use anyhow::{Result, ensure};
use std::sync::Arc;

#[cfg(feature = "train")]
mod regularization;
pub(crate) mod row;
#[cfg(all(test, feature = "train"))]
mod weight_tests;
#[cfg(feature = "train")]
pub(crate) use regularization::TrainingStep;
#[cfg(not(feature = "torch"))]
pub(crate) use row::RowNetwork as Network;
#[cfg(all(feature = "train", not(feature = "torch")))]
mod native;
#[cfg(all(feature = "train", not(feature = "torch")))]
pub(crate) use native::gradient_check;
#[cfg(all(feature = "train", not(feature = "torch")))]
pub(crate) use native::{AdamW, Tensor, Trainer};
#[cfg(feature = "torch")]
mod torch;
#[cfg(feature = "torch")]
pub(crate) use tch::Tensor;
#[cfg(feature = "torch")]
pub(crate) use torch::{AdamW, Network, Network as Trainer};

/// Thread pools belong to a model or run. A single-threaded request never
/// starts the global Rayon pool, even when a host application also uses Rayon.
pub(crate) type Pool = Option<Arc<rayon::ThreadPool>>;

/// Keep exp(log_rate) strictly positive and finite even for extreme inputs.
/// Bound the link itself so the gradient agrees with prediction.
pub(crate) const LOG_RATE_LIMIT: f64 = 30.;

pub(crate) fn poisson_rate(logit: f32) -> f64 {
    f64::from(logit)
        .clamp(-LOG_RATE_LIMIT, LOG_RATE_LIMIT)
        .exp()
}

pub(crate) fn pool(threads: usize) -> Result<Pool> {
    ensure!((1..=256).contains(&threads), "threads must be 1..256");
    if threads == 1 {
        return Ok(None);
    }
    Ok(Some(Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?,
    )))
}

/// Partition a batch into non-overlapping pieces. See proofs/Workers.lean.
pub(crate) fn shard(rows: usize, workers: usize, i: usize) -> std::ops::Range<usize> {
    let boundary = |j: usize| (rows / workers) * j + j.min(rows % workers);
    boundary(i)..boundary(i + 1)
}

pub(crate) fn shapes(profile: &Profile) -> Vec<(String, Vec<i64>)> {
    output_shapes(profile, profile.schema.outputs())
}

pub(crate) fn output_shapes(profile: &Profile, outputs: usize) -> Vec<(String, Vec<i64>)> {
    let width = profile.model.width as i64;
    let mut shapes = vec![];
    let mut add_layer = |name: &str, inputs: i64, outputs: i64| {
        shapes.push((format!("{name}.weight"), vec![outputs, inputs]));
        shapes.push((format!("{name}.bias"), vec![outputs]));
    };
    add_layer("input", profile.inputs() as i64, width);
    for i in 0..profile.model.blocks {
        add_layer(&format!("block.{i}"), width, width);
    }
    let members = profile.model.shared_members;
    if members == 1 {
        add_layer("output", width, outputs as i64);
    } else {
        for j in 0..members {
            add_layer(&format!("head.{j}"), width, outputs as i64);
        }
        // All preceding tensors are (weight, bias) pairs. One trailing
        // factor matrix covers every fitted channel, including missing flags.
        shapes.push((
            "input_factors".into(),
            vec![members as i64, profile.inputs() as i64],
        ));
    }
    shapes
}

#[cfg(feature = "train")]
fn initialize(profile: &Profile, seed: u64) -> impl Iterator<Item = (Vec<i64>, Vec<f32>)> {
    initialize_outputs(profile, seed, profile.schema.outputs())
}

#[cfg(feature = "train")]
pub(crate) fn initialize_outputs(
    profile: &Profile,
    seed: u64,
    outputs: usize,
) -> impl Iterator<Item = (Vec<i64>, Vec<f32>)> {
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    output_shapes(profile, outputs)
        .into_iter()
        .map(move |(name, shape)| {
            let values = if name == "output.bias" && profile.schema.task == crate::Task::Poisson {
                // A zero residual predicts the training mean, even for large counts.
                vec![profile.target.mean.max(1e-6).ln() as f32]
            } else if name == "input_factors" {
                (0..shape[0] * shape[1])
                    .map(|_| if rng.random::<bool>() { 1. } else { -1. })
                    .collect()
            } else if shape.len() == 1 {
                vec![0.; shape[0] as usize]
            } else {
                let scale = (6.0 / (shape[0] + shape[1]) as f32).sqrt();
                (0..shape[0] * shape[1])
                    .map(|_| rng.random_range(-scale..scale))
                    .collect()
            };
            (shape, values)
        })
}

#[cfg(all(test, feature = "train"))]
#[test]
fn huber_uses_the_training_scale_and_normalizes_over_the_whole_batch() -> Result<()> {
    use crate::{
        Schema, Task,
        config::Training,
        data::{Batch, Scale},
    };
    // Zero inputs and zero biases start the model at the training mean.
    // Residual magnitudes in standard deviations: 0, 0.25, 0.5, 0.5, 2, 4.
    let profile = Profile {
        schema: Schema::new(Task::Regression, "y", vec!["x".into()]),
        columns: vec![Scale { mean: 0., std: 1. }],
        target: Scale { mean: 20., std: 4. },
        vocabularies: vec![],
        piecewise_edges: vec![],
        model: Default::default(),
    };
    let mut batch = Batch::default();
    for y in [20., 21., 18., 22., 28., 4.] {
        batch.append(&profile, &[0.], y)?;
    }
    #[cfg(feature = "torch")]
    let net = Trainer::new(&profile, 42, tch::Device::Cpu)?;
    #[cfg(not(feature = "torch"))]
    let mut net = Trainer::new(&profile, 42, 1)?;
    let settings = Training {
        huber_cutoff: Some(2.),
        ..Default::default()
    };
    let huber = profile.huber_threshold(&settings)?;
    let actual = net.backward(&profile, &batch, TrainingStep::new(&settings, 0, huber))?;
    #[cfg(not(feature = "torch"))]
    let actual = actual.value()?;
    let expected = (0.03125 + 0.125 + 0.125 + 0.875 + 1.875) / 6.;
    assert!((actual - expected).abs() < 1e-7);
    Ok(())
}

#[cfg(all(test, feature = "train"))]
#[test]
fn weighting_smoothed_examples_matches_repeating_rows() -> Result<()> {
    use crate::{
        Schema, Task,
        config::Training,
        data::{Batch, Scale},
    };
    let scale = Scale { mean: 0., std: 1. };
    for task in [Task::Binary, Task::Multiclass] {
        let mut schema = Schema::new(task, "label", vec!["x".into()]);
        schema.classes = (task == Task::Multiclass).then_some(3);
        let weights = [1., 5., 2.][..schema.classes.unwrap_or(2)].to_vec();
        let profile = Profile {
            schema,
            columns: vec![scale],
            target: scale,
            vocabularies: vec![],
            piecewise_edges: vec![],
            model: Default::default(),
        };
        let mut original = Batch::default();
        let mut expanded = Batch::default();
        for (label, &count) in weights.iter().enumerate() {
            let x = [label as f32 - 0.5];
            original.append(&profile, &x, label as f32)?;
            for _ in 0..count as usize {
                expanded.append(&profile, &x, label as f32)?;
            }
        }
        let loss = |batch: &Batch, class_weights| {
            #[cfg(feature = "torch")]
            let net = Trainer::new(&profile, 7, tch::Device::Cpu)?;
            #[cfg(not(feature = "torch"))]
            let mut net = Trainer::new(&profile, 7, 1)?;
            let settings = Training {
                class_weights,
                label_smoothing: 0.1,
                ..Default::default()
            };
            let loss = net.backward(&profile, batch, TrainingStep::new(&settings, 0, None))?;
            #[cfg(not(feature = "torch"))]
            let loss = loss.value()?;
            Ok::<_, anyhow::Error>(loss)
        };
        assert!((loss(&original, Some(weights))? - loss(&expanded, None)?).abs() < 1e-6);
    }
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires the pinned Lean toolchain"]
fn lean_workers_spec_matches_rust() -> anyhow::Result<()> {
    let out = std::process::Command::new("lean")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
        .args(["--run", "Workers.lean"])
        .output()?;
    anyhow::ensure!(
        out.status.success(),
        "Lean failed\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::str::from_utf8(&out.stdout)?;
    anyhow::ensure!(text.lines().count() == 3717, "incomplete worker fixture");
    for line in text.lines() {
        let values = line
            .split_ascii_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let [n, w, i, lo, hi] = values[..] else {
            anyhow::bail!("malformed worker fixture")
        };
        assert_eq!(shard(n, w, i), lo..hi);
    }
    Ok(())
}
