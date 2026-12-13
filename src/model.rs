//! Shared network layout for training, inference and artifact validation.
use crate::data::Profile;
#[cfg(not(feature = "torch"))]
use anyhow::{Result, ensure};
#[cfg(not(feature = "torch"))]
use std::sync::Arc;

pub(crate) mod row;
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
#[cfg(not(feature = "torch"))]
pub(crate) type Pool = Option<Arc<rayon::ThreadPool>>;

#[cfg(not(feature = "torch"))]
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
#[cfg(any(not(feature = "torch"), test))]
pub(crate) fn shard(rows: usize, workers: usize, i: usize) -> std::ops::Range<usize> {
    let boundary = |j: usize| (rows / workers) * j + j.min(rows % workers);
    boundary(i)..boundary(i + 1)
}

pub(crate) fn shapes(profile: &Profile) -> Vec<(String, Vec<i64>)> {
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
    add_layer("output", width, profile.schema.outputs() as i64);
    shapes
}

#[cfg(feature = "train")]
fn initialize(profile: &Profile, seed: u64) -> impl Iterator<Item = (Vec<i64>, Vec<f32>)> {
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    shapes(profile).into_iter().map(move |(_, shape)| {
        let values = if shape.len() == 1 {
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
