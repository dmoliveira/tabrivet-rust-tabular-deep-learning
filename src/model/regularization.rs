//! Training noise is addressed by update, layer and flattened row position.
//! No mutable RNG state crosses an update boundary or a worker boundary.
use crate::{config::Training, data::HuberThreshold};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[derive(Clone, Copy, Default)]
pub(crate) struct TrainingStep<'a> {
    pub(super) pair_seed: u64,
    pub(super) smoothing: f64,
    pub(super) class_weights: Option<&'a [f32]>,
    pub(super) huber_delta: Option<f64>,
    dropout: Option<Dropout>,
}

#[derive(Clone, Copy)]
struct Dropout {
    seed: u64,
    update: u64,
    threshold: u32,
    scale: f32,
}

fn word(layer: usize, offset: usize) -> u128 {
    ((layer as u128) << 32) + offset as u128
}

impl<'a> TrainingStep<'a> {
    pub(crate) fn new(
        settings: &'a Training,
        completed: u64,
        huber: Option<HuberThreshold>,
    ) -> Self {
        let dropout = (settings.dropout > 0.).then(|| {
            let range = 4294967296.;
            let threshold = (settings.dropout * range) as u32;
            Dropout {
                seed: settings.seed ^ 0x6472_6f70_6f75_7421,
                update: completed,
                threshold,
                scale: (range / (range - f64::from(threshold))) as f32,
            }
        });
        Self {
            pair_seed: crate::ranking::pair_seed(settings.seed, completed),
            smoothing: settings.label_smoothing,
            class_weights: settings.class_weights.as_deref(),
            huber_delta: huber.map(|h| h.delta),
            dropout,
        }
    }

    /// Weight the whole smoothed loss according to the original label.
    pub(super) fn weight(self, target: f32) -> f32 {
        self.class_weights.map_or(1., |w| w[target as usize])
    }

    /// Use one denominator across all workers, including a short final shard.
    pub(super) fn total_weight(self, targets: &[f32]) -> f64 {
        self.class_weights.map_or(targets.len() as f64, |w| {
            targets.iter().map(|&y| f64::from(w[y as usize])).sum()
        })
    }

    /// Each layer has at most 2^24 activations. Reserve 2^32 words per
    /// layer and draw exactly one word per activation, even at shard edges.
    pub(super) fn mask(self, layer: usize, offset: usize) -> Option<impl Iterator<Item = f32>> {
        let p = self.dropout?;
        let mut rng = ChaCha8Rng::seed_from_u64(p.seed);
        rng.set_stream(p.update);
        rng.set_word_pos(word(layer, offset));
        Some(std::iter::repeat_with(move || {
            if rng.random::<u32>() < p.threshold {
                0.
            } else {
                p.scale
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_dropout_offsets_match_rust() -> anyhow::Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Dropout.lean"])
            .output()?;
        anyhow::ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        anyhow::ensure!(text.lines().count() == 90, "missing dropout fixtures");
        for line in text.lines() {
            let fields = line
                .split_ascii_whitespace()
                .map(str::parse::<u128>)
                .collect::<Result<Vec<_>, _>>()?;
            let [layer, offset, expected] = fields[..] else {
                anyhow::bail!("malformed Lean row")
            };
            assert_eq!(word(layer.try_into()?, offset.try_into()?), expected);
        }
        Ok(())
    }

    #[test]
    fn masks_are_addressable_and_change_across_layers_and_updates() {
        let settings = Training {
            dropout: 0.5,
            ..Training::default()
        };
        let draws = |step, layer, start, n| {
            TrainingStep::new(&settings, step, None)
                .mask(layer, start)
                .unwrap()
                .take(n)
                .collect::<Vec<_>>()
        };
        let all = draws(9, 0, 0, 1000);
        assert!(all.contains(&0.) && all.contains(&2.));
        assert_eq!(all[347..], draws(9, 0, 347, 653));
        assert_ne!(all, draws(9, 1, 0, 1000));
        assert_ne!(all, draws(10, 0, 0, 1000));
        assert!(
            TrainingStep::new(&Training::default(), 9, None)
                .mask(0, 0)
                .is_none()
        );
    }
}
