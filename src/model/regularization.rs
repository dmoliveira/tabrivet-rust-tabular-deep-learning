//! Training noise is addressed by update, layer and flattened row position.
//! No mutable RNG state crosses an update boundary or a worker boundary.
use crate::{
    config::{RankWeighting, Training},
    data::{Batch, HuberThreshold},
};
use anyhow::{Result, ensure};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[derive(Clone, Copy, Default)]
pub(crate) struct TrainingStep<'a> {
    pub(super) pair_seed: u64,
    pub(super) rank_weighting: RankWeighting,
    pub(super) smoothing: f64,
    pub(super) class_weights: Option<&'a [f32]>,
    rows: Option<RowFactors<'a>>,
    #[cfg(not(feature = "torch"))]
    pub(super) cells: Option<crate::data::multi_binary::Cells<'a>>,
    pub(super) huber_delta: Option<f64>,
    dropout: Option<Dropout>,
}

#[derive(Clone, Copy)]
struct RowFactors<'a> {
    values: &'a [f32],
    inverse_mass: f64,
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
    pub(super) fn new(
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
            rank_weighting: settings.rank_weighting,
            smoothing: settings.label_smoothing,
            class_weights: settings.class_weights.as_deref(),
            rows: None,
            #[cfg(not(feature = "torch"))]
            cells: None,
            huber_delta: huber.map(|h| h.delta),
            dropout,
        }
    }

    /// Normalize once over the whole optimizer batch, before sharding. A
    /// zero-mass batch has no training step, even with weight decay enabled.
    pub(crate) fn for_batch(
        settings: &'a Training,
        completed: u64,
        huber: Option<HuberThreshold>,
        batch: &'a Batch,
    ) -> Result<Option<Self>> {
        let mut step = Self::new(settings, completed, huber);
        let rows = &batch.weights;
        if settings.weight_column.is_some() {
            ensure!(
                !rows.is_empty() && rows.len() == batch.y.len(),
                "missing row weights"
            );
            // Positive constants cancel exactly, including for a singleton.
            // Keep the original reduction for a column of ones.
            if rows.iter().all(|&w| w == rows[0]) {
                return Ok((rows[0] > 0.).then_some(step));
            }
            let mass: f64 = rows
                .iter()
                .zip(&batch.y)
                .map(|(&w, &y)| f64::from(w) * step.class_factor(y))
                .sum();
            ensure!(mass.is_finite() && mass > 0., "invalid batch weight");
            step.rows = Some(RowFactors {
                values: rows,
                inverse_mass: mass.recip(),
            });
        }
        Ok(Some(step))
    }

    fn class_factor(self, target: f32) -> f64 {
        self.class_weights
            .map_or(1., |w| f64::from(w[target as usize]))
    }

    /// Select the class factor by the unsmoothed label. Divide in f64 before
    /// forming a float32 gradient: even a valid weight can overflow a raw slope.
    pub(super) fn weight(self, i: usize, target: f32) -> f64 {
        let class = self.class_factor(target);
        self.rows
            .map_or(class, |r| f64::from(r.values[i]) * class * r.inverse_mass)
    }

    /// Legacy reductions divide after summing; row factors already include
    /// the full denominator and must not be divided a second time.
    pub(super) fn divisor(self, targets: &[f32]) -> f64 {
        if self.rows.is_some() {
            return 1.;
        }
        self.class_weights.map_or(targets.len() as f64, |w| {
            targets.iter().map(|&y| f64::from(w[y as usize])).sum()
        })
    }

    #[cfg(not(feature = "torch"))]
    pub(crate) fn masked(
        settings: &'a Training,
        completed: u64,
        cells: crate::data::multi_binary::Cells<'a>,
    ) -> Self {
        Self {
            cells: Some(cells),
            ..Self::new(settings, completed, None)
        }
    }

    #[cfg(not(feature = "torch"))]
    pub(super) fn shard(mut self, range: std::ops::Range<usize>) -> Self {
        if let Some(cells) = &mut self.cells {
            cells.shard(range.clone());
        }
        if let Some(r) = &mut self.rows {
            r.values = &r.values[range];
        }
        self
    }

    #[cfg(feature = "torch")]
    pub(super) fn weighted(self) -> bool {
        self.rows.is_some() || self.class_weights.is_some()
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
    fn lean_weighted_objectives_and_skips_match_rust() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "WeightLaws.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let settings = Training {
            weight_column: Some("w".into()),
            class_weights: Some(vec![3., 1., 2.]),
            ..Default::default()
        };
        let text = std::str::from_utf8(&out.stdout)?;
        assert_eq!(text.lines().count(), 216);
        for (index, line) in text.lines().enumerate() {
            let row = line
                .split_ascii_whitespace()
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            let [a, b, c, num, den] = row[..] else {
                anyhow::bail!("invalid weight fixture")
            };
            assert_eq!([a, b, c], [index / 36, index / 6 % 6, index % 6]);
            for k in [0.125, 1., 8.] {
                let batch = Batch {
                    weights: [a, b, c].map(|w| w as f32 * k).to_vec(),
                    y: vec![0., 1., 2.],
                    ..Default::default()
                };
                let step = TrainingStep::for_batch(&settings, 0, None, &batch)?;
                assert_eq!(step.is_none(), den == 0);
                if let Some(step) = step {
                    let loss =
                        (step.weight(0, 0.) + 4. * step.weight(2, 2.)) / step.divisor(&batch.y);
                    assert!((loss - num as f64 / den as f64).abs() < 1e-14);
                }
            }
        }
        Ok(())
    }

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
