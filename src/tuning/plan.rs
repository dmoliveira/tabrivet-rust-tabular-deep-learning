//! Index the Cartesian product in declaration order. Only selected settings
//! become owned trials, even when the full search has billions of entries.
use super::{Grid, MAX_FITS, Model, Training, distinct, trial_schema};
use crate::{Config, Schema, TargetScaling, Task};
use anyhow::{Context, Result, ensure};
use rand::{
    SeedableRng,
    distr::{Distribution, Uniform},
};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
mod tests;

/// Draw distinct settings without replacement. The search seed is independent
/// of the model seeds. Every sampled setting gets the entire list of seeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrialSample {
    /// Number of settings, before multiplying by the number of model seeds.
    pub trials: usize,
    /// Reuse this seed to extend the same sample by raising `trials`.
    pub seed: u64,
}

/// Search provenance in a completed, sampled leaderboard.
#[derive(Debug, Serialize)]
pub struct SamplingSummary {
    pub seed: u64,
    /// Size of the Cartesian product before sampling, excluding model seeds.
    pub total_trials: usize,
    /// One-based positions in the full grid, in execution and tie-break order.
    pub numbers: Vec<usize>,
}

/// Resolved settings for one trial. Inputs, target and other schema fields
/// come from the base recipe. No preprocessing has been fitted yet.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlannedTrial {
    /// One-based position in the full grid, also used in `trial-NNN/`.
    pub number: usize,
    pub model: Model,
    /// Settings for the first declared model seed.
    pub training: Training,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_scaling: Option<TargetScaling>,
    /// `None` inherits the base encoding for the retained features.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub piecewise_bins: Option<BTreeMap<String, usize>>,
    pub drop_features: Vec<String>,
}

impl PlannedTrial {
    fn validate(&self, base: &Schema) -> Result<()> {
        let schema = trial_schema(
            base,
            &self.drop_features,
            self.piecewise_bins.as_ref(),
            self.target_scaling,
        )?;
        self.training.validate(&schema, self.model)
    }
}

/// The exact fit budget and execution order returned by [`Grid::plan`].
#[derive(Debug, Serialize)]
pub struct TuningPlan {
    pub metric: &'static str,
    pub seeds: Vec<u64>,
    /// Number of possible settings, excluding model seeds.
    pub total_trials: usize,
    /// Number of fits to perform, including every model seed.
    pub fits: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample: Option<TrialSample>,
    pub trials: Vec<PlannedTrial>,
}

impl TuningPlan {
    pub(super) fn sampling(&self) -> Option<SamplingSummary> {
        self.sample.map(|sample| SamplingSummary {
            seed: sample.seed,
            total_trials: self.total_trials,
            numbers: self.trials.iter().map(|t| t.number).collect(),
        })
    }

    // Reconstruct the smaller draw, which can be interleaved with new trials.
    // Only change execution order, after computing the canonical plan identity
    // and sampling summary. The existing recovery cursor then works unchanged.
    pub(super) fn imports_first(&mut self, count: usize) -> Result<()> {
        let mut sample = self.sample.context("extension requires a sampled grid")?;
        ensure!(
            (1..sample.trials).contains(&count) && count * self.seeds.len() >= 2,
            "expected a smaller completed sample"
        );
        sample.trials = count;
        let old = sample.positions(self.total_trials as u32);
        self.trials
            .sort_by_key(|t| old.binary_search(&(t.number - 1)).is_err());
        ensure!(
            self.trials
                .iter()
                .take(count)
                .map(|t| t.number)
                .eq(old.iter().map(|i| i + 1)),
            "larger draw must include the entire smaller sample"
        );
        Ok(())
    }
}

impl TrialSample {
    // Partial Fisher–Yates over a virtual identity permutation. Retain only
    // changed positions in the undrawn suffix. Use fixed-width draws on all
    // platforms. A larger budget consumes the same draws, then more.
    fn positions(self, total: u32) -> Vec<usize> {
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let mut moved = BTreeMap::new();
        let mut selected = Vec::with_capacity(self.trials);
        for first in 0..self.trials as u32 {
            let index = Uniform::new(first, total)
                .expect("checked sample size")
                .sample(&mut rng);
            selected.push(moved.remove(&index).unwrap_or(index) as usize);
            if first != index {
                let replacement = moved.remove(&first).unwrap_or(first);
                moved.insert(index, replacement);
            }
        }
        selected.sort_unstable();
        selected
    }
}

type Assign<'a> = dyn Fn(&mut PlannedTrial, usize) + 'a;

struct Axis<'a> {
    len: usize,
    assign: Box<Assign<'a>>,
}

struct Space<'a> {
    total: u32,
    axes: Vec<Axis<'a>>,
}

impl<'a> Space<'a> {
    fn add<T: Clone + PartialEq>(
        &mut self,
        name: &str,
        values: &'a Option<Vec<T>>,
        set: impl Fn(&mut PlannedTrial, T) + 'a,
    ) -> Result<()> {
        let Some(values) = values else { return Ok(()) };
        distinct(name, values)?;
        self.total = self
            .total
            .checked_mul(values.len() as u32)
            .context("grid exceeds 4294967295 possible trials")?;
        self.axes.push(Axis {
            len: values.len(),
            assign: Box::new(move |t, i| set(t, values[i].clone())),
        });
        Ok(())
    }

    fn trial(&self, base: &Config, seed: u64, mut index: usize) -> PlannedTrial {
        let mut trial = PlannedTrial {
            number: index + 1,
            model: base.model,
            training: base.training.clone(),
            target_scaling: (base.schema.task == Task::Regression)
                .then_some(base.schema.target_scaling),
            piecewise_bins: None,
            drop_features: Vec::new(),
        };
        trial.training.seed = seed;
        // Repeated division recovers the same settings as nested loops:
        // the last supplied axis varies fastest.
        for axis in self.axes.iter().rev() {
            (axis.assign)(&mut trial, index % axis.len);
            index /= axis.len;
        }
        trial
    }

    fn validate_axes(&self, grid: &Grid, base: &Config) -> Result<()> {
        // Check even unselected values. Parameter, activation and shuffle
        // limits are monotone in these dimensions. Exercise each feature
        // subset at their joint maximum and each other value at least once.
        let mut largest = self.trial(base, base.training.seed, 0);
        let max = |values: &Option<Vec<usize>>, default| {
            values
                .as_ref()
                .and_then(|v| v.iter().max().copied())
                .unwrap_or(default)
        };
        largest.model.width = max(&grid.width, largest.model.width);
        largest.model.blocks = max(&grid.blocks, largest.model.blocks);
        largest.model.shared_members = max(&grid.shared_members, largest.model.shared_members);
        largest.training.batch_size = max(&grid.batch_size, largest.training.batch_size);
        largest.training.shuffle_batches =
            max(&grid.shuffle_batches, largest.training.shuffle_batches);
        for axis in &self.axes {
            let mut trial = largest.clone();
            for i in 0..axis.len {
                (axis.assign)(&mut trial, i);
                trial.validate(&base.schema)?;
            }
        }
        Ok(())
    }
}

impl Grid {
    /// Replace only the trial budget, preserving the search seed and all axes.
    /// [`Self::plan`] checks the resulting fit count against the grid.
    pub fn with_trials(mut self, trials: usize) -> Result<Self> {
        ensure!(trials > 0, "sample.trials must be positive");
        self.sample
            .as_mut()
            .context("trials requires a sampled grid")?
            .trials = trials;
        Ok(self)
    }

    /// Resolve the full or sampled search without reading data, allocating a
    /// model or creating files. Validates all axis values and static limits.
    /// Training still checks the actual fitted input widths and data.
    ///
    /// ```no_run
    /// use tabrivet::{Config, Grid, TrialSample};
    /// let base = Config::load("examples/restaurants/ranking.yaml".as_ref())?;
    /// let grid = Grid {
    ///     seeds: Some(vec![42, 7, 123]),
    ///     width: Some(vec![8, 16]),
    ///     learning_rate: Some(vec![0.001, 0.003, 0.01]),
    ///     patience: Some(vec![2, 5]),
    ///     sample: Some(TrialSample { trials: 4, seed: 2026 }),
    ///     ..Default::default()
    /// };
    /// let plan = grid.plan(&base)?;
    /// assert_eq!((plan.total_trials, plan.trials.len(), plan.fits), (12, 4, 12));
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn plan(&self, base: &Config) -> Result<TuningPlan> {
        base.validate()?;
        let seeds = self
            .seeds
            .as_deref()
            .unwrap_or(std::slice::from_ref(&base.training.seed));
        distinct("seeds", seeds)?;
        let task = base.schema.task;
        ensure!(
            self.huber_delta.is_none() || self.huber_cutoff.is_none(),
            "choose either huber_delta or huber_cutoff in a grid"
        );
        ensure!(
            self.huber_delta.is_none() || task == Task::Regression,
            "huber_delta requires regression"
        );
        ensure!(
            self.huber_cutoff.is_none() || task == Task::Regression,
            "huber_cutoff requires regression"
        );
        ensure!(
            self.target_scaling.is_none() || task == Task::Regression,
            "target_scaling requires regression"
        );
        ensure!(
            self.rank_weighting.is_none() || task == Task::Ranking,
            "rank_weighting requires ranking"
        );
        if let Some(axis) = &self.class_weights {
            ensure!(
                axis.iter()
                    .all(|w| w.len() == base.schema.classes.unwrap_or(2)),
                "class_weights requires one weight per class ID"
            );
        }
        if let Some(sets) = &self.drop_features {
            ensure!(sets.len() <= MAX_FITS, "grid exceeds {MAX_FITS} fits");
        }
        let mut sets = self.drop_features.clone();
        for names in sets.iter_mut().flatten() {
            names.sort_unstable();
        }
        let mut space = Space {
            total: 1,
            axes: Vec::new(),
        };
        space.add("width", &self.width, |v, x| v.model.width = x)?;
        space.add("blocks", &self.blocks, |v, x| v.model.blocks = x)?;
        space.add("shared_members", &self.shared_members, |v, x| {
            v.model.shared_members = x
        })?;
        space.add("batch_size", &self.batch_size, |v, x| {
            v.training.batch_size = x
        })?;
        space.add("shuffle_batches", &self.shuffle_batches, |v, x| {
            v.training.shuffle_batches = x
        })?;
        space.add("learning_rate", &self.learning_rate, |v, x| {
            v.training.learning_rate = x
        })?;
        space.add("weight_decay", &self.weight_decay, |v, x| {
            v.training.weight_decay = x
        })?;
        space.add("dropout", &self.dropout, |v, x| v.training.dropout = x)?;
        space.add("label_smoothing", &self.label_smoothing, |v, x| {
            v.training.label_smoothing = x
        })?;
        space.add("class_weights", &self.class_weights, |v, x| {
            v.training.class_weights = Some(x)
        })?;
        space.add("rank_weighting", &self.rank_weighting, |v, x| {
            v.training.rank_weighting = x
        })?;
        space.add("target_scaling", &self.target_scaling, |v, x| {
            v.target_scaling = Some(x)
        })?;
        space.add("huber_delta", &self.huber_delta, |v, x| {
            v.training.huber_delta = x;
            v.training.huber_cutoff = None;
        })?;
        space.add("huber_cutoff", &self.huber_cutoff, |v, x| {
            v.training.huber_cutoff = x;
            v.training.huber_delta = None;
        })?;
        space.add("min_delta", &self.min_delta, |v, x| {
            v.training.min_delta = x
        })?;
        space.add("patience", &self.patience, |v, x| v.training.patience = x)?;
        space.add("piecewise_bins", &self.piecewise_bins, |v, x| {
            v.piecewise_bins = Some(x)
        })?;
        space.add("drop_features", &sets, |v, x| v.drop_features = x)?;
        // An undrawn combination must not discard a requested encoding.
        // Check the two axes without enumerating their Cartesian product.
        if let (Some(maps), Some(sets)) = (&self.piecewise_bins, &sets) {
            let encoded: BTreeSet<_> = maps.iter().flat_map(BTreeMap::keys).collect();
            ensure!(
                sets.iter().flatten().all(|name| !encoded.contains(name)),
                "piecewise_bins cannot name a column in drop_features"
            );
        }

        let total_trials = space.total as usize;
        let count = self.sample.map_or(total_trials, |s| s.trials);
        ensure!(
            (1..=total_trials).contains(&count),
            "sample.trials must be in 1..={total_trials}"
        );
        ensure!(
            count <= MAX_FITS / seeds.len(),
            "grid exceeds {MAX_FITS} fits"
        );
        let fits = count * seeds.len();
        ensure!(fits > 1, "provide at least two settings or seeds");
        let positions = if let Some(sample) = self.sample {
            if count < total_trials {
                space.validate_axes(self, base)?;
            }
            sample.positions(space.total)
        } else {
            (0..total_trials).collect()
        };
        let mut trials = Vec::with_capacity(count);
        for index in positions {
            let trial = space.trial(base, seeds[0], index);
            trial.validate(&base.schema)?;
            trials.push(trial);
        }
        Ok(TuningPlan {
            metric: base.training.selection_metric.loss_name(&base.schema),
            seeds: seeds.to_vec(),
            total_trials,
            fits,
            sample: self.sample,
            trials,
        })
    }
}
