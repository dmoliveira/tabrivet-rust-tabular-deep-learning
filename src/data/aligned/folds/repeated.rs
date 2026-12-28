//! Paired absolute errors from complete grouped regression exports.
//! The named reference defines each repeat's assignment. Matching keys
//! checks alignment, not which labels a model saw during training.
mod read;
use crate::data::Dataset;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

/// Declare the full design before reading predictions. A missing entire
/// repeat or recipe is an error, even if all remaining files agree.
pub struct Plan<'a> {
    pub group: &'a str,
    pub target: &'a str,
    pub reference: &'a str,
    pub candidates: &'a [&'a str],
    /// Caller-assigned identifiers, independent of split and training seeds.
    pub repeats: &'a [u64],
}

/// A saved `report.json` and `out-of-fold.csv` pair.
#[derive(Clone, Copy)]
pub struct Export<'a> {
    pub model: &'a str,
    pub repeat: u64,
    /// From the frozen recipe. Historical reports omit the target name.
    pub target: &'a str,
    pub run: &'a Path,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Repeat {
    pub split_seed: u64,
    /// Includes the reference. Keys are the supplied recipe names.
    pub training_seeds: BTreeMap<String, u64>,
    pub prediction_sha256: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Item {
    /// Original source records, counted once regardless of repeats.
    pub readings: u64,
    /// Reference MAE minus candidate MAE, by recipe.
    pub gains: BTreeMap<String, f64>,
}

/// Positive changes mean lower absolute error. Keys are sorted by ID.
#[derive(Debug, PartialEq, Serialize)]
pub struct Comparison {
    pub source: Dataset,
    pub group: String,
    pub target: String,
    pub reference: String,
    pub folds: usize,
    pub repeats: BTreeMap<u64, Repeat>,
    pub forecasts_per_model: u64,
    pub items: BTreeMap<String, Item>,
    /// Every item contributes equally.
    pub mean_per_item: BTreeMap<String, f64>,
    /// Larger items contribute proportionally to their reading counts.
    pub mean_per_reading: BTreeMap<String, f64>,
}

fn add(sum: &mut f64, term: f64) -> Result<()> {
    *sum += term;
    ensure!(sum.is_finite(), "nonfinite repeated loss or gain");
    Ok(())
}

impl Plan<'_> {
    /// Match one prediction per (model, repeat, one-based source record).
    /// Check both files and every held-out row digest before returning a
    /// result. Input order is immaterial. Memory scales with source rows
    /// times models, plus the list of exports, independent of model size.
    ///
    /// ```no_run
    /// use tabrivet::data::repeated::{Export, Plan};
    /// let plan = Plan {
    ///     group: "item", target: "y", reference: "base",
    ///     candidates: &["wide"], repeats: &[0, 1],
    /// };
    /// let exports = [
    ///     ("base", 0, "base-42"), ("wide", 0, "wide-42"),
    ///     ("base", 1, "base-83"), ("wide", 1, "wide-83"),
    /// ].map(|(model, repeat, dir)| Export { model, repeat, run: dir.as_ref(), target: "y" });
    /// let comparison = plan.compare("train.csv", &exports)?;
    /// println!("Change in MAE: {}", comparison.mean_per_item["wide"]);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn compare(&self, input: impl AsRef<Path>, exports: &[Export<'_>]) -> Result<Comparison> {
        let repeats: BTreeSet<_> = self.repeats.iter().copied().collect();
        let candidates: BTreeSet<_> = self.candidates.iter().copied().collect();
        ensure!(
            !repeats.is_empty()
                && repeats.len() == self.repeats.len()
                && !candidates.is_empty()
                && candidates.len() == self.candidates.len()
                && !candidates.contains(self.reference)
                && self.target != self.group,
            "invalid repeated design"
        );
        let models: Vec<_> = std::iter::once(self.reference).chain(candidates).collect();
        for name in models.iter().copied().chain([self.group, self.target]) {
            crate::Schema::validate_name(name)?;
        }
        ensure!(
            models.len().checked_mul(repeats.len()) == Some(exports.len()),
            "incomplete repeated design"
        );
        let mut files = BTreeMap::new();
        for export in exports {
            ensure!(
                export.target == self.target,
                "different target for {}",
                export.model
            );
            ensure!(
                files
                    .insert((export.repeat, export.model), export.run)
                    .is_none(),
                "duplicate export for {} in repeat {}",
                export.model,
                export.repeat
            );
        }
        let mut meta = BTreeMap::new();
        let mut layout = None;
        let mut ids = Vec::new();
        let mut totals = Vec::new();
        for repeat in repeats {
            let mut assignments = Vec::new();
            let mut provenance = Repeat {
                split_seed: 0,
                training_seeds: BTreeMap::new(),
                prediction_sha256: BTreeMap::new(),
            };
            for (column, &model) in models.iter().enumerate() {
                let dir = files
                    .get(&(repeat, model))
                    .with_context(|| format!("missing {model} in repeat {repeat}"))?;
                let run = self
                    .read(input.as_ref(), dir)
                    .with_context(|| format!("repeat {repeat}, model {model}"))?;
                let shape = (run.source, run.folds);
                if layout.is_none() {
                    layout = Some(shape.clone());
                    ids = run.ids;
                    let cells = ids
                        .len()
                        .checked_mul(models.len())
                        .context("loss table too large")?;
                    totals.try_reserve_exact(cells)?;
                    totals.resize(cells, 0.);
                }
                ensure!(
                    layout.as_ref() == Some(&shape),
                    "different source or fold count"
                );
                if column == 0 {
                    provenance.split_seed = run.split_seed;
                    assignments = run.assignment;
                } else {
                    ensure!(
                        provenance.split_seed == run.split_seed && assignments == run.assignment,
                        "different fold assignment for {model} in repeat {repeat}"
                    );
                }
                provenance
                    .training_seeds
                    .insert(model.to_owned(), run.training_seed);
                provenance
                    .prediction_sha256
                    .insert(model.to_owned(), run.sha256);
                for (row, loss) in totals.chunks_exact_mut(models.len()).zip(run.losses) {
                    add(&mut row[column], loss)?;
                }
            }
            meta.insert(repeat, provenance);
        }
        let (source, folds) = layout.context("empty design")?;
        let n = u64::try_from(meta.len())?;
        let forecasts_per_model = source
            .rows
            .checked_mul(n)
            .context("forecast count overflow")?;
        let mut items = BTreeMap::new();
        let zeros: BTreeMap<_, _> = models[1..]
            .iter()
            .map(|&name| (name.to_owned(), 0.))
            .collect();
        let mut mean_per_reading = zeros.clone();
        let mut mean_per_item = zeros.clone();
        for (id, row) in ids.into_iter().zip(totals.chunks_exact(models.len())) {
            let item = items.entry(id).or_insert_with(|| Item {
                readings: 0,
                gains: zeros.clone(),
            });
            item.readings += 1;
            // Average losses for this reading before giving its item a vote.
            let baseline = row[0] / n as f64;
            for ((sum, total), loss) in item
                .gains
                .values_mut()
                .zip(mean_per_reading.values_mut())
                .zip(&row[1..])
            {
                let gain = baseline - loss / n as f64;
                add(sum, gain)?;
                add(total, gain)?;
            }
        }
        for value in mean_per_reading.values_mut() {
            *value /= source.rows as f64;
        }
        for item in items.values_mut() {
            for (gain, sum) in item.gains.values_mut().zip(mean_per_item.values_mut()) {
                *gain /= item.readings as f64;
                add(sum, *gain)?;
            }
        }
        for value in mean_per_item.values_mut() {
            *value /= items.len() as f64;
        }
        Ok(Comparison {
            source,
            folds,
            group: self.group.into(),
            target: self.target.into(),
            reference: self.reference.into(),
            repeats: meta,
            forecasts_per_model,
            items,
            mean_per_item,
            mean_per_reading,
        })
    }
}
