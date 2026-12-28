//! Nested group folds for learning from predictions. A global out-of-fold
//! feature can depend on the labels of another fold's test groups.
//!
//! Build a [`Plan`] once. For each outer fold, use [`Outer::run`] to fit
//! and export, or [`Outer::verify`] to check a saved export before reuse.
//! Fit the second stage on [`Role::InnerTraining`] rows only and evaluate
//! on [`Role::OuterEvaluation`] rows from the **same** directory.
mod export;
mod lineage;
pub use lineage::{Fit, Lineage, Membership};

use super::{Config, CsvFolds, Dataset, FoldOptions};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Both levels use the ordinary row-balanced [`crate::data::GroupFolds`]
/// rule. Inner ties are ranked afresh within each outer training set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Split {
    pub outer_folds: usize,
    pub inner_folds: usize,
    pub outer_seed: u64,
    pub inner_seed: u64,
}

/// The second stage may learn only from `InnerTraining` predictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case", deny_unknown_fields)]
pub enum Role {
    InnerTraining { inner: usize },
    OuterEvaluation,
}

/// All three can affect the selected predictor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabelUse {
    Training,
    Preprocessing,
    Checkpoint,
}

/// A validated source and a fixed selection file with entirely separate IDs.
/// Keep both immutable. Construct one [`Outer`] at a time to bound memory.
pub struct Plan {
    config: Config,
    source: CsvFolds,
    selection: Dataset,
    fixed_ids: BTreeMap<String, u64>,
    split: Split,
}

/// One outer evaluation and its inner cross-fits. Fold numbers start at zero.
pub struct Outer<'a> {
    plan: &'a Plan,
    number: usize,
    routes: CsvFolds,
}

impl Plan {
    /// Supply the ID column in both CSVs (ranking can infer the query column).
    /// All labels must be available. Source and selection IDs cannot overlap.
    pub fn new(config: &Config, group: Option<&str>, split: Split) -> Result<Self> {
        ensure!(config.model.shared_members == 1, "use one network per fit");
        ensure!(
            (2..=1024).contains(&split.inner_folds),
            "expected 2 to 1024 inner folds"
        );
        let options = FoldOptions {
            group,
            folds: split.outer_folds,
            split_seed: split.outer_seed,
            weight_column: None,
        };
        let source = options.plan(config, || Ok(()))?;
        let groups = source.plan().assignments().len();
        for (i, size) in source.plan().sizes().iter().enumerate() {
            ensure!(
                groups - size.groups >= split.inner_folds,
                "outer fold {i} has too few training groups for the inner folds"
            );
        }
        let (selection, fixed_ids) = source.nested_labels(config)?;
        Ok(Self {
            config: config.clone(),
            source,
            selection,
            fixed_ids,
            split,
        })
    }

    /// Outer evaluation group counts and original input fingerprint.
    pub fn summary(&self) -> crate::data::FoldSummary<'_> {
        self.source.summary()
    }

    pub fn outer(&self, number: usize) -> Result<Outer<'_>> {
        let routes =
            self.source
                .nested_routes(number, self.split.inner_folds, self.split.inner_seed)?;
        Ok(Outer {
            plan: self,
            number,
            routes,
        })
    }
}

impl Outer<'_> {
    fn role(&self, slot: usize) -> Role {
        if slot == self.plan.split.inner_folds {
            Role::OuterEvaluation
        } else {
            Role::InnerTraining { inner: slot }
        }
    }

    /// Which fit scores this source group? Unknown IDs have no assignment.
    pub fn assignment(&self, group: &str) -> Option<Role> {
        self.routes.plan().fold(group).map(|slot| self.role(slot))
    }

    /// Check an actual ID before consuming its label. The refit has access
    /// to all outer-training IDs; an inner fit must also omit its own holdout.
    /// Checkpoint selection always uses the disjoint fixed file.
    pub fn check_label(&self, fit: Role, usage: LabelUse, group: &str) -> Result<()> {
        if let Role::InnerTraining { inner } = fit {
            ensure!(inner < self.plan.split.inner_folds, "unknown inner fold");
        }
        if usage == LabelUse::Checkpoint {
            ensure!(
                self.plan.fixed_ids.contains_key(group),
                "not a fixed selection group"
            );
        } else {
            let role = self.assignment(group).context("not a source group")?;
            ensure!(
                role != Role::OuterEvaluation,
                "outer test label in {usage:?}"
            );
            ensure!(role != fit, "inner holdout label in {usage:?}");
        }
        Ok(())
    }

    /// Stream one-based physical data record numbers in original order.
    /// Discard results on error: the source digest is checked at end of file.
    pub fn visit(&self, mut emit: impl FnMut(u64, Role) -> Result<()>) -> Result<()> {
        self.routes
            .source_order(|| Ok(()), None, |row, slot, _| emit(row, self.role(slot)))
    }
}
