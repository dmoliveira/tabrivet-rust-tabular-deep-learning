use super::{Dataset, LabelUse, Outer, Role, Split};
use crate::{FoldExport, Task, data::Decoder};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

/// Fingerprint of sorted, length-delimited group IDs and their row counts.
/// Separate from the full, order-sensitive source and selection file hashes.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Membership {
    pub groups: u64,
    pub rows: u64,
    pub sha256: String,
}

#[derive(Default)]
struct Members {
    groups: u64,
    rows: u64,
    hash: Sha256,
}

impl Members {
    fn add(&mut self, id: &str, rows: u64) {
        self.groups += 1;
        self.rows += rows;
        self.hash.update((id.len() as u64).to_le_bytes());
        self.hash.update(id.as_bytes());
        self.hash.update(rows.to_le_bytes());
    }

    fn finish(self) -> Membership {
        Membership {
            groups: self.groups,
            rows: self.rows,
            sha256: hex::encode(self.hash.finalize()),
        }
    }
}

/// One row of `fits`, indexed by the CSV's `fold` column.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fit {
    pub predictions: Role,
    pub training_and_preprocessing: Membership,
    pub held_out: Membership,
}

/// Compact companion to one outer fold's export. The fixed selection
/// membership applies to every fit. No paths, individual IDs or labels.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lineage {
    pub rule: String,
    pub split: Split,
    pub outer: usize,
    pub training_seed: u64,
    pub recipe_sha256: String,
    pub source: Dataset,
    pub selection: Dataset,
    pub checkpoint_groups: Membership,
    pub fits: Vec<Fit>,
    pub predictions_sha256: String,
}

impl Outer<'_> {
    pub(super) fn lineage(
        &self,
        predictions_sha256: String,
        check: impl Fn() -> Result<()>,
    ) -> Result<Lineage> {
        let plan = self.plan;
        let cfg = &plan.config;
        let mut checkpoint = Members::default();
        for (key, &rows) in &plan.fixed_ids {
            ensure!(self.assignment(key).is_none(), "checkpoint overlaps source");
            checkpoint.add(key, rows);
        }
        let mut fits = Vec::new();
        for slot in 0..=plan.split.inner_folds {
            check()?;
            let predictions = self.role(slot);
            let mut train = Members::default();
            let mut held = Members::default();
            for (id, assigned) in self.routes.plan().assignments() {
                let rows = self
                    .routes
                    .plan()
                    .group_rows(id)
                    .context("missing group count")?;
                if assigned == slot {
                    held.add(id, rows);
                } else if assigned != plan.split.inner_folds {
                    self.check_label(predictions, LabelUse::Training, id)?;
                    train.add(id, rows);
                }
            }
            ensure!(
                held.groups > 0 && train.groups > 0,
                "empty nested partition"
            );
            fits.push(Fit {
                predictions,
                training_and_preprocessing: train.finish(),
                held_out: held.finish(),
            });
        }
        let recipe = (
            cfg.version,
            self.routes.summary().group,
            &cfg.schema,
            &cfg.model,
            &cfg.training,
        );
        Ok(Lineage {
            rule: "nested_group_rows_v1".into(),
            split: plan.split,
            outer: self.number,
            training_seed: cfg.training.seed,
            recipe_sha256: hex::encode(Sha256::digest(serde_json::to_vec(&recipe)?)),
            source: plan.summary().input.clone(),
            selection: plan.selection.clone(),
            checkpoint_groups: checkpoint.finish(),
            fits,
            predictions_sha256,
        })
    }

    /// Rebuild membership from the requested plan, then check both inputs
    /// and every ordered prediction against `lineage.json`. A global
    /// [`FoldExport`] or an unverified legacy file cannot pass this check.
    /// Trust the producer: hashes do not authenticate a model's history.
    pub fn verify(&self, directory: &Path) -> Result<Lineage> {
        let file = directory.join("lineage.json");
        if !file.try_exists()? {
            if FoldExport::open(directory).is_ok_and(|f| f.source().groups.is_some()) {
                bail!("unverified for nested training: global out-of-fold predictions");
            }
            bail!("unverified predictions: missing nested lineage");
        }
        let mut bytes = Vec::new();
        let limit = 1024 * 1024;
        File::open(file)?.take(limit + 1).read_to_end(&mut bytes)?;
        ensure!(bytes.len() as u64 <= limit, "oversized nested lineage");
        let record: Lineage = serde_json::from_slice(&bytes).context("invalid nested lineage")?;
        ensure!(
            record == self.lineage(record.predictions_sha256.clone(), || Ok(()))?,
            "nested lineage differs from requested partition, inputs or recipe"
        );
        let cfg = &self.plan.config;
        ensure!(
            self.routes.selection(&cfg.data.validation, || Ok(()))? == record.selection,
            "selection changed after planning"
        );
        let (mut scores, columns) = Decoder::open_strict(&directory.join("out-of-fold.csv"), true)?;
        let mut names = vec![
            "source_row".to_owned(),
            "fold".into(),
            if cfg.schema.task == Task::Ranking {
                "score"
            } else {
                "prediction"
            }
            .into(),
        ];
        if cfg.schema.task.is_classification() {
            names.extend((0..cfg.schema.classes.unwrap_or(2)).map(|i| format!("probability_{i}")));
        }
        ensure!(
            columns.len() == names.len()
                && names
                    .iter()
                    .enumerate()
                    .all(|(i, n)| columns.get(n) == Some(&i)),
            "unexpected nested prediction columns"
        );
        self.routes.source_order(
            || Ok(()),
            None,
            |row, slot, _| {
                let fields = scores.read()?.context("missing nested prediction")?;
                let mut digits = itoa::Buffer::new();
                ensure!(
                    fields.len() == names.len()
                        && fields.raw_field(0) == digits.format(row)
                        && fields.raw_field(1) == digits.format(slot)
                        && (2..names.len())
                            .all(|i| fields.field(i).parse::<f64>().is_ok_and(f64::is_finite)),
                    "invalid nested prediction at source row {row}"
                );
                Ok(())
            },
        )?;
        ensure!(scores.read()?.is_none(), "extra nested prediction");
        ensure!(
            scores.into_sha256()? == record.predictions_sha256,
            "nested predictions changed"
        );
        Ok(record)
    }
}
