//! Read a combined CSV or two labeled/prediction files in lockstep.
mod folds;
pub use folds::{FoldExport, FoldPredictions, repeated};

use super::{Decoder, csv::Fields};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, path::Path};

struct File {
    reader: Decoder,
    columns: HashMap<String, usize>,
}

impl File {
    fn open(path: &Path) -> Result<Self> {
        let (reader, columns) = Decoder::open_strict(path, true)?;
        Ok(Self { reader, columns })
    }

    fn column(&self, name: &str) -> Result<usize> {
        self.columns
            .get(name)
            .copied()
            .with_context(|| format!("missing CSV column {name:?}"))
    }
}

pub(crate) struct AlignedCsv<'a> {
    labels: File,
    extra: Option<File>,
    ids: Option<(usize, usize)>,
    folds: Option<folds::Check<'a>>,
}

impl AlignedCsv<'_> {
    pub fn open(input: &Path, scores: Option<&Path>, row_id: Option<&str>) -> Result<Self> {
        let labels = File::open(input)?;
        let extra = scores.map(File::open).transpose()?;
        let ids = if let Some(name) = row_id {
            let right = extra
                .as_ref()
                .context("row ID requires a separate score CSV")?;
            Some((labels.column(name)?, right.column(name)?))
        } else {
            None
        };
        Ok(Self {
            labels,
            extra,
            ids,
            folds: None,
        })
    }

    pub fn separate(&self) -> bool {
        self.extra.is_some()
    }

    pub fn label(&self, name: &str) -> Result<usize> {
        let index = self.labels.column(name)?;
        ensure!(
            self.ids.is_none_or(|(left, _)| left != index),
            "row ID must differ from {name}"
        );
        Ok(index)
    }

    pub fn score(&self, name: &str) -> Result<usize> {
        let index = self.extra.as_ref().unwrap_or(&self.labels).column(name)?;
        ensure!(
            self.ids.is_none_or(|(_, right)| right != index),
            "row ID must differ from {name}"
        );
        Ok(index)
    }

    pub fn visit(
        mut self,
        mut push: impl FnMut(u64, Fields<'_>, Fields<'_>) -> Result<()>,
    ) -> Result<(String, Option<String>)> {
        let mut row = 0;
        let skip = self.folds.as_ref().map_or(0, |check| check.skip());
        while let Some(fields) = self.labels.reader.read()? {
            row += 1;
            ensure!(
                fields.len() == self.labels.columns.len(),
                "data row {row}: expected {} columns, got {}",
                self.labels.columns.len(),
                fields.len()
            );
            // An unscored backtest prefix still contributes to the full
            // file digest and must be well-formed, including unused fields.
            if row <= skip {
                continue;
            }
            let predictions = if let Some(file) = &mut self.extra {
                let record = file
                    .reader
                    .read()?
                    .with_context(|| format!("missing score row {row}"))?;
                ensure!(
                    record.len() == file.columns.len(),
                    "score row {row}: expected {} columns, got {}",
                    file.columns.len(),
                    record.len()
                );
                record
            } else {
                fields
            };
            if let Some((left, right)) = self.ids {
                let id = fields.raw_field(left);
                ensure!(
                    !id.trim().is_empty() && id == predictions.raw_field(right),
                    "data row {row}: blank or mismatched row ID"
                );
            }
            if let Some(check) = &mut self.folds {
                check.push(row, fields, predictions)?;
            }
            push(row, fields, predictions)?;
        }
        let input_sha256 = self.labels.reader.into_sha256()?;
        let scores_sha256 = if let Some(mut file) = self.extra {
            ensure!(
                file.reader.read()?.is_none(),
                "extra score rows after {row} rows"
            );
            let bytes = file.reader.bytes_read();
            let digest = file.reader.into_sha256()?;
            if let Some(check) = self.folds {
                check.finish(row, &input_sha256, bytes, &digest)?;
            }
            Some(digest)
        } else {
            None
        };
        Ok((input_sha256, scores_sha256))
    }
}
