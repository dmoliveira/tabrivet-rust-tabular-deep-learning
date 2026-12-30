use super::*;
use crate::data::folds::crossed::{CrossedSplit, Tracker};

impl CsvFolds {
    /// Audit one pair of independently fitted group folds on the same CSV.
    ///
    /// Both plans must use distinct columns in the same canonical source and
    /// have the same original fingerprint. Each scan verifies that source
    /// again. Empty or invalid IDs are rejected on either axis. The byte limit
    /// uses [`CrossedSplit::bytes`] and excludes the CSV decoder buffers.
    pub fn crossed(
        &self,
        other: &CsvFolds,
        left_fold: usize,
        right_fold: usize,
        max_bytes: usize,
    ) -> Result<CrossedSplit> {
        ensure!(
            self.path == other.path
                && self.group != other.group
                && self.input.rows == other.input.rows
                && self.input.sha256 == other.input.sha256,
            "crossed plans require distinct columns in the same unchanged source"
        );
        let rows = usize::try_from(self.input.rows).context("CSV row count exceeds usize")?;
        let mut tracker = Tracker::new(
            &self.plan,
            &other.plan,
            left_fold,
            right_fold,
            rows,
            max_bytes,
        )?;
        self.crossed_scan(other, |a, b| tracker.record(a, b))?;
        tracker.finish_first()?;
        self.crossed_scan(other, |a, b| tracker.audit_row(a, b))?;
        tracker.finish()
    }

    fn crossed_scan(
        &self,
        other: &CsvFolds,
        mut emit: impl FnMut(&str, &str) -> Result<()>,
    ) -> Result<()> {
        let (rows, columns) = Rows::columns(&self.path, &self.group, &[&other.group])?;
        let left = rows.column;
        let right = columns[0];
        self.visit(
            rows,
            || Ok(()),
            |row, _, fields| {
                let other_id = key(fields.raw_field(right), row)?;
                ensure!(
                    other_id.trim() == other_id,
                    "data row {row}: group ID must be trimmed"
                );
                emit(fields.raw_field(left), other_id)
            },
        )
    }
}
