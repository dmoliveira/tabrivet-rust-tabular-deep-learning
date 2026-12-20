//! Retrospective counts for outcomes that arrive out of order.
use super::{TimeOrder, clock::check_key};
use crate::data::{Dataset, Decoder};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::path::Path;

/// Compare the binary labels available at each cutoff with all observed
/// outcomes for the same prediction window. Input order does not matter.
/// This computes diagnostics only; it does not write a split.
///
/// ```
/// use tabrivet::data::{LabelAudit, TimeOrder};
/// # let dir = tempfile::tempdir()?;
/// # let path = dir.path().join("orders.csv");
/// # std::fs::write(&path, "bought,arrived,late\n10,20,1\n12,15,0\n10,,\n")?;
/// let mut audit = LabelAudit::new("bought", "arrived", "late");
/// audit.order = TimeOrder::Integer;
/// let report = audit.report(&path, "10", "20")?;
/// // A delivery at 20 was not known strictly before test started.
/// assert_eq!(report.validation.visible.positive_rate, Some(0.0));
/// assert_eq!(report.validation.eventual.positive_rate, Some(0.5));
/// assert_eq!(report.validation.unobserved, 1);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LabelAudit {
    /// Time at which a prediction would be made.
    pub origin: String,
    /// First time the outcome became observable, at or after the origin.
    pub available: String,
    /// Binary outcome, `0` or `1`. Leave both outcome and availability
    /// empty when the outcome was never observed.
    pub target: String,
    /// Same comparison for both time columns and both cutoffs.
    pub order: TimeOrder,
}

/// Observed labels only. The positive rate is undefined for zero labels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct LabelCounts {
    pub rows: u64,
    pub positives: u64,
    pub positive_rate: Option<f64>,
}

/// Counts within one prediction window, irrespective of arrival order.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct LabelWindow {
    /// Available strictly before the next boundary. All observed test
    /// labels are visible because test has no right boundary.
    pub visible: LabelCounts,
    /// Available at or after the next boundary.
    pub excluded: LabelCounts,
    /// Visible plus excluded. For retrospective analysis only.
    pub eventual: LabelCounts,
    /// Neither an outcome nor an availability timestamp was recorded.
    pub unobserved: u64,
}

/// All rows are assigned by origin, including rows without outcomes.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LabelReport {
    pub input: Dataset,
    pub columns: LabelAudit,
    pub validation_start: String,
    pub test_start: String,
    pub fit: LabelWindow,
    pub validation: LabelWindow,
    pub test: LabelWindow,
}

#[derive(Default)]
struct Tally {
    visible: [u64; 2],
    excluded: [u64; 2],
    unobserved: u64,
}

impl Tally {
    fn finish(self) -> LabelWindow {
        fn counts([negative, positives]: [u64; 2]) -> LabelCounts {
            let rows = negative + positives;
            LabelCounts {
                rows,
                positives,
                positive_rate: (rows > 0).then(|| positives as f64 / rows as f64),
            }
        }
        LabelWindow {
            visible: counts(self.visible),
            excluded: counts(self.excluded),
            eventual: counts(std::array::from_fn(|i| self.visible[i] + self.excluded[i])),
            unobserved: self.unobserved,
        }
    }
}

impl LabelAudit {
    /// Use three distinct CSV columns and fixed-width text time keys by default.
    pub fn new(
        origin: impl Into<String>,
        available: impl Into<String>,
        target: impl Into<String>,
    ) -> Self {
        Self {
            origin: origin.into(),
            available: available.into(),
            target: target.into(),
            order: TimeOrder::Text,
        }
    }

    /// Read a strict UTF-8 CSV once in constant space. Origins equal to
    /// a boundary enter the later window. Tied origins stay together.
    /// The two cutoffs must increase. Use one time zone and precision for
    /// all keys; text order does not parse calendar dates.
    pub fn report(
        &self,
        input: &Path,
        validation_start: &str,
        test_start: &str,
    ) -> Result<LabelReport> {
        check_key(validation_start)?;
        check_key(test_start)?;
        ensure!(
            self.order.compare(validation_start, test_start)?.is_lt(),
            "validation must start before test"
        );
        let (mut decoder, columns) = Decoder::open_strict(input, true)?;
        let lookup = |column: &str| {
            columns
                .get(column)
                .copied()
                .with_context(|| format!("missing CSV column {column}"))
        };
        let origin = lookup(&self.origin)?;
        let available = lookup(&self.available)?;
        let target = lookup(&self.target)?;
        ensure!(
            origin != available && available != target && target != origin,
            "use separate origin, availability and target columns"
        );
        let mut rows = 0_u64;
        let mut windows = [Tally::default(), Tally::default(), Tally::default()];
        while let Some(fields) = decoder.read()? {
            rows = rows.checked_add(1).context("CSV row count overflow")?;
            ensure!(
                fields.len() == columns.len(),
                "data row {rows}: wrong field count"
            );
            self.observe(
                &mut windows,
                [validation_start, test_start],
                fields.raw_field(origin),
                fields.raw_field(available),
                fields.raw_field(target),
            )
            .with_context(|| format!("data row {rows}"))?;
        }
        ensure!(rows > 0, "no data rows");
        let [fit, validation, test] = windows.map(Tally::finish);
        Ok(LabelReport {
            input: Dataset {
                rows,
                groups: None,
                sha256: decoder.into_sha256()?,
            },
            columns: self.clone(),
            validation_start: validation_start.to_owned(),
            test_start: test_start.to_owned(),
            fit,
            validation,
            test,
        })
    }

    fn observe(
        &self,
        windows: &mut [Tally; 3],
        [validation, test]: [&str; 2],
        origin: &str,
        available: &str,
        target: &str,
    ) -> Result<()> {
        check_key(origin)?;
        let (tally, end) = if self.order.compare(origin, validation)?.is_lt() {
            (&mut windows[0], Some(validation))
        } else if self.order.compare(origin, test)?.is_lt() {
            (&mut windows[1], Some(test))
        } else {
            (&mut windows[2], None)
        };
        if available.is_empty() && target.is_empty() {
            tally.unobserved += 1;
            return Ok(());
        }
        ensure!(
            !available.is_empty() && !target.is_empty(),
            "availability and target must both be present or both empty"
        );
        check_key(available)?;
        ensure!(
            !self.order.compare(available, origin)?.is_lt(),
            "label precedes its origin"
        );
        let label = match target.trim() {
            "0" => 0,
            "1" => 1,
            _ => bail!("expected binary target 0 or 1"),
        };
        if let Some(end) = end
            && !self.order.compare(available, end)?.is_lt()
        {
            tally.excluded[label] += 1;
        } else {
            tally.visible[label] += 1;
        }
        Ok(())
    }
}
