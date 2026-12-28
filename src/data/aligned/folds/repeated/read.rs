use super::super::{AlignedCsv, CSV, Check, FoldExport, Metrics, Report};
use super::*;
use crate::data::csv::key;
use serde::Deserialize;

// Require both seeds for this operation only. A single-export scorer can
// still read older reports without them.
#[derive(Deserialize)]
struct Metadata {
    split_seed: u64,
    training_seed: u64,
    target: Option<String>,
    #[serde(flatten)]
    report: Report,
}

pub(super) struct Verified {
    pub source: Dataset,
    pub folds: usize,
    pub split_seed: u64,
    pub training_seed: u64,
    pub sha256: String,
    pub ids: Vec<String>,
    pub assignment: Vec<usize>,
    pub losses: Vec<f64>,
}

fn number(text: &str) -> Result<f64> {
    let x: f64 = text
        .parse()
        .context("expected a numeric target or prediction")?;
    ensure!(x.is_finite(), "nonfinite target or prediction");
    Ok(x)
}

impl Plan<'_> {
    pub(super) fn read(&self, input: &Path, dir: &Path) -> Result<Verified> {
        let Metadata {
            split_seed,
            training_seed,
            target,
            report,
        } = FoldExport::read_report(dir)?;
        report.validate()?;
        ensure!(
            report.group.as_deref() == Some(self.group)
                && report.options.is_none()
                && report.axis.is_none()
                && matches!(report.pooled, Metrics::Regression { .. }),
            "expected a complete grouped regression export for {}",
            self.group
        );
        ensure!(
            target.as_deref().is_none_or(|t| t == self.target),
            "different report target"
        );
        let run = FoldExport {
            path: dir.join(CSV),
            report,
        };
        let mut csv = AlignedCsv::open(input, Some(&run.path), None)?;
        let group = csv.label(self.group)?;
        let target = csv.label(self.target)?;
        let (mut check, _) = Check::new(&run, &csv)?;
        let mut file = csv.extra.take().context("missing predictions")?;
        // Allocate from actual records, never an unchecked report count.
        // Preserve the original physical order for the file checksum.
        let mut predictions = Vec::new();
        while let Some(fields) = file.reader.read()? {
            ensure!(fields.len() == 3, "expected three forecast columns");
            let row = fields.raw_field(0).parse::<u64>()?;
            let fold = fields.raw_field(1).parse::<usize>()?;
            let mut digits = itoa::Buffer::new();
            ensure!(
                fields.raw_field(0) == digits.format(row)
                    && fields.raw_field(1) == digits.format(fold)
                    && (1..=run.source().rows).contains(&row)
                    && fold < run.folds(),
                "invalid forecast key"
            );
            predictions.push((row, fold, number(fields.field(2))?));
            ensure!(
                predictions.len() as u64 <= run.source().rows,
                "extra forecast"
            );
        }
        let bytes = file.reader.bytes_read();
        let sha256 = file.reader.into_sha256()?;
        ensure!(
            predictions.len() as u64 == run.source().rows,
            "incomplete forecast coverage"
        );
        predictions.sort_unstable_by_key(|p| p.0);
        let mut ids = Vec::new();
        let mut assignment = Vec::new();
        let mut losses = Vec::new();
        let mut membership = BTreeMap::new();
        let mut groups = vec![0_u64; run.folds()];
        for (i, (row, fold, value)) in predictions.into_iter().enumerate() {
            ensure!(row == i as u64 + 1, "duplicate or missing source record");
            let fields = csv.labels.reader.read()?.context("missing source record")?;
            ensure!(
                fields.len() == csv.labels.columns.len(),
                "wrong source width"
            );
            check.route(row, fields, fold)?;
            let id = key(fields.raw_field(group), row)?;
            ensure!(id == id.trim(), "untrimmed group ID");
            if let Some(prior) = membership.get(id) {
                ensure!(*prior == fold, "group {id} spans folds");
            } else {
                membership.insert(id.to_owned(), fold);
                groups[fold] += 1;
            }
            let loss = (value - number(fields.field(target))?).abs();
            ensure!(loss.is_finite(), "nonfinite absolute error");
            ids.push(id.to_owned());
            assignment.push(fold);
            losses.push(loss);
        }
        ensure!(csv.labels.reader.read()?.is_none(), "extra source records");
        let input_sha = csv.labels.reader.into_sha256()?;
        check.finish(losses.len() as u64, &input_sha, bytes, &sha256)?;
        for (count, part) in groups.iter().zip(&run.report.folds) {
            ensure!(
                Some(*count) == part.outer.groups,
                "wrong held-out group count"
            );
        }
        Ok(Verified {
            folds: run.folds(),
            source: run.report.source,
            split_seed,
            training_seed,
            sha256,
            ids,
            assignment,
            losses,
        })
    }
}
