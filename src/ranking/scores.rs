//! Score another ranker without a model or a materialized prediction matrix.
use super::{RankMetrics, RankingReport};
use crate::data::{Decoder, relevance};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{collections::HashMap, path::Path};

/// Incremental evaluation of external scores. Supply every candidate of a
/// query, including misses, in ascending query ID order. Memory depends on
/// the largest cutoff (at least ten), independently of query and file size.
///
/// ```
/// use tabrivet::RankingScores;
/// let mut scores = RankingScores::new(&[1, 3])?;
/// scores.push("a", 0, 0.9)?;
/// scores.push("a", 2, 0.8)?;
/// scores.push("a", 1, 0.6)?;
/// let report = scores.finish()?;
/// assert_eq!(report.at_k[1].mrr, 0.5);
/// assert_eq!(report.at_k[1].map, (0.5 + 2. / 3.) / 2.);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub struct RankingScores {
    metrics: RankMetrics,
    previous: String,
}

impl RankingScores {
    /// Supply 1–64 distinct cutoffs in 1..=65,536, in any order.
    pub fn new(cutoffs: &[usize]) -> Result<Self> {
        Ok(Self {
            metrics: RankMetrics::with_cutoffs(cutoffs)?,
            previous: String::new(),
        })
    }

    /// Add one grade (0..=31) and finite score, higher first. Trimmed IDs
    /// are compared as 1–256 UTF-8 bytes without control characters. Ties
    /// preserve input order, including signed zeros. An invalid row changes
    /// neither the counts nor the current query.
    pub fn push(&mut self, group: &str, grade: u8, score: f64) -> Result<()> {
        let key = group.trim();
        ensure!(
            (1..=256).contains(&key.len()) && !key.contains(char::is_control),
            "expected a group of 1..256 bytes without control characters"
        );
        ensure!(key >= self.previous.as_str(), "groups must be sorted");
        ensure!(grade <= 31, "expected relevance in 0..31");
        let changed = key != self.previous;
        self.metrics.add(changed, grade.into(), score)?;
        if changed {
            key.clone_into(&mut self.previous);
        }
        Ok(())
    }

    /// Include the final query. Requires at least one positive grade.
    pub fn finish(self) -> Result<RankingReport> {
        self.metrics.report()
    }
}

/// Column mapping for a labeled CSV containing external ranking scores.
/// Use `scores` for a separate prediction export in exactly the same row
/// order. Without `row_id`, equal-length permutations cannot be detected.
#[derive(Clone, Copy, Debug)]
pub struct RankingCsv<'a> {
    /// Query ID in the labeled input, sorted as in [`RankingScores::push`].
    pub group: &'a str,
    /// Integer relevance in the labeled input, from 0 to 31.
    pub target: &'a str,
    /// Score column in the combined CSV or the separate export.
    pub score: &'a str,
    /// Optional separate score CSV, one row per labeled candidate.
    pub scores: Option<&'a Path>,
    /// Optional shared column to compare exactly, including whitespace.
    /// Use a distinct nonblank ID per candidate; uniqueness is not checked.
    pub row_id: Option<&'a str>,
}

/// Metrics and fingerprints of the complete files actually consumed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RankingCsvReport {
    #[serde(flatten)]
    pub report: RankingReport,
    pub input_sha256: String,
    /// `None` for a single combined CSV.
    pub scores_sha256: Option<String>,
}

fn column(columns: &HashMap<String, usize>, name: &str) -> Result<usize> {
    columns
        .get(name)
        .copied()
        .with_context(|| format!("missing CSV column {name:?}"))
}

impl<'a> RankingCsv<'a> {
    /// Read the `score` column from the labeled CSV by default.
    pub fn new(group: &'a str, target: &'a str) -> Self {
        Self {
            group,
            target,
            score: "score",
            scores: None,
            row_id: None,
        }
    }

    /// Read strictly quoted UTF-8 CSV with a header. All columns must be
    /// present in every record. Numeric fields and group IDs are trimmed.
    /// Scores are parsed as `f64`, without narrowing to model precision.
    ///
    /// ```
    /// use tabrivet::RankingCsv;
    /// # let dir = tempfile::tempdir()?;
    /// # let path = dir.path().join("lists.csv");
    /// # std::fs::write(&path, "query,relevant,score\na,1,2\na,0,1\n")?;
    /// let csv = RankingCsv::new("query", "relevant");
    /// let result = csv.report(&path, &[1, 5])?;
    /// assert_eq!(result.report.at_k[0].map, 1.);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn report(&self, input: &Path, cutoffs: &[usize]) -> Result<RankingCsvReport> {
        let mut metrics = RankingScores::new(cutoffs)?;
        ensure!(self.group != self.target, "group and target must differ");
        ensure!(
            self.scores.is_some() || (self.score != self.group && self.score != self.target),
            "score must differ from group and target in a combined CSV"
        );
        let (mut labels, columns) = Decoder::open_strict(input, true)?;
        let group = column(&columns, self.group)?;
        let target = column(&columns, self.target)?;
        let mut extra = self
            .scores
            .map(|path| Decoder::open_strict(path, true))
            .transpose()?;
        let names = extra.as_ref().map_or(&columns, |(_, names)| names);
        let score = column(names, self.score)?;
        let width = names.len();
        let ids = if let Some(name) = self.row_id {
            ensure!(extra.is_some(), "row ID requires a separate score CSV");
            ensure!(
                ![self.group, self.target, self.score].contains(&name),
                "row ID must differ from group, target and score"
            );
            Some((column(&columns, name)?, column(names, name)?))
        } else {
            None
        };
        let mut row = 0;
        while let Some(fields) = labels.read()? {
            row += 1;
            ensure!(
                fields.len() == columns.len(),
                "data row {row}: expected {} columns, got {}",
                columns.len(),
                fields.len()
            );
            let predictions = if let Some((reader, _)) = &mut extra {
                let record = reader
                    .read()?
                    .with_context(|| format!("missing score row {row}"))?;
                ensure!(
                    record.len() == width,
                    "score row {row}: expected {width} columns, got {}",
                    record.len()
                );
                record
            } else {
                fields
            };
            if let Some((left, right)) = ids {
                let id = fields.raw_field(left);
                ensure!(
                    !id.trim().is_empty() && id == predictions.raw_field(right),
                    "data row {row}: blank or mismatched row ID"
                );
            }
            let grade = relevance(fields.raw_field(target).trim(), row)?;
            let value = predictions
                .raw_field(score)
                .trim()
                .parse::<f64>()
                .with_context(|| format!("data row {row}: invalid score in {}", self.score))?;
            metrics
                .push(fields.raw_field(group), grade, value)
                .with_context(|| format!("data row {row}"))?;
        }
        let scores_sha256 = if let Some((mut reader, _)) = extra {
            ensure!(
                reader.read()?.is_none(),
                "extra score rows after {row} candidates"
            );
            Some(reader.into_sha256()?)
        } else {
            None
        };
        Ok(RankingCsvReport {
            report: metrics.finish()?,
            input_sha256: labels.into_sha256()?,
            scores_sha256,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{matrix::CsrMatrix, ranking::report_shortlists};
    use sha2::{Digest, Sha256};
    use std::fs;

    #[test]
    fn failed_transition_keeps_current_query_and_f64_order() -> Result<()> {
        let mut scores = RankingScores::new(&[1, 2, 3])?;
        scores.push(" a ", 0, 1.)?;
        for (id, grade, value) in [
            ("b", 1, f64::NAN),
            ("a", 1, f64::NEG_INFINITY),
            ("a", 32, 2.),
            (" ", 1, 0.),
            ("A", 0, 1.),
            ("a\nb", 1, 0.),
        ] {
            assert!(scores.push(id, grade, value).is_err());
        }
        scores.push("a", 31, 1. + f64::EPSILON)?;
        scores.push("b", 0, -0.)?;
        scores.push("b", 1, 0.)?;
        scores.push("c", 0, f64::MAX)?;
        let report = scores.finish()?;
        assert_eq!(report.metrics.rows(), 5);
        assert_eq!(report.at_k[0].map, 0.5);
        assert_eq!(report.at_k[1].map, 0.75);
        assert!(report.at_k.iter().all(|r| r.map == r.mrr));
        Ok(())
    }

    #[test]
    fn both_csv_layouts_match_sparse_truth_and_hash_exact_bytes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("labeled.csv");
        let export = dir.path().join("scores.csv");
        let data = "q,y,id,x\r\n\"a,1\",0,001,1\r\n\"a,1\",2.0,002,1.0000000000000002\r\n\"a,1\",31,003,-5\r\nb,0,4,1";
        let values = "x,id\n1,001\n1.0000000000000002,002\n-5,003\n1,4\n";
        fs::write(&input, data)?;
        fs::write(&export, values)?;
        let mut csv = RankingCsv {
            score: "x",
            ..RankingCsv::new("q", "y")
        };
        let cutoffs = [5, 1, 2];
        let combined = csv.report(&input, &cutoffs)?;
        assert!(combined.scores_sha256.is_none());
        assert_eq!(combined.input_sha256, hex::encode(Sha256::digest(data)));
        csv.scores = Some(&export);
        csv.row_id = Some("id");
        let paired = csv.report(&input, &cutoffs)?;
        assert_eq!(
            paired.scores_sha256,
            Some(hex::encode(Sha256::digest(values)))
        );
        assert_eq!(combined.report, paired.report);
        let truth = CsrMatrix::from_triplets(2, 4, [(0, 1, 2.), (0, 2, 31.)])?;
        assert_eq!(
            paired.report,
            report_shortlists(&truth, [vec![1, 0, 2], vec![3]], &cutoffs)?
        );
        Ok(())
    }

    #[test]
    fn neither_csv_can_silently_truncate_or_misalign() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("labels.csv");
        let export = dir.path().join("scores.csv");
        let mut csv = RankingCsv::new("q", "y");
        for bad in [
            "q,y,score\nx,1,NaN",
            "q,y,score\nx,2,",
            "q,y,score\nx,1.00000001,0",
            "q,y,score\nx,0,1",
            "q,y,score\nx,1,1\na,2,2",
            "q,y,score\nx,2,1\nx,0",
            "q,y,score\nx,2,1\nx,1,\"0",
            "q,y,score,score\nx,1,1,0",
            "q,y,score,junk\nx,2,1,br\"oken",
            "q,y\nx,1",
        ] {
            fs::write(&input, bad)?;
            assert!(csv.report(&input, &[1]).is_err(), "{bad}");
        }
        fs::write(&input, "q,y,id\nx,1,01\nx,0,2\n")?;
        csv.scores = Some(&export);
        csv.row_id = Some("id");
        for bad in [
            "score,id\n1,01",
            "score,id\n1,01\n2,2\n3,3",
            "score,id\n1,2\n2,01",
            "score,id\n1,1\n2,2",
            "score,id\n1,01\n2,2 ",
            "score,id\n1,01\n2",
            "score,id\n1,01\n2,2,3",
            "score,id\n1,01\n2,\"2",
            "score\n1\n2",
            "score,id\n1,01\n1e999,2",
        ] {
            fs::write(&export, bad)?;
            assert!(csv.report(&input, &[1]).is_err(), "{bad}");
        }
        Ok(())
    }
}
