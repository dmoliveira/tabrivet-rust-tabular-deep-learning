//! How many class-1 rows can a fixed review budget reach? Reuse the exact
//! descending logit groups from the ROC/AP pass, including ties across files.
use serde::Serialize;

/// Binary retrieval quality on one labeled split, ordered by class-1 score.
/// This describes a fixed-capacity queue, not a saved probability threshold.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReviewReport {
    pub rows: u64,
    pub positives: u64,
    /// Fraction of all rows with label 1. Random review has this expected precision.
    pub prevalence: f64,
    pub budgets: Vec<ReviewAtPercent>,
}

/// A review limit rounded **down** to whole rows. The expected values average
/// over every ordering of a boundary tie; no random sampling is performed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReviewAtPercent {
    pub percent: u8,
    pub reviewed: u64,
    /// Fewest and most positives reachable by breaking ties differently.
    pub min_positives: u64,
    pub max_positives: u64,
    pub expected_positives: f64,
    /// Expected positives / reviewed. Undefined for an empty queue.
    pub precision: Option<f64>,
    /// Expected positives / all positives. Undefined without positive labels.
    pub recall: Option<f64>,
    /// Expected precision / prevalence. Undefined if either denominator is zero.
    pub lift: Option<f64>,
    /// Present only when a tie group straddles the last available place.
    pub tie: Option<ReviewTie>,
}

/// Equally scored rows at a review boundary, including the unreviewed part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ReviewTie {
    pub rows: u64,
    pub positives: u64,
    pub taken: u64,
}

pub(super) fn budget(rows: u64, percent: u8) -> u64 {
    (u128::from(rows) * u128::from(percent) / 100) as u64
}

impl ReviewTie {
    // Every subset takes at least m - negatives and at most min(m, positives).
    // Each tied row has the same chance m / rows of occupying a place.
    // See proofs/Review.lean for attainability and widened product bounds.
    fn contribution(self) -> (u64, u64, u128, u64) {
        (
            self.taken.saturating_sub(self.rows - self.positives),
            self.taken.min(self.positives),
            u128::from(self.taken) * u128::from(self.positives),
            self.rows.max(1),
        )
    }
}

impl ReviewReport {
    /// Default whole percentages for the CLI chart and example playbook.
    pub const DEFAULT_PERCENTAGES: &[u8] = &[1, 5, 10, 20, 50, 100];

    pub(super) fn new(rows: u64, positives: u64, count: usize) -> Self {
        Self {
            rows,
            positives,
            prevalence: positives as f64 / rows as f64,
            budgets: Vec::with_capacity(count),
        }
    }

    pub(super) fn advance(&mut self, percentages: &[u8], above: [u64; 2], [neg, pos]: [u64; 2]) {
        let before = above[0] + above[1];
        let rows = neg + pos;
        // Several percentages can round to the same budget, or cut the
        // same tie. Emit all of them before moving past this score.
        while let Some(&percent) = percentages.get(self.budgets.len()) {
            let reviewed = budget(self.rows, percent);
            if reviewed > before + rows {
                break;
            }
            let tied = ReviewTie {
                rows,
                positives: pos,
                taken: reviewed - before,
            };
            let (low, high, numerator, denominator) = tied.contribution();
            let min_positives = above[1] + low;
            let max_positives = above[1] + high;
            let expected_positives = (above[1] as f64 + numerator as f64 / denominator as f64)
                .clamp(min_positives as f64, max_positives as f64);
            let precision = (reviewed > 0).then(|| expected_positives / reviewed as f64);
            self.budgets.push(ReviewAtPercent {
                percent,
                reviewed,
                min_positives,
                max_positives,
                expected_positives,
                precision,
                recall: (self.positives > 0).then(|| expected_positives / self.positives as f64),
                lift: precision
                    .filter(|_| self.positives > 0)
                    .map(|p| p / self.prevalence),
                tie: (tied.taken > 0 && tied.taken < rows).then_some(tied),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{ClassificationScores, Scores};
    use anyhow::{Result, ensure};

    #[test]
    fn every_boundary_matches_all_subsets_of_a_spilled_tie() -> Result<()> {
        // Eight rows, one clear positive above six tied rows and a negative below.
        // The tied group includes both signs of zero and crosses three spill files.
        let mut scores = Scores::<2>::default();
        for (z, y) in [
            (0., 0),
            (-0., 1),
            (-1., 0),
            (0., 0),
            (0., 1),
            (1., 1),
            (-0., 0),
            (0., 0),
        ] {
            scores.push(z, y)?;
        }
        let percentages: Vec<_> = (1..=100).collect();
        let mut review = ReviewReport::new(8, 3, percentages.len());
        scores.finish(|above, group| review.advance(&percentages, above, group))?;
        assert_eq!(review.budgets.len(), 100);
        for b in &review.budgets {
            let k = u32::from(b.percent) * 8 / 100;
            assert_eq!(b.reviewed, u64::from(k));
            let m = k.saturating_sub(1).min(6);
            let hits: Vec<_> = (0_u32..64)
                .filter(|mask| mask.count_ones() == m)
                .map(|mask| u64::from(k > 0) + u64::from((mask & 3).count_ones()))
                .collect();
            let mean = hits.iter().sum::<u64>() as f64 / hits.len() as f64;
            assert_eq!(b.min_positives, *hits.iter().min().unwrap());
            assert_eq!(b.max_positives, *hits.iter().max().unwrap());
            assert!((b.expected_positives - mean).abs() < 1e-15);
            assert_eq!(
                b.tie.map(|t| t.taken),
                (1..6).contains(&m).then_some(u64::from(m))
            );
            assert_eq!(b.precision.is_none(), k == 0);
            assert_eq!(b.lift.is_none(), k == 0);
            assert!((b.recall.unwrap() - mean / 3.).abs() < 1e-15);
        }
        assert_eq!(review.budgets.last().unwrap().lift, Some(1.));
        Ok(())
    }

    #[test]
    fn scarce_rows_missing_classes_and_saturated_probabilities() -> Result<()> {
        for percentages in [&[0][..], &[101], &[1, 1], &[20, 10]] {
            assert!(
                ClassificationScores::new(2)?
                    .with_review(percentages)
                    .is_err()
            );
        }
        assert!(ClassificationScores::new(3)?.with_review(&[10]).is_err());
        for label in [0, 1] {
            let mut scores = ClassificationScores::new(2)?.with_review(&[1, 50, 100])?;
            scores.push_logits(label, &[10_000.])?;
            scores.push_logits(label, &[10_001.])?;
            let r = scores.finish()?.review.unwrap();
            assert_eq!(r.budgets[0].reviewed, 0);
            assert_eq!(r.budgets[0].recall, (label == 1).then_some(0.));
            assert_eq!(r.budgets[1].tie, None);
            assert_eq!(r.budgets[1].precision, Some(label as f64));
            assert_eq!(r.budgets[1].lift, (label == 1).then_some(1.));
            assert_eq!(r.budgets[2].recall, (label == 1).then_some(1.));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_review_limits_and_tie_bounds() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Review.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(text.lines().count() == 10, "incomplete review fixture");
        for line in text.lines() {
            let v = line
                .split_ascii_whitespace()
                .map(str::parse::<u128>)
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(v.len() == 11);
            let k = budget(v[0].try_into()?, v[1].try_into()?);
            let rows = (v[3] + v[4]).try_into()?;
            let tie = ReviewTie {
                rows,
                positives: v[4].try_into()?,
                taken: k.saturating_sub(v[2].try_into()?).min(rows),
            };
            let (lo, hi, num, den) = tie.contribution();
            assert_eq!(
                [
                    k.into(),
                    tie.taken.into(),
                    lo.into(),
                    hi.into(),
                    num,
                    den.into()
                ],
                v[5..]
            );
        }
        Ok(())
    }
}
