//! Independent replay on the exported class-1 probabilities. Group equal
//! values before updating precision; never let input order settle a tie.
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};

/// Reconstructed, never trusted from the manifest. Index 0 is the 1% budget.
#[derive(Serialize)]
pub(in crate::compare) struct Review {
    pub rows: usize,
    pub positives: usize,
    pub budgets: Vec<Budget>,
}

#[derive(Serialize)]
pub(in crate::compare) struct Budget {
    pub reviewed: usize,
    pub mean: f64,
    pub min: usize,
    pub max: usize,
}

// Small groups may have no positives or no negatives. Their queues are
// still defined even when AP or AUC would have no denominator.
pub(super) fn review(rows: Vec<(f64, usize)>) -> Review {
    ranked(rows).0
}

// fixtures::score has checked the widths, winners, labels and probabilities.
pub(super) fn diagnostics(y: &[f32], predictions: &[f64], scores: &mut Value) -> Result<Review> {
    let mut matrix = [[0_usize; 2]; 2];
    let mut sum = 0.;
    let mut brier = 0.;
    let mut loss = 0.;
    for (&label, row) in y.iter().zip(predictions.as_chunks::<3>().0) {
        let label = label as usize;
        matrix[label][row[0] as usize] += 1;
        sum += row[2];
        brier += (row[2] - label as f64).powi(2);
        // Unlike the historical comparisons, do not cap the loss of a rare
        // confident miss. These two studies require a finite true-class loss.
        loss -= row[1 + label].ln();
    }
    let n = y.len() as f64;
    let rows = predictions
        .as_chunks::<3>()
        .0
        .iter()
        .zip(y)
        .map(|(row, &label)| (row[2], label as usize))
        .collect();
    let (review, wins, credit) = ranked(rows);
    let (hits, seen) = (review.positives, review.rows);
    ensure!(
        loss.is_finite() && hits > 0 && hits < seen,
        "expected both labels and finite binary loss"
    );
    scores["log_loss"] = json!(loss / n);
    scores["average_precision"] = json!(credit / hits as f64);
    scores["roc_auc"] = json!(wins / (hits as f64 * (seen - hits) as f64));
    scores["brier_score"] = json!(brier / n);
    scores["mean_probability"] = json!(sum / n);
    scores["positives"] = json!(hits);
    for (i, key) in [
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
    ]
    .into_iter()
    .enumerate()
    {
        scores[key] = json!(matrix[i / 2][i % 2]);
    }
    Ok(review)
}

pub(super) fn ranked(mut rows: Vec<(f64, usize)>) -> (Review, f64, f64) {
    rows.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut budgets = Vec::with_capacity(100);
    let (mut seen, mut hits, mut credit, mut wins) = (0, 0, 0., 0.);
    for group in rows.chunk_by(|a, b| a.0 == b.0) {
        let pos: usize = group.iter().map(|r| r.1).sum();
        while budgets.len() < 100 {
            let reviewed = (rows.len() as u128 * (budgets.len() + 1) as u128 / 100) as usize;
            if reviewed > seen + group.len() {
                break;
            }
            let take = reviewed - seen;
            let left = group.len() - take;
            budgets.push(Budget {
                reviewed,
                mean: hits as f64 + take as f64 * pos as f64 / group.len() as f64,
                min: hits + pos.saturating_sub(left),
                max: hits + pos.min(take),
            });
        }
        wins += (group.len() - pos) as f64 * (hits as f64 + 0.5 * pos as f64);
        seen += group.len();
        hits += pos;
        credit += pos as f64 * (hits as f64 / seen as f64);
    }
    (
        Review {
            rows: seen,
            positives: hits,
            budgets,
        },
        wins,
        credit,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn positives_in_mixed_ties_and_an_extreme_miss() -> Result<()> {
        let mut s = json!({});
        let review = diagnostics(
            &[1., 0., 1., 0.],
            &[1., 0.25, 0.75, 1., 0.25, 0.75, 0., 1., 1e-50, 0., 1., 0.],
            &mut s,
        )?;
        assert_eq!(s["roc_auc"], 0.625);
        assert_eq!(s["average_precision"], (0.5 + 2. / 3.) / 2.);
        assert_eq!(s["false_negatives"], 1);
        assert!(s["log_loss"].as_f64().unwrap() > 28.);
        assert_eq!(review.budgets.len(), 100);
        assert_eq!(review.budgets[23].reviewed, 0);
        let first = &review.budgets[24];
        assert_eq!((first.min, first.mean, first.max), (0, 0.5, 1));
        assert_eq!(review.budgets[49].mean, 1.);
        assert_eq!(review.budgets[99].min, review.positives);
        Ok(())
    }
}
