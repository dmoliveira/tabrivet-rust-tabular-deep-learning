//! Position weights for one full query. Keep ranks separate from grades:
//! irrelevant and unsampled rows can still occupy a valuable position.
use super::{TopK, pairs};
use crate::RankWeighting;
use anyhow::{Result, ensure};
use std::sync::LazyLock;

#[cfg(test)]
mod tests;

/// One selected comparison, indexed from zero within the query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankNetPair {
    /// Row with the higher relevance grade, regardless of its current score.
    pub higher: usize,
    /// Row with the lower relevance grade.
    pub lower: usize,
    /// Fraction of this query's loss. Can be zero when both ranks exceed ten.
    pub weight: f64,
}

/// A RankNet sample and its normalized loss weights in training order.
#[derive(Debug, Clone, PartialEq)]
pub struct RankNetQuery {
    /// At most [`super::PAIRS_PER_QUERY`] comparisons. Weights sum to one.
    pub pairs: Vec<RankNetPair>,
    /// True only if NDCG weighting was requested but every swap had zero effect.
    pub uniform_fallback: bool,
}

// Rank zero denotes every position beyond the cutoff.
static DISCOUNTS: LazyLock<[f64; 11]> = LazyLock::new(|| {
    let mut table = [0.; 11];
    for (rank, value) in table.iter_mut().enumerate().skip(1) {
        *value = ((rank + 1) as f64).log2().recip();
    }
    table
});

fn ranks(scores: &[f32]) -> Result<Vec<u8>> {
    let mut top = TopK::new(10)?;
    for &score in scores {
        top.add(f64::from(score), ())?;
    }
    let mut ranks = vec![0; scores.len()];
    for (i, entry) in top.take().iter().enumerate() {
        ranks[entry.index as usize] = (i + 1) as u8;
    }
    Ok(ranks)
}

// The -1 terms of the two gains cancel. Compute directly instead of
// subtracting nearly equal whole DCGs. Grade 31 still fits an unsigned word.
fn swap(high: u8, low: u8, a: f64, b: f64) -> f64 {
    f64::from((1u32 << high) - (1u32 << low)) * (a - b).abs()
}

fn weights<'a>(labels: &'a [f32], ranks: &'a [u8]) -> impl Fn(usize, usize) -> f64 + 'a {
    let discounts = &*DISCOUNTS;
    move |h, l| {
        swap(
            labels[h] as u8,
            labels[l] as u8,
            discounts[ranks[h] as usize],
            discounts[ranks[l] as usize],
        )
    }
}

/// Inspect RankNet weights for a complete query without training a model.
///
/// Pass finite pre-update `scores` in input order and integer grades from
/// 0 to 31 with at least two distinct grades. Earlier rows win score ties.
/// For [`RankWeighting::NdcgAt10`], swap each selected pair's two positions
/// in the current order. The absolute change in NDCG@10 determines the
/// weight. Ideal DCG cancels when dividing by the sum over the sample.
/// Both modes select the same pairs, including any with weight zero.
///
/// Use the `grades` and `pair_seed` from [`crate::data::QueryPreview`] to
/// match a training update. The preview uses global CSV positions; add its
/// `first_row` to the local indices here. To match weights as well, the
/// scores must include the effects of any training dropout.
///
/// ```
/// use tabrivet::{RankWeighting, ranking::ranknet_pairs};
/// let mut grades = [0; 12];
/// grades[11] = 2;
/// // Equal scores keep input order: the only positive is in last place.
/// let q = ranknet_pairs(&grades, &[0.; 12], 42, RankWeighting::NdcgAt10)?;
/// assert_eq!(q.pairs.len(), 11);
/// assert!(q.pairs[0].weight > q.pairs[1].weight);
/// assert_eq!(q.pairs[10].weight, 0.); // swapping 11 and 12 doesn't affect ten
/// assert!(!q.uniform_fallback);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn ranknet_pairs(
    grades: &[u8],
    scores: &[f32],
    pair_seed: u64,
    weighting: RankWeighting,
) -> Result<RankNetQuery> {
    ensure!(
        grades.len() <= 65_536 && grades.len() == scores.len(),
        "expected one score per grade and at most 65536 candidates"
    );
    let labels: Vec<_> = grades.iter().map(|&y| f32::from(y)).collect();
    let selected = pairs(&labels, pair_seed)?;
    let positions = match weighting {
        RankWeighting::Uniform => {
            ensure!(
                scores.iter().all(|s| s.is_finite()),
                "non-finite ranking score"
            );
            None
        }
        RankWeighting::NdcgAt10 => Some(ranks(scores)?),
    };
    let weight = positions.as_ref().map(|r| weights(&labels, r));
    let mut pairs = Vec::with_capacity(selected.len());
    let mut total = 0.;
    for (higher, lower) in selected {
        let weight = weight.as_ref().map_or(1., |f| f(higher, lower));
        total += weight;
        pairs.push(RankNetPair {
            higher,
            lower,
            weight,
        });
    }
    let equal = 1. / pairs.len() as f64;
    for pair in &mut pairs {
        pair.weight = if total == 0. {
            equal
        } else {
            pair.weight / total
        };
    }
    Ok(RankNetQuery {
        pairs,
        uniform_fallback: total == 0.,
    })
}

/// Replace scores with the derivative, treating the current positions as
/// fixed. Both trainers use this host calculation. Only the diagnostic API
/// above stores individual pair weights.
#[cfg(feature = "train")]
pub(crate) fn swap_gradient(labels: &[f32], scores: &mut [f32], seed: u64) -> Result<f64> {
    ensure!(labels.len() == scores.len(), "ranking score count mismatch");
    let selected = pairs(labels, seed)?;
    let positions = ranks(scores)?;
    let weight = weights(labels, &positions);
    let mut gradient = vec![0.; scores.len()];
    let mut loss = 0.;
    let mut add = |h: usize, l: usize, w: f64| {
        // Widen before subtraction. The same bounded exponential supplies
        // both the scalar softplus and the sigmoid derivative.
        let d = f64::from(scores[l]) - f64::from(scores[h]);
        let e = (-d.abs()).exp();
        let slope = w * if d < 0. { e } else { 1. } / (1. + e);
        gradient[h] -= slope;
        gradient[l] += slope;
        loss += w * (d.max(0.) + e.ln_1p());
    };
    let mut total = 0.;
    for (h, l) in selected {
        let w = weight(h, l);
        if w > 0. {
            total += w;
            add(h, l, w);
        }
    }
    if total == 0. {
        // Replay the exact same offsets, as for a deferred checkpoint loss.
        // No change of seed, resampling until a hit, or skipped update.
        let original = pairs(labels, seed)?;
        total = original.len() as f64;
        for (h, l) in original {
            add(h, l, 1.);
        }
    }
    for (score, g) in scores.iter_mut().zip(gradient) {
        *score = (g / total) as f32;
    }
    Ok(loss / total)
}
