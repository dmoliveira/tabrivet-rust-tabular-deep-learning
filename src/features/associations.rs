//! Pairwise association rules over sets of items. Each row counts once.
use crate::matrix::CsrMatrix;
use anyhow::{Result, ensure};

/// How often two distinct items occur together in the reference set.
/// `from → to` describes a conditional frequency, not an order of events.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Association {
    /// Rows containing the first item.
    pub from_count: u32,
    /// Rows containing the second item.
    pub to_count: u32,
    /// Rows containing both items.
    pub shared: u32,
    /// Fraction of **all** rows containing both items.
    pub support: f64,
    /// Fraction of rows with `from` that also contain `to`. Undefined if
    /// `from` never occurs.
    pub confidence: Option<f64>,
    /// Confidence divided by the overall frequency of `to`. Undefined if
    /// either item never occurs. A lift of one corresponds to independence.
    pub lift: Option<f64>,
}

/// Behavioral inputs for ranking one unseen candidate against a set of
/// visible items. Missing rules contribute zero. Use `known_count` and
/// `candidate_count` to distinguish missing evidence from observed zeros.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct AssociationSummary {
    /// Number of distinct items in the query.
    pub seen_count: usize,
    /// Visible items that occur in at least one reference basket.
    pub known_count: usize,
    /// Reference baskets containing the candidate.
    pub candidate_count: u32,
    /// Sum of binary item cosines, one per visible item. Can exceed one.
    pub cosine_sum: f32,
    /// Average confidence over all visible items, including unknown ones.
    pub mean_confidence: f64,
    /// Largest conditional rate from a visible item to the candidate.
    pub max_confidence: f64,
    /// Largest lift across the same rules.
    pub max_lift: f64,
    /// Largest number of reference baskets shared with any visible item.
    pub max_shared: u32,
}

/// Exact pair counts for a small or medium catalog. Fit once on separate
/// reference baskets; a query's own hidden items must not enter the counts.
///
/// ```
/// use tabrivet::{features::Associations, matrix::CsrMatrix};
/// let baskets = CsrMatrix::from_sorted_rows(3, [
///     vec![(0, 2.), (1, 1.)], // two cups and a pot
///     vec![(0, 1.)],         // a cup
///     vec![(2, 1.)],         // a plate
///     vec![(2, 1.)],
/// ])?;
/// let table = Associations::fit(&baskets, 24)?;
/// let rule = table.rule(0, 1)?; // cup → pot
/// assert_eq!(rule.shared, 1);
/// assert_eq!(rule.support, 0.25);
/// assert_eq!(rule.confidence, Some(0.5));
/// assert_eq!(rule.lift, Some(2.0));
/// assert_eq!(table.rule(1, 0)?.confidence, Some(1.0)); // pot → cup
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Associations {
    rows: u32,
    width: usize,
    counts: Vec<u32>,
}

// Offset of row n in the lower triangle including the diagonal. Both CSR
// axes are bounded by i32::MAX, so the intermediate fits u64 even on 32-bit.
fn start(n: usize) -> u64 {
    n as u64 * (n as u64 + 1) / 2
}

impl Associations {
    /// Treat every stored cell as presence regardless of sign or magnitude.
    /// Empty rows count toward the population. `max_bytes` bounds the single
    /// packed buffer: `4 × columns × (columns + 1) / 2` bytes. Work is
    /// quadratic in the number of items per basket, plus zeroing the buffer.
    /// For wide vocabularies, [`CsrMatrix::presence_neighbors`] keeps only
    /// the best cosine links and avoids allocating all possible pairs.
    pub fn fit(baskets: &CsrMatrix, max_bytes: usize) -> Result<Self> {
        let (rows, width) = baskets.shape();
        let slots = start(width);
        ensure!(
            slots <= (max_bytes / size_of::<u32>()) as u64,
            "association counts for {width} items exceed {max_bytes} bytes"
        );
        let mut counts = Vec::new();
        counts.try_reserve_exact(slots as usize)?;
        counts.resize(slots as usize, 0u32);
        for i in 0..rows {
            let items = baskets.row(i)?;
            for (last, &(high, _)) in items.iter().enumerate() {
                let base = start(high as usize) as usize;
                // Sorted, unique columns: each unordered pair appears once,
                // and the diagonal counts distinct baskets containing high.
                for &(low, _) in &items[..=last] {
                    counts[base + low as usize] += 1;
                }
            }
        }
        Ok(Self {
            rows: rows as u32,
            width,
            counts,
        })
    }

    /// Number of reference baskets, including empty rows.
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// Logical size of the packed count buffer.
    pub fn storage_bytes(&self) -> usize {
        size_of_val(self.counts.as_slice())
    }

    /// Number of reference baskets containing an item.
    pub fn count(&self, item: usize) -> Result<u32> {
        ensure!(item < self.width, "item ID out of bounds");
        Ok(self.counts[start(item) as usize + item])
    }

    /// Look up one directed rule in constant time. Swapping the IDs keeps
    /// support and lift but can change confidence. A pair of observed items
    /// with no co-occurrences has zero lift, distinct from undefined lift.
    pub fn rule(&self, from: usize, to: usize) -> Result<Association> {
        ensure!(from != to, "an association needs two different items");
        let from_count = self.count(from)?;
        let to_count = self.count(to)?;
        let shared = self.counts[start(from.max(to)) as usize + from.min(to)];
        let (a, b, both, n) = (
            f64::from(from_count),
            f64::from(to_count),
            f64::from(shared),
            f64::from(self.rows),
        );
        Ok(Association {
            from_count,
            to_count,
            shared,
            support: both / n,
            confidence: (from_count > 0).then(|| both / a),
            lift: (from_count > 0 && to_count > 0).then(|| both * n / (a * b)),
        })
    }

    /// Summarize one visible set for an **unseen** candidate. `queries`
    /// must use the reference catalog's columns. Every nonzero counts
    /// once, ignoring its weight. The row must be nonempty and must not
    /// contain `candidate`. Work is linear in the row length with no
    /// allocation or dense score matrix.
    ///
    /// The mean includes a zero for every undefined confidence. Missing
    /// lifts and cosines also contribute zero. To inspect individual
    /// undefined rates, use [`Self::rule`]. Cosine uses float32 products,
    /// square roots and sums in increasing visible-ID order.
    ///
    /// ```
    /// use tabrivet::{features::Associations, matrix::CsrMatrix};
    /// let reference = CsrMatrix::from_sorted_rows(4, [
    ///     vec![(0, 1.), (2, 1.)], vec![(0, 1.)], vec![(1, 1.)],
    /// ])?;
    /// let pairs = Associations::fit(&reference, 1024)?;
    /// let seen = CsrMatrix::from_sorted_rows(4, [[(0, 1.), (3, 1.)]])?;
    /// let x = pairs.summarize(&seen, 0, 2)?;
    /// assert_eq!((x.seen_count, x.known_count), (2, 1));
    /// assert_eq!(x.max_confidence, 0.5);
    /// assert_eq!(x.mean_confidence, 0.25); // no evidence for item 3
    /// assert_eq!(x.max_lift, 1.5);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn summarize(
        &self,
        queries: &CsrMatrix,
        row: usize,
        candidate: usize,
    ) -> Result<AssociationSummary> {
        ensure!(
            queries.shape().1 == self.width,
            "query catalog width mismatch"
        );
        let seen = queries.row(row)?;
        ensure!(!seen.is_empty(), "expected at least one visible item");
        let mut summary = AssociationSummary {
            seen_count: seen.len(),
            known_count: 0,
            candidate_count: self.count(candidate)?,
            cosine_sum: 0.,
            mean_confidence: 0.,
            max_confidence: 0.,
            max_lift: 0.,
            max_shared: 0,
        };
        let mut sum = 0.;
        for &(id, _) in seen {
            let from = id as usize;
            ensure!(from != candidate, "candidate is already visible");
            let rule = self.rule(from, candidate)?;
            summary.known_count += usize::from(rule.from_count != 0);
            if rule.shared > 0 {
                let norm = ((rule.from_count as f32) * (rule.to_count as f32)).sqrt();
                summary.cosine_sum += rule.shared as f32 / norm;
                let confidence = rule.confidence.unwrap_or(0.);
                sum += confidence;
                summary.max_confidence = summary.max_confidence.max(confidence);
                summary.max_lift = summary.max_lift.max(rule.lift.unwrap_or(0.));
                summary.max_shared = summary.max_shared.max(rule.shared);
            }
        }
        summary.mean_confidence = sum / seen.len() as f64;
        Ok(summary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn summaries_match_binary_cosines_and_direct_basket_counts(
            cells in prop::collection::vec(any::<bool>(), 13 * 9),
            mask in 1usize..256,
        ) {
            let rows = cells.as_chunks::<9>().0;
            let x = CsrMatrix::from_sorted_rows(9, rows.iter().map(|r|
                r.iter().map(|&v| if v {-2.} else {0.}).enumerate()
            )).unwrap();
            let ids = (0..8).filter(|i|mask & (1<<i) != 0).collect::<Vec<_>>();
            let queries = CsrMatrix::from_sorted_rows(9, [ids.iter().map(|&i|(i,-4.))]).unwrap();
            let pairs = Associations::fit(&x, 180).unwrap();
            let summary = pairs.summarize(&queries,0,8).unwrap();
            let cosines = x.presence_cosines(9*9*4).unwrap();
            let cosine_sum = ids.iter().map(|&i|cosines.row(i).unwrap()[8]).sum::<f32>();
            prop_assert_eq!(summary.cosine_sum, cosine_sum);
            let to = rows.iter().filter(|r| r[8]).count();
            let (mut known, mut sum, mut best, mut shared) = (0, 0., 0_f64, 0);
            for &i in &ids {
                let from = rows.iter().filter(|r|r[i]).count();
                let both = rows.iter().filter(|r|r[i] && r[8]).count();
                if from > 0 {
                    known += 1;
                    let rate = both as f64 / from as f64;
                    best = best.max(rate);
                    sum += rate;
                    shared = shared.max(both);
                }
            }
            prop_assert_eq!((summary.seen_count, summary.known_count), (ids.len(), known));
            prop_assert_eq!((summary.candidate_count, summary.max_shared), (to as u32, shared as u32));
            prop_assert_eq!(summary.mean_confidence, sum / ids.len() as f64);
            prop_assert_eq!(summary.max_confidence, best);
            prop_assert!((summary.max_lift - 13. * best / to.max(1) as f64).abs()<1e-12);
        }

        #[test]
        fn packed_rules_match_direct_row_counts(cells in prop::collection::vec(-1i8..=1, 11 * 7)) {
            let rows = cells.as_chunks::<7>().0.iter();
            let x = CsrMatrix::from_sorted_rows(7, rows.clone().map(|r|
                r.iter().map(|&v| f32::from(v)).enumerate()
            )).unwrap();
            let rules = Associations::fit(&x, 112).unwrap();
            prop_assert_eq!(rules.storage_bytes(), 112);
            prop_assert!(Associations::fit(&x, 111).is_err());
            for a in 0..7 {
                let left = rows.clone().filter(|r| r[a] != 0).count() as u32;
                prop_assert_eq!(rules.count(a).unwrap(), left);
                for b in (a+1)..7 {
                    let forward = rules.rule(a, b).unwrap();
                    let reverse = rules.rule(b, a).unwrap();
                    let right = rows.clone().filter(|r| r[b] != 0).count() as u32;
                    let both = rows.clone().filter(|r| r[a] != 0 && r[b] != 0).count() as u32;
                    prop_assert_eq!((forward.from_count, forward.to_count, forward.shared), (left, right, both));
                    prop_assert_eq!(forward.support, f64::from(both) / 11.);
                    prop_assert_eq!(forward.confidence, (left > 0).then(|| f64::from(both) / f64::from(left)));
                    prop_assert_eq!(reverse.confidence, (right > 0).then(|| f64::from(both) / f64::from(right)));
                    prop_assert_eq!(forward.lift, (left * right > 0).then(|| f64::from(11 * both) / f64::from(left * right)));
                    prop_assert_eq!(forward.lift, reverse.lift);
                }
            }
        }
    }

    #[test]
    fn summaries_require_nonempty_matching_histories_and_unseen_candidates() -> Result<()> {
        let queries = CsrMatrix::from_triplets(2, 3, [(0, 1, 2.)])?;
        let pairs = Associations::fit(&queries, 24)?;
        assert!(pairs.summarize(&queries, 0, 1).is_err());
        assert!(pairs.summarize(&queries, 0, 3).is_err());
        assert!(pairs.summarize(&queries, 1, 0).is_err());
        assert!(pairs.summarize(&queries, 2, 0).is_err());
        assert!(pairs.summarize(&queries.transpose()?, 1, 0).is_err());
        let unknown = pairs.summarize(&queries, 0, 2)?;
        assert_eq!(unknown.candidate_count, 0);
        assert_eq!((unknown.cosine_sum, unknown.max_lift), (0., 0.));
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_packed_counts_fit_in_the_lower_triangle() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Presence.lean", "packed"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(text.lines().count() == 81, "missing packed fixtures");
        for line in text.lines() {
            let fields = line
                .split_whitespace()
                .map(str::parse::<u64>)
                .collect::<Result<Vec<_>, _>>()?;
            let [width, row, col, slot, bytes] = fields[..] else {
                anyhow::bail!("invalid packed fixture: {line}");
            };
            assert_eq!(start(width as usize) * size_of::<u32>() as u64, bytes);
            assert_eq!(start(row as usize) + col, slot);
            assert!(slot < bytes / 4);
        }
        Ok(())
    }

    #[test]
    fn distinguish_undefined_from_zero_and_count_empty_baskets() -> Result<()> {
        let x = CsrMatrix::from_triplets(4, 4, [(0, 0, -1.), (0, 1, 2.), (1, 2, 1.)])?;
        let rules = Associations::fit(&x, 40)?;
        assert_eq!(rules.rows(), 4);
        assert_eq!(rules.rule(1, 0)?.lift, Some(4.));
        assert_eq!(rules.rule(2, 1)?.lift, Some(0.));
        assert_eq!(rules.rule(2, 3)?.confidence, Some(0.));
        assert_eq!(rules.rule(2, 3)?.lift, None);
        assert_eq!(rules.rule(3, 2)?.confidence, None);
        assert!(rules.rule(2, 2).is_err());
        assert!(rules.rule(4, 1).is_err());
        assert!(rules.rule(1, usize::MAX).is_err());
        let huge = CsrMatrix::from_triplets(1, i32::MAX as usize, [])?;
        assert!(Associations::fit(&huge, 1024).is_err());
        Ok(())
    }
}
