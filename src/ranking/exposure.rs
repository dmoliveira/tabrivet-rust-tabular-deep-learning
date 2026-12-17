//! Catalog exposure at multiple cutoffs in a single pass over ranked IDs.
use super::{
    RankMetrics, RankingReport,
    report::evaluate_lists,
    shortlists::{Lists, Source},
};
use crate::matrix::CsrMatrix;
use anyhow::Result;
use serde::Serialize;
use std::collections::HashMap;

/// Recommendation quality on labeled queries and exposure on all queries.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RecommendationReport {
    /// Full catalog width, including products that never appear.
    pub catalog_size: usize,
    /// Same result as [`super::report_shortlists`].
    pub ranking: RankingReport,
    /// Same requested cutoffs as `ranking.at_k`, in increasing order.
    pub exposure: Vec<ExposureAtK>,
}

/// How much of the catalog reaches any shopper? Includes queries without
/// a positive label, since those shoppers also received recommendations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct ExposureAtK {
    pub k: usize,
    /// Number of displayed items, counting repeat displays across queries.
    pub returned: u64,
    /// Number of lists with fewer than `k` items, including empty lists.
    pub lists_shorter_than_k: u64,
    /// Number of distinct IDs displayed at least once.
    pub distinct_items: usize,
    /// `distinct_items / catalog_size`, in [0, 1].
    pub catalog_coverage: f64,
}

/// Like [`super::report_shortlists`], plus catalog coverage on **all**
/// lists. Supply best-first item IDs in the same order as the rows of
/// `relevance`. Its column count is the catalog size. Include empty lists.
/// At least one query must have positive relevance. Accepts 1–64 distinct
/// cutoffs in 1–65,536.
///
/// Retains one best position per distinct item seen up to the largest
/// requested cutoff, in addition to the per-list ranking scratch. An item
/// counts once at a cutoff even if every shopper was shown that item.
/// For sparse scores use [`CsrMatrix::report_recommendations`] directly.
///
/// ```
/// use tabrivet::{matrix::CsrMatrix, ranking::report_recommendations};
/// // Only shopper 0 bought anything. Both shoppers saw recommendations.
/// let labels = CsrMatrix::from_triplets(2, 4, [(0, 2, 1.)])?;
/// let r = report_recommendations(&labels, [vec![2, 0], vec![3]], &[1, 2])?;
/// assert_eq!(r.ranking.at_k[0].recall, 1.);
/// assert_eq!(r.exposure[0].catalog_coverage, 0.5);
/// assert_eq!(r.exposure[1].catalog_coverage, 0.75);
/// assert_eq!(r.exposure[1].lists_shorter_than_k, 1);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn report_recommendations(
    relevance: &CsrMatrix,
    lists: impl IntoIterator<Item = impl AsRef<[u32]>>,
    cutoffs: &[usize],
) -> Result<RecommendationReport> {
    with_observer(relevance, Lists(lists), cutoffs, |_, _, _| Ok(()))
}

pub(super) fn with_observer(
    relevance: &CsrMatrix,
    lists: impl Source,
    cutoffs: &[usize],
    mut observe: impl FnMut(usize, &[u32], &[u8]) -> Result<()>,
) -> Result<RecommendationReport> {
    let metrics = RankMetrics::with_cutoffs(cutoffs)?;
    let mut exposure: Vec<_> = cutoffs
        .iter()
        .map(|&k| ExposureAtK {
            k,
            ..Default::default()
        })
        .collect();
    exposure.sort_unstable_by_key(|row| row.k);
    let limit = exposure.last().unwrap().k;
    let mut first = HashMap::<u32, usize>::new();
    let track = |query, ids: &[u32], grades: &[u8]| {
        for row in &mut exposure {
            row.returned += ids.len().min(row.k) as u64;
            row.lists_shorter_than_k += u64::from(ids.len() < row.k);
        }
        for (index, &id) in ids.iter().take(limit).enumerate() {
            let best = first.entry(id).or_insert(index);
            *best = (*best).min(index);
        }
        observe(query, ids, grades)
    };
    let ranking = evaluate_lists(relevance, lists, metrics, limit, track, |_, _| {})?;
    // A zero-based position i is visible exactly when k > i. Credit the
    // first such cutoff, then carry counts forward to every larger cutoff.
    for index in first.into_values() {
        let bucket = exposure.partition_point(|row| row.k <= index);
        exposure[bucket].distinct_items += 1;
    }
    let catalog_size = relevance.shape().1;
    let mut visible = 0;
    for row in &mut exposure {
        visible += row.distinct_items;
        row.distinct_items = visible;
        row.catalog_coverage = visible as f64 / catalog_size as f64;
    }
    Ok(RecommendationReport {
        catalog_size,
        ranking,
        exposure,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ranking::report_shortlists;
    use anyhow::ensure;
    use proptest::prelude::*;
    use std::collections::BTreeSet;

    proptest! {
        #[test]
        fn coverage_matches_unions_of_prefixes(
            inputs in prop::collection::vec(prop::collection::vec(0u32..32, 0..40), 1..18),
            cutoffs in prop::collection::btree_set(1usize..45, 1..12),
        ) {
            let lists: Vec<_> = inputs.into_iter().map(|mut v| {
                let mut seen = BTreeSet::new();
                v.retain(|x| seen.insert(*x));
                v
            }).collect();
            let cutoffs: Vec<_> = cutoffs.into_iter().rev().collect();
            let truth = CsrMatrix::from_triplets(lists.len(), 32, [(0, 1, 1.)]).unwrap();
            let report = report_recommendations(&truth, &lists, &cutoffs).unwrap();
            prop_assert_eq!(report.ranking, report_shortlists(&truth, &lists, &cutoffs).unwrap());
            prop_assert_eq!(report.exposure.len(), cutoffs.len());
            for (r, &k) in report.exposure.iter().zip(cutoffs.iter().rev()) {
                let visible = lists.iter().flat_map(|v| v.iter().take(k));
                let distinct = visible.clone().collect::<BTreeSet<_>>().len();
                prop_assert_eq!(r.k, k);
                prop_assert_eq!(r.returned, visible.count() as u64);
                prop_assert_eq!(r.distinct_items, distinct);
                prop_assert_eq!(r.catalog_coverage, distinct as f64 / 32.);
                prop_assert_eq!(r.lists_shorter_than_k, lists.iter().filter(|v| v.len() < k).count() as u64);
            }
        }
    }

    #[test]
    fn enormous_catalog_uses_only_exposed_ids_and_checks_the_tail() -> Result<()> {
        let last = i32::MAX as u32 - 1;
        let labels = CsrMatrix::from_triplets(3, i32::MAX as usize, [(0, 1, 1.)])?;
        let lists = [vec![], vec![last, 1, 0], vec![1, last, 2]];
        let r = report_recommendations(&labels, lists, &[2, 65_536, 1])?;
        assert_eq!(r.ranking.at_k[2].returned, 0);
        assert_eq!(r.exposure[2].returned, 6);
        assert_eq!(r.exposure[2].lists_shorter_than_k, 3);
        assert_eq!(
            r.exposure
                .iter()
                .map(|x| x.distinct_items)
                .collect::<Vec<_>>(),
            [2, 2, 4]
        );
        for bad in [vec![0, 1, 0], vec![0, 1, last + 1]] {
            assert!(report_recommendations(&labels, [vec![], vec![], bad], &[1]).is_err());
        }
        for cutoffs in [&[][..], &[0], &[5, 5], &[65_537]] {
            assert!(report_recommendations(&labels, [[], [], []], cutoffs).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_exposure_uses_the_best_position_over_all_lists() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Exposure.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let cases = std::str::from_utf8(&out.stdout)?;
        ensure!(cases.lines().count() == 500, "missing exposure fixtures");
        let labels = CsrMatrix::from_triplets(3, 5, [(0, 4, 1.)])?;
        for line in cases.lines() {
            let fields = line
                .split_whitespace()
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            let [a, b, c, k, exposed] = fields[..] else {
                anyhow::bail!("bad exposure fixture")
            };
            // IDs 0..3 fill the slots before item 4. Position 4 means absent.
            let lists = [a, b, c].map(|pos| {
                let mut ids: Vec<_> = (0..pos as u32).collect();
                if pos < 4 {
                    ids.push(4);
                }
                ids
            });
            let report = report_recommendations(&labels, lists, &[k])?;
            let fillers = a.max(b).max(c).min(k);
            assert_eq!(report.exposure[0].distinct_items, fillers + exposed);
        }
        Ok(())
    }
}
