//! Split successful recommendations by the history available at prediction.
use super::{
    RecommendationReport, exposure,
    shortlists::{Lists, Source},
};
use crate::matrix::CsrMatrix;
use anyhow::{Result, ensure};
use serde::Serialize;

/// Ranking, catalog exposure and repeat versus first-time matches.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DiscoveryReport {
    /// Same result as [`super::report_recommendations`] on the original lists.
    pub recommendations: RecommendationReport,
    /// Relevant query–item pairs present in history, including missed targets.
    pub repeat_positives: u64,
    /// Relevant query–item pairs absent from history, including missed targets.
    pub new_positives: u64,
    /// Requested cutoffs in increasing order.
    pub at_k: Vec<DiscoveryAtK>,
}

/// Counts at the original list positions. A query may hit both kinds of item.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct DiscoveryAtK {
    pub k: usize,
    /// Relevant items already in the corresponding history row.
    pub repeat_hits: u64,
    /// Relevant items new to this query, not necessarily new to the catalog.
    pub new_hits: u64,
    /// Queries with at least one relevant item already in their history.
    pub groups_with_repeat_hit: u64,
    /// Queries with at least one relevant item absent from their history.
    pub groups_with_new_hit: u64,
}

/// Did the list recover past favorites or find new items?
///
/// Pass separate **pre-prediction** `history` and graded `relevance` matrices
/// with the same query and item order. Every stored history entry counts as
/// seen, regardless of its value. Every positive relevance counts once for
/// the split, while NDCG still uses the full grades. A new item at rank 4
/// counts at 4 even if the first three items are repeats.
///
/// Uses one pass over best-first lists with the same validation and storage
/// as [`super::report_recommendations`], plus counters per cutoff. Counts
/// include all relevant items in the denominators, even for empty lists.
/// For sparse scores use [`CsrMatrix::report_discovery`] directly.
///
/// ```
/// use tabrivet::{matrix::CsrMatrix, ranking::report_discovery};
/// let past = CsrMatrix::from_triplets(1, 4, [(0, 1, 3.)])?;
/// let bought = CsrMatrix::from_sorted_rows(4, [[(1, 1.), (2, 1.), (3, 1.)]])?;
/// let r = report_discovery(&past, &bought, [[1, 2]], &[1, 2])?;
/// assert_eq!((r.repeat_positives, r.new_positives), (1, 2));
/// assert_eq!((r.at_k[0].repeat_hits, r.at_k[0].new_hits), (1, 0));
/// assert_eq!((r.at_k[1].repeat_hits, r.at_k[1].new_hits), (1, 1));
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn report_discovery(
    history: &CsrMatrix,
    relevance: &CsrMatrix,
    lists: impl IntoIterator<Item = impl AsRef<[u32]>>,
    cutoffs: &[usize],
) -> Result<DiscoveryReport> {
    report_discovery_by_query(history, relevance, lists, cutoffs, |_, _| {})
}

/// Like [`report_discovery`], also call `visit(row, counts)` once per
/// **labeled** query and cutoff, in row order then increasing cutoff order.
/// Use this to compare two policies shopper by shopper without collecting
/// their ranked lists. An empty list for a labeled query contributes
/// zero hits. Unlabeled queries count toward exposure only. Earlier
/// calls may precede a later validation error.
///
/// ```
/// use tabrivet::{matrix::CsrMatrix, ranking::report_discovery_by_query};
/// let past = CsrMatrix::from_triplets(3, 4, [(0, 1, 1.)])?;
/// let truth = CsrMatrix::from_triplets(3, 4, [(0, 2, 1.), (2, 0, 1.)])?;
/// let mut missed = Vec::new();
/// report_discovery_by_query(&past, &truth, [vec![2], vec![1], vec![]], &[1],
///     |row, counts| {
///         if counts.repeat_hits + counts.new_hits == 0 { missed.push(row); }
///     })?;
/// assert_eq!(missed, [2]);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn report_discovery_by_query(
    history: &CsrMatrix,
    relevance: &CsrMatrix,
    lists: impl IntoIterator<Item = impl AsRef<[u32]>>,
    cutoffs: &[usize],
    visit: impl FnMut(usize, DiscoveryAtK),
) -> Result<DiscoveryReport> {
    by_query(history, relevance, Lists(lists), cutoffs, visit)
}

pub(super) fn by_query(
    history: &CsrMatrix,
    relevance: &CsrMatrix,
    lists: impl Source,
    cutoffs: &[usize],
    mut visit: impl FnMut(usize, DiscoveryAtK),
) -> Result<DiscoveryReport> {
    ensure!(
        history.shape() == relevance.shape(),
        "history must match relevance shape"
    );
    ensure!((1..=64).contains(&cutoffs.len()), "expected 1..64 cutoffs");
    let mut at_k: Vec<_> = cutoffs
        .iter()
        .map(|&k| DiscoveryAtK {
            k,
            ..Default::default()
        })
        .collect();
    at_k.sort_unstable_by_key(|s| s.k);
    let mut repeat_positives = 0;
    let recommendations =
        exposure::with_observer(relevance, lists, cutoffs, |row, ids, grades| {
            let labels = relevance.row(row)?;
            if labels.is_empty() {
                return Ok(());
            }
            let past = history.row(row)?;
            let seen = |id| past.binary_search_by_key(&id, |e| e.0).is_ok();
            for &(id, _) in labels {
                repeat_positives += u64::from(seen(id));
            }
            let (mut repeat, mut new) = (0u64, 0u64);
            let mut ranked = ids.iter().zip(grades);
            let mut previous = 0;
            for s in &mut at_k {
                for (&id, &grade) in ranked.by_ref().take(s.k - previous) {
                    if grade > 0 {
                        if seen(id) {
                            repeat += 1;
                        } else {
                            new += 1;
                        }
                    }
                }
                previous = s.k;
                let counts = DiscoveryAtK {
                    k: s.k,
                    repeat_hits: repeat,
                    new_hits: new,
                    groups_with_repeat_hit: u64::from(repeat > 0),
                    groups_with_new_hit: u64::from(new > 0),
                };
                visit(row, counts);
                s.repeat_hits += counts.repeat_hits;
                s.new_hits += counts.new_hits;
                s.groups_with_repeat_hit += counts.groups_with_repeat_hit;
                s.groups_with_new_hit += counts.groups_with_new_hit;
            }
            Ok(())
        })?;
    Ok(DiscoveryReport {
        repeat_positives,
        new_positives: recommendations.ranking.positive_rows - repeat_positives,
        recommendations,
        at_k,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ranking::report_recommendations;
    use proptest::prelude::*;

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_discovery_partitions_every_graded_prefix() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Discovery.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        let mut lines = text.lines();
        let matrix = |bits: u64| {
            CsrMatrix::from_sorted_rows(
                4,
                [(0..4)
                    .filter(|&i| bits & (1 << i) != 0)
                    .map(|i| (i, (i + 1) as f32))],
            )
        };
        for r in 1..16 {
            let truth = matrix(r)?;
            for h in 0..16 {
                let report = report_discovery(&matrix(h)?, &truth, [[2, 0, 3, 1]], &[1, 2, 3, 4])?;
                for s in report.at_k {
                    let fields = lines
                        .next()
                        .unwrap_or_default()
                        .split_whitespace()
                        .map(str::parse::<u64>)
                        .collect::<Result<Vec<_>, _>>()?;
                    assert_eq!(
                        fields,
                        [
                            r,
                            h,
                            s.k as u64,
                            report.repeat_positives,
                            report.new_positives,
                            s.repeat_hits,
                            s.new_hits,
                            s.groups_with_repeat_hit,
                            s.groups_with_new_hit
                        ]
                    );
                }
            }
        }
        assert!(lines.next().is_none());
        Ok(())
    }

    #[test]
    fn retain_original_positions_and_include_misses_and_unlabeled_exposure() -> Result<()> {
        let width = i32::MAX as usize;
        let last = width - 1;
        let past = CsrMatrix::from_triplets(3, width, [(0, 0, -1.), (1, last, 2.)])?;
        let truth = CsrMatrix::from_triplets(3, width, [(0, 0, 2.), (0, 2, 31.), (1, last, 1.)])?;
        let lists = [vec![1, 0, 2], vec![], vec![last as u32]];
        let mut visits = Vec::new();
        let r = report_discovery_by_query(&past, &truth, &lists, &[3, 1, 2], |i, s| {
            visits.push((i, s.k, s.repeat_hits, s.new_hits));
        })?;
        assert_eq!(
            visits,
            [
                (0, 1, 0, 0),
                (0, 2, 1, 0),
                (0, 3, 1, 1),
                (1, 1, 0, 0),
                (1, 2, 0, 0),
                (1, 3, 0, 0),
            ]
        );
        assert_eq!(
            r.recommendations,
            report_recommendations(&truth, &lists, &[1, 2, 3])?
        );
        assert_eq!((r.repeat_positives, r.new_positives), (2, 1));
        assert_eq!(r.recommendations.exposure[2].distinct_items, 4);
        assert_eq!(r.at_k[0].repeat_hits, 0);
        assert_eq!((r.at_k[1].repeat_hits, r.at_k[1].new_hits), (1, 0));
        assert_eq!(
            (
                r.at_k[2].groups_with_repeat_hit,
                r.at_k[2].groups_with_new_hit
            ),
            (1, 1)
        );
        let wrong = CsrMatrix::from_triplets(3, 4, [])?;
        assert!(report_discovery(&wrong, &truth, &lists, &[1]).is_err());
        assert!(report_discovery(&past, &truth, [vec![], vec![], vec![1, 2, 2]], &[1]).is_err());
        Ok(())
    }

    proptest! {
        #[test]
        fn matched_counts_partition_all_hits(
            rows in prop::collection::vec((any::<u16>(), 1u16..=u16::MAX, 0usize..=16), 1..12),
            cutoffs in prop::collection::btree_set(1usize..=24, 1..10),
        ) {
            let matrix = |col: usize| CsrMatrix::from_sorted_rows(16, rows.iter().map(|&(past, truth, _)| {
                let bits = [past, truth][col];
                (0..16).filter(move |&i| bits & (1 << i) != 0).map(|i| (i, 1.))
            })).unwrap();
            let lists = rows.iter().map(|&(_,_,n)| (0..n as u32).rev().collect::<Vec<_>>());
            let ks: Vec<_> = cutoffs.into_iter().rev().collect();
            let r = report_discovery(&matrix(0), &matrix(1), lists, &ks).unwrap();
            let bits = |x: u16| u64::from(x.count_ones());
            prop_assert_eq!(r.new_positives, rows.iter().map(|&(h,t,_)| bits(t & !h)).sum::<u64>());
            for (s, total) in r.at_k.iter().zip(&r.recommendations.ranking.at_k) {
                let mut want = [0u64; 4];
                for &(h, t, n) in &rows {
                    let mask = ((1u32 << n) - (1u32 << n.saturating_sub(s.k))) as u16;
                    let (a,b) = (t & h & mask, t & !h & mask);
                    want[0] += bits(a);
                    want[1] += bits(b);
                    want[2] += u64::from(a != 0);
                    want[3] += u64::from(b != 0);
                }
                prop_assert_eq!([s.repeat_hits, s.new_hits, s.groups_with_repeat_hit, s.groups_with_new_hit], want);
                prop_assert_eq!(s.repeat_hits + s.new_hits, total.hits);
            }
        }
    }
}
