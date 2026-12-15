//! One bounded heap shared by all requested list lengths. Reconstruct the ideal
//! order from the 32 allowed grades, including positives outside the heap.
use super::{Metrics, TopK};
use crate::matrix::CsrMatrix;
use anyhow::{Result, ensure};
use serde::Serialize;
use std::collections::HashSet;

/// Ranker diagnostics from one pass, with equal weight per positive-gain
/// group. A positive is any candidate with relevance greater than zero.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RankingReport {
    /// The same summary as [`crate::Predictor::evaluate`], always at 10.
    #[serde(flatten)]
    pub metrics: Metrics,
    /// Number of positive labels across all groups, including retrieval misses.
    pub positive_rows: u64,
    /// Exactly the requested cutoffs, in increasing order.
    pub at_k: Vec<RankingAtK>,
}

impl RankingReport {
    /// List lengths used by `evaluate --detailed` and the playbook.
    pub const DEFAULT_CUTOFFS: &[usize] = &[1, 3, 5, 10];
}

/// Counts and macro averages over eligible groups only. Ties preserve input
/// order. A query with fewer than `k` candidates returns every candidate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct RankingAtK {
    pub k: usize,
    /// Total candidates returned, excluding zero-gain queries.
    pub returned: u64,
    /// Total positives among the returned candidates.
    pub hits: u64,
    pub groups_with_hit: u64,
    /// Fraction of eligible queries with at least one positive returned.
    pub hit_rate: f64,
    /// Mean of `hits / min(k, candidates)` per query, zero for an empty list.
    pub precision: f64,
    /// Mean of `hits / all positives` per query.
    pub recall: f64,
    /// Mean reciprocal rank of the first positive, zero for a miss.
    pub mrr: f64,
    /// Mean average precision. Sum precision at each hit in the first `k`
    /// positions, then divide by `min(k, all positives)` per query. Missing
    /// positives count even when the returned list is short or empty.
    pub map: f64,
    /// Mean discounted gain relative to the ideal ordering at this cutoff.
    pub ndcg: f64,
}

/// Compare external scores at multiple list lengths. Supply `(group, grade,
/// score)` in ascending trimmed group order with grades in 0..=31. Each
/// cutoff must be distinct and in 1..=65,536; supply 1–64 cutoffs. Memory
/// depends on the largest cutoff (at least ten), not the number of rows.
/// For incremental input or `f64` scores use [`super::RankingScores`].
///
/// ```
/// use tabrivet::ranking::report_scores;
/// let rows = [("a", 1, 0.9), ("a", 0, 0.8), ("a", 2, 0.7)];
/// let report = report_scores(rows, &[1, 3])?;
/// assert_eq!(report.at_k[0].recall, 0.5); // found one of two
/// assert_eq!(report.at_k[1].precision, 2. / 3.);
/// assert_eq!(report.at_k[1].map, (1. + 2. / 3.) / 2.);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn report_scores<G: AsRef<str>>(
    rows: impl IntoIterator<Item = (G, u8, f32)>,
    cutoffs: &[usize],
) -> Result<RankingReport> {
    let mut metrics = super::RankingScores::new(cutoffs)?;
    for (group, grade, score) in rows {
        metrics.push(group.as_ref(), grade, score.into())?;
    }
    metrics.finish()
}

/// Evaluate best-first item IDs against **all** labels, including items that
/// retrieval missed. Each row of `relevance` is a query, columns are item IDs
/// and entries are integer grades 1..=31 (absent means zero). Supply one
/// list per row with unique zero-based IDs, including an empty list for a
/// missed query. Only queries with no positive label are skipped.
/// To also count how much of the catalog was shown across **all** queries,
/// use [`super::report_recommendations`].
///
/// `metrics.rows()` counts supplied IDs. Recall, MAP and the ideal NDCG
/// ordering use every positive label. Precision uses the actual length up to `k`;
/// an empty list scores zero on every metric. Scratch grows with the longest
/// list, independently of the catalog width.
///
/// ```
/// use tabrivet::{matrix::CsrMatrix, ranking::report_shortlists};
/// let truth = CsrMatrix::from_triplets(2, 5, [(0, 1, 1.), (0, 4, 1.), (1, 3, 1.)])?;
/// let report = report_shortlists(&truth, [vec![4, 2], vec![]], &[2])?;
/// let k = report.at_k[0];
/// assert_eq!(k.hit_rate, 0.5); // one of two shoppers
/// assert_eq!(k.recall, 0.25);  // average of 1/2 and 0/1
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn report_shortlists(
    relevance: &CsrMatrix,
    lists: impl IntoIterator<Item = impl AsRef<[u32]>>,
    cutoffs: &[usize],
) -> Result<RankingReport> {
    report_shortlists_by_query(relevance, lists, cutoffs, |_, _| {})
}

/// Like [`report_shortlists`], also visit each labeled query's scores.
/// Calls `visit(row, scores)` in row order, then increasing requested
/// cutoff order. The row index refers to `relevance`, including gaps for
/// skipped queries. Empty lists for labeled queries score zero. A later
/// invalid list can still cause an error after earlier visits.
///
/// Use the same row order with two methods to compare their effects per
/// shopper. Each NDCG uses the full set of grades for that shopper.
///
/// ```
/// use tabrivet::{matrix::CsrMatrix, ranking::report_shortlists_by_query};
/// let labels = CsrMatrix::from_triplets(3, 4, [(0, 3, 1.), (2, 0, 1.)])?;
/// let mut buyers = Vec::new();
/// let report = report_shortlists_by_query(&labels, [vec![3], vec![1], vec![]], &[5],
///     |i, s| buyers.push((i, s.ndcg)))?;
/// assert_eq!(buyers, [(0, 1.), (2, 0.)]);
/// assert_eq!(report.at_k[0].ndcg, 0.5);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub fn report_shortlists_by_query(
    relevance: &CsrMatrix,
    lists: impl IntoIterator<Item = impl AsRef<[u32]>>,
    cutoffs: &[usize],
    visit: impl FnMut(usize, RankingAtK),
) -> Result<RankingReport> {
    evaluate_lists(
        relevance,
        lists,
        RankMetrics::with_cutoffs(cutoffs)?,
        |_, _, _| Ok(()),
        visit,
    )
}

pub(super) fn evaluate_lists(
    relevance: &CsrMatrix,
    lists: impl IntoIterator<Item = impl AsRef<[u32]>>,
    mut metrics: RankMetrics,
    mut observe: impl FnMut(usize, &[u32], &[u8]) -> Result<()>,
    mut visit: impl FnMut(usize, RankingAtK),
) -> Result<RankingReport> {
    let (queries, items) = relevance.shape();
    let mut lists = lists.into_iter();
    let mut seen = HashSet::new();
    let mut ranked = Vec::new();
    for row in 0..queries {
        let Some(list) = lists.next() else {
            anyhow::bail!("missing shortlist for query {row}");
        };
        let labels = relevance.row(row)?;
        metrics.grades.fill(0);
        for &(_, grade) in labels {
            ensure!(
                (1.0..=31.0).contains(&grade) && grade.fract() == 0.,
                "expected integer relevance in 1..31 at query {row}"
            );
            metrics.grades[grade as usize] += 1;
        }
        let ids = list.as_ref();
        seen.clear();
        ranked.clear();
        for &item in ids {
            ensure!(
                (item as usize) < items,
                "unknown item {item} at query {row}"
            );
            ensure!(seen.insert(item), "duplicate item {item} at query {row}");
            if !labels.is_empty() && ranked.len() < metrics.predicted.k {
                ranked.push(relevance.get(row, item as usize)? as u8);
            }
        }
        // IDs cover the entire list, while grades cover only the evaluated
        // prefix of a labeled query. Unlabeled queries still count for reach.
        observe(row, ids, &ranked)?;
        metrics.groups += 1;
        metrics.rows += ids.len() as u64;
        if labels.is_empty() {
            metrics.skipped += 1;
        } else {
            let positives = labels.len() as u64;
            metrics.positive_rows += positives;
            accumulate(
                ranked.iter().copied(),
                &mut metrics.grades,
                positives,
                &mut metrics.at_k,
                |scores| {
                    if metrics.requested_ten || scores.k != 10 {
                        visit(row, scores);
                    }
                },
            );
        }
    }
    ensure!(lists.next().is_none(), "more shortlists than queries");
    metrics.report()
}

pub(crate) struct RankMetrics {
    predicted: TopK<u8>,
    grades: Box<[u64; 32]>,
    rows: u64,
    groups: u64,
    skipped: u64,
    positive_rows: u64,
    at_k: Vec<RankingAtK>,
    requested_ten: bool,
}

impl RankMetrics {
    pub fn new() -> Result<Self> {
        Self::with_cutoffs(&[10])
    }

    pub fn with_cutoffs(cutoffs: &[usize]) -> Result<Self> {
        ensure!(
            (1..=64).contains(&cutoffs.len()) && cutoffs.iter().all(|k| (1..=65_536).contains(k)),
            "expected 1..64 top-k cutoffs in 1..65536"
        );
        let requested_ten = cutoffs.contains(&10);
        let mut at_k = Vec::with_capacity(cutoffs.len() + usize::from(!requested_ten));
        for k in cutoffs
            .iter()
            .copied()
            .chain((!requested_ten).then_some(10))
        {
            at_k.push(RankingAtK {
                k,
                ..Default::default()
            });
        }
        at_k.sort_unstable_by_key(|row| row.k);
        ensure!(
            at_k.windows(2).all(|w| w[0].k != w[1].k),
            "expected distinct top-k cutoffs"
        );
        Ok(Self {
            predicted: TopK::new(at_k.last().unwrap().k)?,
            grades: Box::default(),
            rows: 0,
            groups: 0,
            skipped: 0,
            positive_rows: 0,
            at_k,
            requested_ten,
        })
    }

    // The CSV reader and RankingScores both validate integral grades 0..31.
    pub fn add(&mut self, new_group: bool, label: f32, score: impl Into<f64>) -> Result<()> {
        let score = score.into();
        if new_group {
            // A rejected row must not close the last valid query.
            ensure!(score.is_finite(), "non-finite ranking score");
            self.finish_query();
        }
        self.predicted.add(score, label as u8)?;
        self.grades[label as usize] += 1;
        self.rows += 1;
        Ok(())
    }

    /// Record this query and return its individual NDCG@10, without
    /// subtracting rounded totals. Empty and zero-gain queries return None.
    pub(crate) fn finish_query(&mut self) -> Option<f64> {
        let n = self.predicted.rows;
        if n == 0 {
            return None;
        }
        self.groups += 1;
        let positives = n - self.grades[0];
        let ndcg = if positives == 0 {
            self.skipped += 1;
            self.predicted.heap.clear();
            self.predicted.rows = 0;
            None
        } else {
            self.positive_rows += positives;
            Some(self.predicted.with_sorted(|entries| {
                accumulate(
                    entries.iter().map(|e| e.value),
                    &mut self.grades,
                    positives,
                    &mut self.at_k,
                    |_| {},
                )
            }))
        };
        self.grades.fill(0);
        ndcg
    }

    pub fn finish(self) -> Result<Metrics> {
        Ok(self.report()?.metrics)
    }

    pub fn report(mut self) -> Result<RankingReport> {
        self.finish_query();
        let evaluated = (self.groups - self.skipped) as f64;
        ensure!(
            evaluated > 0.,
            "ranking evaluation needs at least one positive relevance"
        );
        for row in &mut self.at_k {
            row.hit_rate = row.groups_with_hit as f64 / evaluated;
            row.precision /= evaluated;
            row.recall /= evaluated;
            row.mrr /= evaluated;
            row.map /= evaluated;
            row.ndcg /= evaluated;
        }
        let ten = self.at_k.iter().find(|r| r.k == 10).unwrap();
        let metrics = Metrics::Ranking {
            rows: self.rows,
            groups: self.groups,
            skipped_zero_gain: self.skipped,
            ndcg_at_10: ten.ndcg,
            mrr_at_10: ten.mrr,
        };
        if !self.requested_ten {
            self.at_k.retain(|r| r.k != 10);
        }
        Ok(RankingReport {
            metrics,
            positive_rows: self.positive_rows,
            at_k: self.at_k,
        })
    }
}

fn accumulate(
    mut ranked: impl Iterator<Item = u8>,
    grades: &mut [u64; 32],
    positives: u64,
    at_k: &mut [RankingAtK],
    mut visit: impl FnMut(RankingAtK),
) -> f64 {
    let mut best = 31;
    let mut ideal_seen = 0;
    let mut seen = 0;
    let mut hits = 0;
    let mut reciprocal = 0.;
    let mut precision_sum = 0.;
    let mut dcg = 0.;
    let mut ideal = 0.;
    // with_cutoffs always includes 10, even for a single shorter list.
    let mut ndcg_at_10 = 0.;
    for row in at_k {
        for grade in ranked.by_ref().take(row.k - seen) {
            seen += 1;
            if grade > 0 {
                dcg += f64::from((1u32 << grade) - 1) / ((seen + 1) as f64).log2();
                hits += 1;
                let precision = hits as f64 / seen as f64;
                precision_sum += precision;
                if hits == 1 {
                    reciprocal = precision;
                }
            }
        }
        // The ideal list can be longer than the retrieved list. A missing
        // relevant item still increases the best possible discounted gain.
        while ideal_seen < row.k && (ideal_seen as u64) < positives {
            while grades[best] == 0 {
                best -= 1;
            }
            grades[best] -= 1;
            ideal_seen += 1;
            ideal += f64::from((1u32 << best) - 1) / ((ideal_seen + 1) as f64).log2();
        }
        let scores = RankingAtK {
            k: row.k,
            returned: seen as u64,
            hits,
            groups_with_hit: u64::from(hits != 0),
            hit_rate: f64::from(hits != 0),
            precision: hits as f64 / seen.max(1) as f64,
            recall: hits as f64 / positives as f64,
            mrr: reciprocal,
            // The ideal prefix contains min(k, all positives) hits.
            map: precision_sum / ideal_seen as f64,
            ndcg: (dcg / ideal).min(1.),
        };
        visit(scores);
        row.returned += scores.returned;
        row.hits += scores.hits;
        row.groups_with_hit += scores.groups_with_hit;
        row.precision += scores.precision;
        row.recall += scores.recall;
        row.mrr += scores.mrr;
        row.map += scores.map;
        row.ndcg += scores.ndcg;
        if row.k == 10 {
            ndcg_at_10 = scores.ndcg;
        }
    }
    ndcg_at_10
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn unequal_lists_use_query_means_and_only_positive_groups() -> Result<()> {
        let rows = [
            ("a", 0, 1.),
            ("a", 2, 1.),
            ("a", 1, -1.),
            ("b", 0, 3.),
            ("c", 31, -2.),
        ];
        let report = report_scores(rows, &[4, 1, 2])?;
        assert_eq!(report.positive_rows, 3);
        assert!(matches!(
            report.metrics,
            Metrics::Ranking {
                rows: 5,
                groups: 3,
                skipped_zero_gain: 1,
                mrr_at_10: 0.75,
                ..
            }
        ));
        let [one, two, four] = report.at_k[..] else {
            panic!()
        };
        assert_eq!((one.k, one.groups_with_hit, one.hits), (1, 1, 1));
        assert_eq!(
            (one.hit_rate, one.recall, one.precision, one.ndcg),
            (0.5, 0.5, 0.5, 0.5)
        );
        assert_eq!((two.k, two.returned, two.hits), (2, 3, 2));
        assert_eq!(
            (two.hit_rate, two.precision, two.recall, two.mrr),
            (1., 0.75, 0.75, 0.75)
        );
        assert_eq!(
            (four.k, four.returned, four.hits, four.recall),
            (4, 4, 3, 1.)
        );
        assert_eq!(four.precision, (2. / 3. + 1.) / 2.);
        assert_eq!(one.map, one.hit_rate);
        assert_eq!(two.map, (0.5 / 2. + 1.) / 2.);
        assert_eq!(four.map, ((0.5 + 2. / 3.) / 2. + 1.) / 2.);
        assert_eq!(four.ndcg, 1. - report.metrics.score());
        for bad in [&[][..], &[0], &[1, 1], &[65_537], &[10; 65]] {
            assert!(report_scores(rows, bad).is_err());
        }
        assert!(report_scores([("x", 0, 1.)], &[1]).is_err());
        Ok(())
    }

    #[test]
    fn retrieval_misses_reduce_recall_and_ideal_gain_even_for_empty_lists() -> Result<()> {
        let truth =
            CsrMatrix::from_triplets(3, 6, [(0, 2, 2.), (0, 3, 1.), (0, 5, 1.), (1, 0, 31.)])?;
        let report = report_shortlists(&truth, [vec![3], vec![], vec![0, 1]], &[1, 2, 5])?;
        assert_eq!(report.positive_rows, 4);
        assert!(matches!(
            report.metrics,
            Metrics::Ranking {
                groups: 3,
                skipped_zero_gain: 1,
                rows: 3,
                ..
            }
        ));
        let [one, two, five] = report.at_k[..] else {
            panic!()
        };
        for k in [one, two, five] {
            assert_eq!((k.hits, k.returned), (1, 1));
            assert_eq!((k.hit_rate, k.precision, k.mrr), (0.5, 0.5, 0.5));
            assert_eq!(k.recall, 1. / 6.);
        }
        let second = 1. / 3_f64.log2();
        assert_eq!((one.map, two.map, five.map), (0.5, 0.25, 1. / 6.));
        assert_eq!(one.ndcg, 0.5 / 3.);
        assert_eq!(two.ndcg, 0.5 / (3. + second));
        assert_eq!(five.ndcg, 0.5 / (3.5 + second));
        Ok(())
    }

    #[test]
    fn visits_only_requested_cutoffs_and_matches_each_separate_graded_report() -> Result<()> {
        let labels = CsrMatrix::from_triplets(
            4,
            5,
            [(0, 1, 31.), (0, 3, 2.), (2, 0, 3.), (3, 2, 4.), (3, 3, 2.)],
        )?;
        let lists = [vec![3, 0], vec![1], vec![], vec![3, 2, 4]];
        for cutoffs in [&[3, 1, 2], &[10, 3, 50]] {
            let mut seen = Vec::new();
            let report = report_shortlists_by_query(&labels, &lists, cutoffs, |i, s| {
                seen.push((i, s));
            })?;
            assert_eq!(report, report_shortlists(&labels, &lists, cutoffs)?);
            let mut expected = Vec::new();
            for i in [0, 2, 3] {
                let row = labels.select_rows(&[i], 128)?;
                let single = report_shortlists(&row, [&lists[i]], cutoffs)?;
                expected.extend(single.at_k.into_iter().map(|s| (i, s)));
            }
            assert_eq!(seen, expected);
        }
        Ok(())
    }

    #[test]
    fn reject_misaligned_lists_duplicates_and_invalid_grades() -> Result<()> {
        let truth = CsrMatrix::from_triplets(2, 4, [(0, 0, 1.)])?;
        for lists in [
            vec![vec![0]],
            vec![vec![0], vec![], vec![]],
            vec![vec![0, 0], vec![]],
            vec![vec![], vec![3, 3]],
            vec![vec![0], vec![4]],
        ] {
            assert!(report_shortlists(&truth, lists, &[1]).is_err());
        }
        for grade in [-1., 0., 1.5, 32.] {
            let truth = CsrMatrix::from_triplets(1, 2, [(0, 1, grade)])?;
            assert!(report_shortlists(&truth, [[0]], &[1]).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_recall_spec_matches_short_queries_and_stable_ties() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Recall.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(text.lines().count() == 1530, "incomplete recall fixture");
        for line in text.lines() {
            let values = line
                .split_ascii_whitespace()
                .map(str::parse::<u64>)
                .collect::<Result<Vec<_>, _>>()?;
            let [
                a,
                b,
                c,
                d,
                k,
                returned,
                hits,
                positives,
                pool,
                retrieved,
                num,
                den,
                short_num,
                short_den,
            ] = values[..]
            else {
                anyhow::bail!("malformed recall fixture")
            };
            let rows = [a, b, c, d].map(|g| ("one", g as u8, 1.));
            let report = report_scores(rows, &[k as usize])?;
            let list = report.at_k[0];
            assert_eq!(
                (list.returned, list.hits, report.positive_rows),
                (returned, hits, positives)
            );
            assert_eq!(list.precision, hits as f64 / returned as f64);
            assert_eq!(list.recall, hits as f64 / positives as f64);
            assert!((list.map - num as f64 / den as f64).abs() <= f64::EPSILON);
            let truth = CsrMatrix::from_sorted_rows(
                4,
                [[a, b, c, d].into_iter().map(|g| g as f32).enumerate()],
            )?;
            let ids: Vec<_> = (0..pool as u32).collect();
            let short = report_shortlists(&truth, [ids], &[k as usize])?;
            let list = short.at_k[0];
            assert_eq!(short.positive_rows, positives);
            assert_eq!((list.returned, list.hits), (k.min(pool), retrieved));
            assert_eq!(list.recall, retrieved as f64 / positives as f64);
            assert_eq!(list.precision, retrieved as f64 / k.min(pool).max(1) as f64);
            assert!((list.map - short_num as f64 / short_den as f64).abs() <= f64::EPSILON);
        }
        Ok(())
    }

    proptest! {
        #[test]
        fn shortlists_match_scored_catalog_with_missing_items_held_out(
            mut grades in prop::collection::vec(0u8..=31, 1..80),
            keep in 0..81usize,
        ) {
            grades.push(1);
            let n = grades.len();
            let truth = CsrMatrix::from_sorted_rows(n, [grades.iter().map(|&g| f32::from(g)).enumerate()]).unwrap();
            let order: Vec<_> = (0..n as u32).rev().take(keep).collect();
            let report = report_shortlists(&truth, [&order], &[1, 3, 10, 50, 100]).unwrap();
            let mut sorted = grades.clone();
            sorted.sort_unstable_by(|a,b| b.cmp(a));
            let positives = sorted.iter().filter(|&&g| g > 0).count();
            for row in &report.at_k {
                let shown = order.iter().take(row.k).map(|&i| grades[i as usize]).collect::<Vec<_>>();
                let hits = shown.iter().filter(|&&g| g > 0).count();
                let gain = |v: &[u8]| v.iter().take(row.k).enumerate()
                    .map(|(i, &g)| (2f64.powi(g as i32) - 1.) / ((i + 2) as f64).log2()).sum::<f64>();
                prop_assert!((row.ndcg - gain(&shown) / gain(&sorted)).abs() < 1e-12);
                prop_assert_eq!(row.recall, hits as f64 / positives as f64);
                prop_assert_eq!(row.precision, hits as f64 / shown.len().max(1) as f64);
                let credit = shown.iter().enumerate().filter(|&(_, &g)| g > 0)
                    .enumerate().map(|(hit, (rank, _))| (hit + 1) as f64 / (rank + 1) as f64)
                    .sum::<f64>();
                prop_assert_eq!(row.map, credit / row.k.min(positives) as f64);
            }
            if keep >= n {
                let scored = grades.iter().enumerate().map(|(i,&g)| ("q", g, i as f32));
                prop_assert_eq!(report, report_scores(scored, &[1, 3, 10, 50, 100]).unwrap());
            }
        }

        #[test]
        fn prefixes_match_full_stable_sort(
            mut values in prop::collection::vec((0u8..=31, -3i8..=3), 1..150),
        ) {
            values.push((1, 0)); // at least one positive
            let report = report_scores(values.iter().map(|&(g, s)| ("x", g, s as f32)), &[1, 3, 10, 37]).unwrap();
            let mut ideal = values.clone();
            ideal.sort_by_key(|v| std::cmp::Reverse(v.0));
            values.sort_by_key(|v| std::cmp::Reverse(v.1));
            for row in report.at_k {
                let dcg = |v: &[(u8, i8)]| v.iter().take(row.k).enumerate()
                    .map(|(i, &(g, _))| (2f64.powi(g as i32) - 1.) / ((i+2) as f64).log2())
                    .sum::<f64>();
                let first = values.iter().take(row.k).position(|v| v.0 != 0);
                prop_assert_eq!(row.mrr, first.map_or(0., |i| 1. / (i+1) as f64));
                prop_assert!((row.ndcg - dcg(&values) / dcg(&ideal)).abs() < 1e-12);
                prop_assert_eq!(row.hits, values.iter().take(row.k).filter(|v| v.0 != 0).count() as u64);
                prop_assert_eq!(row.recall, row.hits as f64 / report.positive_rows as f64);
            }
        }
    }
}
