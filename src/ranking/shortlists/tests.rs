use crate::{
    matrix::CsrMatrix,
    ranking::{
        report_discovery_by_query, report_recommendations, report_shortlists,
        report_shortlists_by_query,
    },
};
use anyhow::Result;
use proptest::prelude::*;

proptest! {
    #[test]
    fn graded_prefixes_and_visits_match_complete_sorted_lists(
        rows in prop::collection::vec(
            prop::collection::vec((-4i8..=4, 0u8..=31, any::<bool>()), 0..110), 2..8
        ),
        cutoffs in prop::collection::btree_set(1usize..=37, 1..6),
    ) {
        let make = |value: fn((i8,u8,bool)) -> f32| {
            CsrMatrix::from_sorted_rows(111, rows.iter().map(|row| {
                row.iter().copied().map(value).enumerate()
            })).unwrap()
        };
        let scores = make(|(s, _, _)| s.into());
        let history = make(|(_, _, seen)| if seen { -1. } else { 0. });
        // Row 0 is unlabeled. The final query always misses item 110.
        let labels = CsrMatrix::from_sorted_rows(111, rows.iter().enumerate().map(|(i,row)| {
            row.iter().enumerate().filter(move |_| i > 0)
                .map(|(j, &(_, grade, _))| (j, grade as f32))
                .chain((i+1 == rows.len()).then_some((110, 31.)))
        })).unwrap();
        let ks: Vec<_> = cutoffs.into_iter().rev().collect();
        let lists: Vec<_> = scores.ranked_columns().collect();
        let (mut visits, mut expected) = (Vec::new(), Vec::new());
        let ranking = scores.report_shortlists_by_query(&labels, &ks, |i,s| visits.push((i,s))).unwrap();
        let reference = report_shortlists_by_query(&labels, &lists, &ks, |i,s| expected.push((i,s))).unwrap();
        prop_assert_eq!(visits, expected);
        prop_assert_eq!(&ranking, &reference);
        let rec = scores.report_recommendations(&labels, &ks).unwrap();
        prop_assert_eq!(&rec.ranking, &ranking);
        prop_assert_eq!(&rec, &report_recommendations(&labels, &lists, &ks).unwrap());
        let (mut hits, mut want) = (Vec::new(), Vec::new());
        let report = scores.report_discovery_by_query(&history, &labels, &ks, |i,s| hits.push((i,s))).unwrap();
        let baseline = report_discovery_by_query(&history, &labels, &lists, &ks, |i,s| want.push((i,s))).unwrap();
        prop_assert_eq!(hits, want);
        prop_assert_eq!(&report.recommendations, &rec);
        prop_assert_eq!(report, baseline);
    }
}

#[test]
fn negative_boundary_ties_and_unrequested_ten_in_a_wide_catalog() -> Result<()> {
    let width = i32::MAX as usize;
    let last = width - 1;
    let scores = CsrMatrix::from_sorted_rows(
        width,
        [
            (0..100_000)
                .map(|i| (i, -f32::MAX))
                .chain([(last, -f32::from_bits(1))])
                .collect::<Vec<_>>(),
            vec![(50, 1.)],
            vec![],
        ],
    )?;
    let labels = CsrMatrix::from_triplets(3, width, [(0, 8, 3.), (0, 9, 2.), (2, 50, 1.)])?;
    let mut visits = Vec::new();
    let report = scores.report_shortlists_by_query(&labels, &[2], |i, s| visits.push((i, s.k)))?;
    assert_eq!(visits, [(0, 2), (2, 2)]);
    assert_eq!(report.metrics.rows(), 100_002);
    assert_eq!(report.at_k[0].hits, 0);
    let all = scores.report_recommendations(&labels, &[11, 10, 2])?;
    assert_eq!(all.ranking.metrics, report.metrics);
    assert_eq!(all.ranking.at_k[1].hits, 1);
    assert_eq!(all.ranking.at_k[2].hits, 2);
    assert_eq!(all.exposure[0].distinct_items, 3);
    assert_eq!(all.exposure[0].lists_shorter_than_k, 2);
    assert_eq!(scores.report_shortlists(&labels, &[2])?, report);
    let mut scratch = Vec::new();
    scores.ranked_prefix(0, 10, &mut scratch)?;
    assert!(scratch.capacity() <= 20);
    assert_eq!(scratch[0].0, last as u32);
    assert!(scratch[1..].iter().map(|e| e.0).eq(0..9));
    Ok(())
}

#[test]
fn unlabeled_tail_contributes_only_lengths_and_requested_exposure() -> Result<()> {
    let scores = CsrMatrix::from_sorted_rows(
        10_000,
        [
            (0..10).map(|id| (id, -1.)).collect::<Vec<_>>(),
            (0..10_000).map(|id| (id, id as f32 + 1.)).collect(),
        ],
    )?;
    let labels = CsrMatrix::from_triplets(2, 10_000, [(0, 9, 1.)])?;
    let ranking = scores.report_shortlists(&labels, &[1])?;
    assert_eq!(ranking.metrics.rows(), 10_010);
    assert_eq!(ranking.at_k[0].hits, 0);
    assert_eq!(
        ranking,
        report_shortlists(&labels, scores.ranked_columns(), &[1])?
    );
    let discovery = scores.report_discovery(&labels, &labels, &[1])?;
    assert_eq!(discovery.recommendations.ranking, ranking);
    let exposure = discovery.recommendations.exposure[0];
    assert_eq!((exposure.returned, exposure.distinct_items), (2, 2));
    let ten = scores.report_shortlists(&labels, &[10])?;
    assert_eq!(ranking.metrics, ten.metrics);
    assert_eq!(ten.at_k[0].hits, 1);
    let mut bad = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    bad.push(10);
    assert!(report_shortlists(&labels, [vec![], bad], &[1]).is_err());
    Ok(())
}

#[test]
fn reject_bad_shapes_before_visits_and_validate_beyond_the_prefix() -> Result<()> {
    let scores = CsrMatrix::from_triplets(2, 40, [(0, 1, 1.)])?;
    let empty = CsrMatrix::from_triplets(2, 40, [])?;
    assert!(scores.report_recommendations(&empty, &[1]).is_err());
    let missed = empty.report_recommendations(&scores, &[1])?;
    assert_eq!(missed.ranking.at_k[0].recall, 0.);
    assert_eq!(missed.exposure[0].lists_shorter_than_k, 2);
    for (rows, width) in [(2, 39), (2, 41), (1, 40), (3, 40)] {
        let other = CsrMatrix::from_triplets(rows, width, [(0, 1, 1.)])?;
        let result = scores.report_shortlists_by_query(&other, &[1], |_, _| panic!("bad shape"));
        assert!(result.is_err());
        assert!(scores.report_recommendations(&other, &[1]).is_err());
        assert!(scores.report_discovery(&other, &scores, &[1]).is_err());
    }
    for ks in [&[][..], &[1, 1], &[0], &[65_537]] {
        assert!(scores.report_discovery(&scores, &scores, ks).is_err());
    }
    for grade in [-1., 1.5, 32.] {
        let invalid = CsrMatrix::from_triplets(2, 40, [(0, 0, 1.), (1, 39, grade)])?;
        let mut visits = Vec::new();
        let result = scores.report_discovery_by_query(&scores, &invalid, &[1], |i, _| {
            visits.push(i);
        });
        assert!(result.is_err());
        assert_eq!(visits, [0]);
    }
    for bad in [2, 40] {
        let tail = (0..30).chain([bad]).collect::<Vec<_>>();
        assert!(report_shortlists(&scores, [vec![1], tail], &[1]).is_err());
    }
    Ok(())
}
