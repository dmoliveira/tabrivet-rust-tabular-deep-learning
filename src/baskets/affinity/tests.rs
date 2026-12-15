use super::*;
use crate::{matrix::DenseMatrix, ranking::report_discovery};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

fn log(events: impl IntoIterator<Item = (u32, u64, usize)>) -> Result<PurchaseLog> {
    PurchaseLog::new(DenseMatrix::from_flat(1, vec![1.; 3])?, events)
}

#[test]
fn spacing_matters_but_same_day_copies_and_future_events_do_not() -> Result<()> {
    let events = [(6, 7, 0), (4, 7, 1), (8, 7, 0)];
    let past = log(events)?;
    let all = log(events
        .into_iter()
        .rev()
        .chain([(8, 7, 0), (10, 7, 0), (10, 9, 1), (11, 7, 2)]))?;
    let bytes = 2 * size_of::<usize>() + 2 * 8;
    assert!(all.before_with_decay(10, 2, bytes - 1).is_err());
    let (s, weights) = all.before_with_decay(10, 2, bytes)?;
    assert_eq!(weights.summary().sparse_bytes, bytes);
    assert_eq!(s.shoppers(), [7]);
    assert_eq!(s.history().row(0)?, [(0, 2.), (1, 1.)]);
    assert_eq!(weights.row(0)?, [(0, 0.75), (1, 0.125)]);
    assert_eq!(s.days_since_last_purchase(0)?, 2);
    assert!(s.days_since_last_purchase(1).is_err());
    let (prefix, earlier) = past.before_with_decay(10, 2, bytes)?;
    assert_eq!(weights, earlier);
    assert_eq!(s.history(), prefix.history());
    assert_eq!(s.ages, prefix.ages);
    assert_eq!(
        s.history().peer_votes(2, 128)?,
        prefix.history().peer_votes(2, 128)?
    );
    assert_eq!(all.labels_until(&s, 11)?.row(0)?, [(0, 1.)]);
    assert_eq!(all.labels_until(&s, 12)?, all.window(10..12)?.1);
    assert!(all.labels_until(&s, 10).is_err());
    assert!(all.labels_until(&prefix, 11).is_err());
    let spaced = log([(4, 7, 0), (4, 7, 1), (8, 7, 0)])?;
    let (same, lower) = spaced.before_with_decay(10, 2, bytes)?;
    assert_eq!(same.history(), s.history());
    assert_eq!(same.ages, s.ages);
    assert_eq!(lower.row(0)?, [(0, 0.625), (1, 0.125)]);
    let (_, later) = past.before_with_decay(12, 2, bytes)?;
    assert_eq!(later.row(0)?, [(0, 0.375), (1, 0.0625)]);
    Ok(())
}

#[test]
fn decay_can_add_a_candidate_before_truncation_and_tie_a_graph_score() -> Result<()> {
    let past = log([(6, 7, 0), (4, 7, 1), (8, 7, 0)])?;
    let (s, a) = past.before_with_decay(10, 2, 256)?;
    let h = s.history();
    let g = CsrMatrix::from_triplets(3, 3, [(0, 2, 0.25), (1, 2, 0.25)])?;
    let run = |k, w| h.mul_sparse_add_top_k(&g, &a, w, k, 256);
    assert_eq!(run(3, 1.)?.row(0)?, [(0, 0.75), (1, 0.125), (2, 0.75)]);
    assert_eq!(run(2, 1.)?.ranked_columns().next().unwrap(), [0, 2]);
    assert_eq!(run(1, 1.)?.row(0)?, [(0, 0.75)]);
    assert_eq!(run(3, 0.)?.row(0)?, [(2, 0.75)]);
    let scores = h.mul_sparse(&g, 256)?;
    for k in 1..=3 {
        assert_eq!(run(k, 1.)?, scores.add_scaled_top_k(&a, 1., k, 256)?);
    }
    let (_, ones) = past.before_with_affinity(10, 256, |_| 1.)?;
    assert_eq!(&ones, h);
    Ok(())
}

#[test]
fn rounded_zeros_keep_shoppers_and_seen_status() -> Result<()> {
    let log = log([(0, u64::MAX, 0), (200, u64::MAX, 0)])?;
    let bytes = 2 * size_of::<usize>();
    let (s, a) = log.before_with_decay(200, 1, bytes)?;
    assert_eq!(a.shape(), (1, 3));
    assert!(a.row(0)?.is_empty());
    assert_eq!(s.history().row(0)?, [(0, 1.)]);
    let truth = log.labels_until(&s, 201)?;
    let r = report_discovery(s.history(), &truth, a.ranked_columns(), &[1])?;
    assert_eq!((r.repeat_positives, r.new_positives), (1, 0));
    assert_eq!(r.at_k[0].repeat_hits, 0);
    let (s, a) = log.before_with_decay(u32::MAX, 1, bytes)?;
    assert_eq!(s.days_since_last_purchase(0)?, u32::MAX - 200);
    assert!(a.row(0)?.is_empty());
    assert!(log.before_with_decay(201, 0, 256).is_err());
    assert!(log.before_with_decay(0, 1, 256).is_err());
    for bad in [-1., f64::NAN, f64::INFINITY, f64::from(f32::MAX)] {
        assert!(log.before_with_affinity(201, 256, |_| bad).is_err());
    }
    Ok(())
}

#[test]
fn sum_in_f64_before_rounding_to_a_single_cell() -> Result<()> {
    let log = log([(1, 0, 0), (2, 0, 0), (3, 0, 0), (2, 0, 0)])?;
    let mut ages = Vec::new();
    let (_, a) = log.before_with_affinity(4, 256, |age| {
        ages.push(age);
        if age == 3 { 1. } else { 2_f64.powi(-24) }
    })?;
    assert_eq!(ages, [3, 2, 1]);
    assert_eq!(a.row(0)?, [(0, 1. + f32::EPSILON)]);
    Ok(())
}

proptest! {
    #[test]
    fn sparse_rows_match_deduplicated_day_sets(
        events in prop::collection::vec((0u32..450, 0u64..5, 0usize..3), 0..100),
        cutoff in 1u32..400, half_life in 1u32..90,
    ) {
        let events = events.into_iter().map(|(d,s,i)| (d, 31*s, i))
            .chain([(0, u64::MAX, 1)]).collect::<Vec<_>>();
        let mut by_shopper = BTreeMap::new();
        for &(d,s,i) in &events {
            if d < cutoff {
                by_shopper.entry(s).or_insert_with(|| [const { BTreeSet::new() }; 3])[i].insert(d);
            }
        }
        let log = log(events).unwrap();
        let (s,a) = log.before_with_decay(cutoff, half_life, 1024).unwrap();
        prop_assert_eq!(s.shoppers(), by_shopper.keys().copied().collect::<Vec<_>>());
        prop_assert_eq!(a.shape(), s.history().shape());
        for (row, items) in by_shopper.values().enumerate() {
            for (i,days) in items.iter().enumerate() {
                let sum = days.iter().map(|d|
                    2_f64.powf(-f64::from(cutoff - d) / f64::from(half_life))
                ).fold(0., |sum, value| sum + value);
                prop_assert_eq!(s.history().get(row,i).unwrap(), days.len() as f32);
                let got = a.get(row,i).unwrap();
                // powf and exp2 can straddle a rounding boundary.
                prop_assert!(got.to_bits().abs_diff((sum as f32).to_bits()) <= 1);
            }
        }
        let bytes = a.summary().sparse_bytes;
        prop_assert!(log.before_with_decay(cutoff, half_life, bytes-1).is_err());
        prop_assert_eq!(log.before_with_decay(cutoff, half_life, bytes).unwrap().1, a);
    }
}
