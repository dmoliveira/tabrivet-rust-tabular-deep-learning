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

#[test]
fn shopper_gaps_and_catalog_word_boundaries_preserve_callback_and_label_order() -> Result<()> {
    for first in [0, u64::MAX - 2] {
        // Both a sparse ID range and a compact one with a missing middle ID.
        let events = [
            (3, u64::MAX, 4095),
            (0, first, 64),
            (2, first, 63),
            (1, u64::MAX, 0),
            (2, first, 63),
            (2, u64::MAX, 64),
            (0, first, 4095),
            (0, u64::MAX, 4095),
            (1, first, 64),
            (5, first, 4095),
            (4, first, 0),
            (4, first, 4095),
        ];
        let catalog = DenseMatrix::from_flat(1, vec![1.; 4096])?;
        let log = PurchaseLog::new(catalog.clone(), events)?;
        let mut order = Vec::new();
        let (s, weights) = log.before_with_affinity(3, 128, |age| {
            order.push(age);
            1.
        })?;
        assert_eq!(order, [1, 3, 2, 3, 2, 1, 3]);
        assert_eq!(s.shoppers(), [first, u64::MAX]);
        assert_eq!(&weights, s.history());
        assert_eq!(weights.row(0)?, [(63, 1.), (64, 2.), (4095, 1.)]);
        assert_eq!(weights.row(1)?, [(0, 1.), (64, 1.), (4095, 1.)]);
        assert_eq!(s.item_ages(0)?, [1, 2, 3]);
        assert_eq!(s.item_ages(1)?, [2, 1, 3]);
        assert!(s.item_ages(2).is_err());
        let labels = log.labels_until(&s, 6)?;
        assert_eq!(labels.row(0)?, [(0, 1.), (4095, 1.)]);
        assert_eq!(labels.row(1)?, [(4095, 1.)]);
        assert!(PurchaseLog::new(catalog, [(0, first, 0), (7, first, usize::MAX)]).is_err());
    }
    Ok(())
}

#[test]
fn first_wide_day_does_not_wrap_or_change_earlier_rows() -> Result<()> {
    let limit = 1 << 20;
    let catalog = DenseMatrix::from_flat(1, vec![1.; 4096])?;
    for second in [1, u64::MAX] {
        let events = [
            (limit - 1, 0, 4095),
            (0, second, 0),
            (limit - 1, 0, 4095),
            (limit - 2, 0, 4095),
            (limit - 1, second, 4095),
        ];
        let packed = PurchaseLog::new(catalog.clone(), events)?;
        let wide = PurchaseLog::new(
            catalog.clone(),
            events
                .into_iter()
                .chain([(limit, 0, 0), (u32::MAX, second, 1)]),
        )?;
        for cutoff in [limit - 1, limit] {
            let (a, wa) = packed.before_with_decay(cutoff, 1, 128)?;
            let (b, wb) = wide.before_with_decay(cutoff, 1, 128)?;
            assert_eq!(a.history(), b.history());
            assert_eq!(a.ages, b.ages);
            assert_eq!(wa, wb);
            if cutoff < limit {
                assert_eq!(
                    packed.labels_until(&a, limit)?,
                    wide.labels_until(&b, limit)?
                );
            }
        }
        let (past, y) = wide.window(limit..limit + 1)?;
        assert_eq!(past.history().row(0)?, [(4095, 2.)]);
        assert_eq!(past.item_ages(0)?, [1]);
        assert_eq!(y.row(0)?, [(0, 1.)]);
        assert!(y.row(1)?.is_empty());
        assert_eq!(
            packed.before(u32::MAX)?.item_ages(0)?,
            [u32::MAX - (limit - 1)]
        );
        assert_eq!(
            wide.before(u32::MAX)?.history().row(1)?,
            [(0, 1.), (4095, 1.)]
        );
    }
    Ok(())
}

proptest! {
    #[test]
    fn sparse_rows_match_deduplicated_day_sets(
        events in prop::collection::vec((0u32..450, 0u64..5, 0usize..3), 0..100),
        cutoff in 1u32..400, half_life in 1u32..90, compact in any::<bool>(),
    ) {
        let high = if compact { 4 } else { u64::MAX };
        let events = events.into_iter().map(|(d,s,i)| (d, if compact { s } else { 31*s }, i))
            .chain([(0, high, 1)]).collect::<Vec<_>>();
        let mut by_shopper = BTreeMap::new();
        let mut future = BTreeSet::new();
        for &(d,s,i) in &events {
            if d < cutoff {
                by_shopper.entry(s).or_insert_with(|| [const { BTreeSet::new() }; 3])[i].insert(d);
            } else if d < cutoff + 31 {
                future.insert((s, i));
            }
        }
        let log = log(events).unwrap();
        let (s,a) = log.before_with_decay(cutoff, half_life, 1024).unwrap();
        prop_assert_eq!(s.shoppers(), by_shopper.keys().copied().collect::<Vec<_>>());
        prop_assert_eq!(a.shape(), s.history().shape());
        let labels = log.labels_until(&s, cutoff + 31).unwrap();
        prop_assert_eq!(labels.shape(), s.history().shape());
        for (row, items) in by_shopper.values().enumerate() {
            let ages = items.iter().filter_map(|days| days.last().map(|d| cutoff - d)).collect::<Vec<_>>();
            prop_assert_eq!(s.item_ages(row).unwrap(), ages);
            for (i,days) in items.iter().enumerate() {
                let sum = days.iter().map(|d|
                    2_f64.powf(-f64::from(cutoff - d) / f64::from(half_life))
                ).fold(0., |sum, value| sum + value);
                prop_assert_eq!(s.history().get(row,i).unwrap(), days.len() as f32);
                prop_assert_eq!(labels.get(row,i).unwrap(), f32::from(future.contains(&(s.shoppers()[row],i))));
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
