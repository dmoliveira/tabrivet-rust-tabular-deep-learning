use super::*;
use crate::baskets::PurchaseHistoryBuilder;
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn require_an_earlier_buyer_and_a_nonempty_interval() -> Result<()> {
    let empty = PurchaseHistory::new(2, [])?;
    let log = PurchaseHistory::new(2, [(1, 1, 0)])?;
    for sales in [&empty, &log] {
        assert!(sales.counts_before(1, usize::MAX).is_err());
        assert!(sales.window(1..2, usize::MAX).is_err());
    }
    for end in [1, 2] {
        assert!(log.window(2..end, usize::MAX).is_err());
    }
    let bytes = 4 * size_of::<usize>() + 16;
    assert!(log.window(2..3, bytes - 1).is_err());
    let w = log.window(2..3, bytes)?;
    assert_eq!(w.shoppers, [1]);
    assert_eq!(w.labels.shape(), (1, 2));
    assert!(w.labels.row(0)?.is_empty());
    Ok(())
}

#[test]
fn wide_and_packed_cutoffs_exclude_the_end_and_keep_original_ids() -> Result<()> {
    for start in [(1 << 20) - 3, u32::MAX - 2] {
        let last = u64::MAX;
        let events = [
            (start + 2, last, 4094),
            (start + 1, last, 4095),
            (start, last, 4095),
            (start, last, 63),
            (start, 9, 2),
            (start - 1, last, 64),
            (0, last, 64),
            (0, last, 64),
            (0, 0, 4095),
        ];
        let mut builder = PurchaseHistoryBuilder::new(4096, events.len() as u32)?;
        for (day, shopper, item) in events {
            builder.push(day, shopper, item)?;
        }
        let sales = builder.finish()?;
        let w = sales.window(start..start + 2, 1024)?;
        assert_eq!(w.shoppers, [0, last]);
        assert_eq!(w.history.shape(), (2, 4096));
        assert_eq!(w.history.row(1)?, [(64, 2.)]);
        assert!(w.labels.row(0)?.is_empty());
        assert_eq!(w.labels.row(1)?, [(63, 1.), (4095, 1.)]);
        let (ids, counts) = sales.counts_before(start + 2, 1024)?;
        assert_eq!(ids, [0, 9, last]);
        assert_eq!(counts.row(2)?, [(63, 1.), (64, 2.), (4095, 2.)]);
    }
    Ok(())
}

proptest! {
    #[test]
    fn windows_match_independent_day_sets_at_the_joint_byte_limit(
        events in prop::collection::vec((0u32..12, 0u64..13, 0usize..7), 0..160),
        start in 0u32..14,
        length in 1u32..12,
    ) {
        let days = start..start + length;
        let mut history = BTreeMap::new();
        let mut labels = BTreeSet::new();
        for &(day, id, item) in &events {
            if day < start {
                history.entry(id).or_insert_with(BTreeMap::new)
                    .entry(item).or_insert_with(BTreeSet::new).insert(day);
            } else if days.contains(&day) {
                labels.insert((id, item));
            }
        }
        let sales = PurchaseHistory::new(9, events).unwrap();
        if history.is_empty() {
            prop_assert!(sales.window(days, usize::MAX).is_err());
            prop_assert!(sales.counts_before(start, usize::MAX).is_err());
            return Ok(());
        }
        let ids: Vec<_> = history.keys().copied().collect();
        let counts = CsrMatrix::from_sorted_rows(9, history.values().map(|row| {
            row.iter().map(|(&item, days)| (item, days.len() as f32))
        })).unwrap();
        let bought = CsrMatrix::from_sorted_rows(9, ids.iter().map(|&id| {
            labels.range((id, 0)..=(id, 8)).map(|&(_, item)| (item, 1.))
        })).unwrap();
        let bytes = size_of_val(ids.as_slice()) + counts.summary().sparse_bytes;
        let total = bytes + bought.summary().sparse_bytes;
        prop_assert!(sales.counts_before(start, bytes - 1).is_err());
        prop_assert!(sales.window(days.clone(), total - 1).is_err());
        let w = sales.window(days, total).unwrap();
        prop_assert_eq!(&w.shoppers, &ids);
        prop_assert_eq!(&w.history, &counts);
        prop_assert_eq!(w.labels, bought);
        prop_assert_eq!(sales.counts_before(start, bytes).unwrap(), (ids, counts));
    }
}
