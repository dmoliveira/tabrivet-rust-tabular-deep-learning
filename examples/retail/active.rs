//! Recently purchased products are a proxy for the active assortment.
use std::collections::BTreeSet;

/// Active product IDs, in original catalog order, strictly before the cutoff.
pub fn recent(events: &[(u32, u64, usize)], cutoff: u32) -> Vec<usize> {
    let days = cutoff.saturating_sub(7)..cutoff;
    events
        .iter()
        .filter(|e| days.contains(&e.0))
        .map(|e| e.2)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Subtract one sorted CSR history row. Reuse `ids` for the next shopper.
pub fn unseen(active: &[usize], mut history: &[(u32, f32)], ids: &mut Vec<usize>) {
    ids.clear();
    for &id in active {
        while history.first().is_some_and(|p| (p.0 as usize) < id) {
            history = &history[1..];
        }
        if history.first().is_none_or(|p| p.0 as usize != id) {
            ids.push(id);
        }
    }
}
