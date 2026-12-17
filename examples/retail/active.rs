//! Recently purchased products are a proxy for the active assortment.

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
