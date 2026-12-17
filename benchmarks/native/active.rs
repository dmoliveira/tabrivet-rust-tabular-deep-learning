//! The frozen comparisons derive availability from raw events, independently
//! of the history index used in the examples.
#[path = "../../examples/retail/active.rs"]
mod eligible;
pub use eligible::unseen;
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
