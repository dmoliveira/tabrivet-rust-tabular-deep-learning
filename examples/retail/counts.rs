//! Load purchase counts separately from product descriptions so a
//! caller with a known catalog width needs only the event file.
#[path = "catalog.rs"]
mod catalog;
use anyhow::Result;
pub use catalog::names;
use std::path::Path;
use tabrivet::baskets::PurchaseHistory;

pub fn load(dir: &Path, items: usize, max_events: Option<u32>) -> Result<PurchaseHistory> {
    let path = dir.join("events.csv");
    if let Some(limit) = max_events {
        return PurchaseHistory::from_csv(&path, items, limit);
    }
    let events = csv::Reader::from_path(path)?
        .deserialize()
        .collect::<csv::Result<Vec<_>>>()?;
    PurchaseHistory::new(items, events)
}
