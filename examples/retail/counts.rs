//! Load purchase counts separately from product descriptions so a
//! caller with a known catalog width needs only the event file.
#[path = "catalog.rs"]
mod catalog;
use anyhow::Result;
pub use catalog::names;
use std::path::Path;
use tabrivet::baskets::PurchaseHistory;

pub fn load(dir: &Path, items: usize, max_events: Option<u32>) -> Result<PurchaseHistory> {
    // A row limit must never change which columns identify a purchase.
    PurchaseHistory::from_csv(
        &dir.join("events.csv"),
        items,
        max_events.unwrap_or(u32::MAX),
    )
}
