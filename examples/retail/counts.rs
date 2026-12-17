//! Load purchase counts separately from product descriptions so a
//! caller with a known catalog width needs only the event file.
use anyhow::{Result, ensure};
use std::path::Path;
use tabrivet::baskets::PurchaseHistory;

pub fn names(dir: &Path) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for record in csv::Reader::from_path(dir.join("catalog.csv"))?.deserialize() {
        let (item, name): (usize, String) = record?;
        ensure!(item == names.len(), "product IDs must follow catalog order");
        names.push(name);
    }
    Ok(names)
}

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
