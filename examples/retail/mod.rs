//! Shared input checks for the retail playbook and ranking examples.
use anyhow::{Result, ensure};
use std::path::Path;

pub struct Retail {
    pub names: Vec<String>,
    pub events: Vec<(u32, u64, usize)>,
}

pub fn load(dir: &Path) -> Result<Retail> {
    let mut names = Vec::new();
    for record in csv::Reader::from_path(dir.join("catalog.csv"))?.deserialize() {
        let (item, name): (usize, String) = record?;
        ensure!(item == names.len(), "product IDs must follow catalog order");
        names.push(name);
    }
    let events = csv::Reader::from_path(dir.join("events.csv"))?
        .deserialize()
        .collect::<csv::Result<Vec<_>>>()?;
    Ok(Retail { names, events })
}
