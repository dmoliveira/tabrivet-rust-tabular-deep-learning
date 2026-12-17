//! Product IDs are local to a catalog and must follow file order.
use anyhow::{Result, ensure};
use std::path::Path;

pub fn names(dir: &Path) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for record in csv::Reader::from_path(dir.join("catalog.csv"))?.deserialize() {
        let (item, name): (usize, String) = record?;
        ensure!(item == names.len(), "product IDs must follow catalog order");
        names.push(name);
    }
    Ok(names)
}
