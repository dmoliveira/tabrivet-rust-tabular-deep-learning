//! Compare fresh recommendations with the manual's archived October lists.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{fs, path::Path};

#[derive(Deserialize)]
struct Example {
    history: Vec<u32>,
    labels: Vec<u32>,
    lists: [Vec<u32>; 2],
}

#[derive(Deserialize)]
struct Depth {
    method: String,
    k: usize,
    new_hits: u64,
    repeat_hits: u64,
    buyers_with_new_hit: u64,
    buyers_with_repeat_hit: u64,
}

pub(super) fn verify(root: &Path, dir: &Path) -> Result<()> {
    let sample: Example = serde_json::from_slice(&fs::read(root.join("design/snap.json"))?)?;
    let cases: Vec<Value> =
        serde_json::from_slice(&fs::read(root.join("design/buyer-bm25.json"))?)?;
    let guide = cases
        .iter()
        .find(|c| c["products"] == 128 && c["cohort"] == "all")
        .context("missing bundled buyer comparison")?;
    let mut ranks = csv::Reader::from_path(dir.join("ranks.csv"))?.into_deserialize();
    let mut depths = csv::Reader::from_path(dir.join("depths.csv"))?.into_deserialize();
    for (i, method) in ["Cosine", "BM25"].into_iter().enumerate() {
        for (j, id) in sample.lists[i].iter().enumerate() {
            let row: (String, usize, u32, bool, bool) = ranks.next().context("missing rank")??;
            ensure!(
                row.0 == method
                    && row.1 == j + 1
                    && row.2 == *id
                    && row.3 == sample.history.contains(id)
                    && row.4 == sample.labels.contains(id),
                "shopper 2738: {method} differs at rank {}",
                j + 1
            );
        }
        for k in 1..=50 {
            let row: Depth = depths.next().context("missing list length")??;
            let new = &guide["new"][k - 1];
            let repeat = &guide["repeat"][k - 1];
            ensure!(
                row.method == method
                    && row.k == k
                    && new["hits"][i] == row.new_hits
                    && repeat["hits"][i] == row.repeat_hits
                    && new["buyers"][i] == row.buyers_with_new_hit
                    && repeat["buyers"][i] == row.buyers_with_repeat_hit,
                "{method} hits or buyers differ from the guide at {k}"
            );
        }
    }
    ensure!(ranks.next().is_none() && depths.next().is_none());
    println!("Checked shopper 2738 and both methods at all 50 list lengths.");
    Ok(())
}
