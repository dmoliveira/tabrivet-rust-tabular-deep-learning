//! Shared loader for anonymous histories and one hidden target per query.
use anyhow::{Result, ensure};
use std::{collections::HashSet, path::Path};
use tabrivet::matrix::{CsrBuilder, CsrMatrix};

pub(super) const N: usize = 294;
pub(super) const BUDGET: usize = 4 << 20;

pub(super) struct Visits {
    pub(super) keys: Vec<String>,
    pub(super) seen: CsrMatrix,
    pub(super) hidden: Vec<usize>,
}

impl Visits {
    pub(super) fn load(dir: &Path, split: &str, used: &mut HashSet<String>) -> Result<Self> {
        let mut file = csv::Reader::from_path(dir.join(format!("{split}.csv")))?;
        let mut keys = Vec::new();
        let mut rows = CsrBuilder::new(N, BUDGET)?;
        let mut hidden = Vec::new();
        let expected = if split == "reference" { 2 } else { 3 };
        ensure!(file.headers()?.len() == expected, "wrong visit table");
        let mut row = csv::StringRecord::new();
        while file.read_record(&mut row)? {
            let key = row[0].to_owned();
            ensure!(
                used.insert(key.clone()) && keys.last().is_none_or(|prev| prev < &key),
                "visitor repeated across splits or out of order: {key}"
            );
            let target = row.get(2).map(str::parse::<usize>).transpose()?;
            if let Some(id) = target {
                ensure!(id < N, "invalid target");
                hidden.push(id);
            }
            // ANCHOR: append
            ensure!(!row[1].trim().is_empty(), "missing visible history");
            rows.try_push_row(row[1].split_ascii_whitespace().map(|s| {
                let area = s.parse()?;
                ensure!(Some(area) != target, "target in visible history");
                Ok((area, 1.))
            }))?;
            // ANCHOR_END: append
            keys.push(key);
        }
        Ok(Self {
            keys,
            seen: rows.finish()?,
            hidden,
        })
    }

    pub(super) fn labels(&self) -> Result<CsrMatrix> {
        CsrMatrix::from_sorted_rows(N, self.hidden.iter().map(|&col| [(col, 1.)]))
    }
}
