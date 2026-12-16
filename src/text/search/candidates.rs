//! One validated, bounded list per CSV export. Empty and absent differ.
use crate::data::{Dataset, Decoder};
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub(super) fn read(path: &Path, documents: usize) -> Result<(Vec<u32>, Dataset)> {
    let (mut input, columns) = Decoder::open_strict(path, true)?;
    ensure!(
        columns.len() == 1 && columns.contains_key("index"),
        "expected one candidate column named index"
    );
    let mut ids = Vec::new();
    while let Some(row) = input.read()? {
        let n = ids.len() + 1;
        ensure!(n <= 1 << 20, "candidate CSV exceeds 1048576 IDs");
        ensure!(row.len() == 1, "expected one candidate ID at data row {n}");
        let id: u32 = row
            .field(0)
            .parse()
            .with_context(|| format!("invalid candidate ID at data row {n}"))?;
        ensure!(
            (id as usize) < documents && ids.last().is_none_or(|&prev| prev < id),
            "expected strictly increasing candidate IDs in bounds at data row {n}"
        );
        ids.push(id);
    }
    let source = Dataset {
        rows: ids.len() as u64,
        groups: None,
        sha256: input.into_sha256()?,
    };
    Ok((ids, source))
}
