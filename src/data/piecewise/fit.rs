//! Exact type-7 knots from observed training values.
use super::PiecewiseEdges;
use crate::{
    Schema,
    data::quartiles::{key, value},
    order::{self, Buffer, Keys},
};
use anyhow::{Context, Result, ensure};
use std::io::{Read, Seek};

const LIMIT: usize = 32 * 1024;

struct Column {
    feature: usize,
    bins: usize,
    rows: u64,
    keys: Buffer<LIMIT, u32>,
}

pub(in crate::data) struct Fitter(Vec<Column>);

impl Fitter {
    pub(in crate::data) fn new(schema: &Schema) -> Self {
        let mut columns = Vec::with_capacity(schema.piecewise_bins.len());
        for (feature, name) in schema.features.iter().enumerate() {
            if let Some(&bins) = schema.piecewise_bins.get(name) {
                columns.push(Column {
                    feature,
                    bins,
                    rows: 0,
                    keys: Buffer::preallocated(),
                });
            }
        }
        Self(columns)
    }

    pub(in crate::data) fn push(&mut self, values: &[f32]) -> Result<()> {
        for column in &mut self.0 {
            let x = values[column.feature];
            if !x.is_nan() {
                column.keys.push(key(x))?;
                column.rows += 1;
            }
        }
        Ok(())
    }

    pub(in crate::data) fn finish(
        self,
        mut progress: impl FnMut(u64) -> Result<()>,
    ) -> Result<(Vec<PiecewiseEdges>, u64)> {
        let mut fitted = Vec::with_capacity(self.0.len());
        let mut spill = 0u64;
        let mut read = 0;
        for Column {
            feature,
            bins,
            rows,
            keys,
        } in self.0
        {
            ensure!(rows > 0, "piecewise feature {feature} has no observations");
            let keys = keys.finish()?;
            spill = spill
                .checked_add(keys.spill_bytes())
                .context("piecewise spill size overflow")?;
            let edges = knots(keys, rows, bins, |n| {
                read += n;
                progress(read)
            })?;
            fitted.push(PiecewiseEdges { feature, edges });
        }
        Ok((fitted, spill))
    }
}

fn knots(
    keys: Keys<u32>,
    rows: u64,
    bins: usize,
    progress: impl FnMut(u64) -> Result<()>,
) -> Result<Vec<f64>> {
    let mut ranks = Vec::with_capacity(2 * (bins + 1));
    let mut edges = Vec::with_capacity(bins + 1);
    for j in 0..=bins {
        let numerator = u128::from(rows - 1) * j as u128;
        let lo = (numerator / bins as u128) as u64;
        let rem = numerator % bins as u128;
        ranks.extend([lo, lo + u64::from(rem != 0)]);
        edges.push(rem as f64 / bins as f64);
    }
    let selected = match keys {
        Keys::Memory(mut values) => {
            ensure!(values.len() as u64 == rows, "missing piecewise values");
            values.sort_unstable();
            ranks.into_iter().map(|k| values[k as usize]).collect()
        }
        Keys::Disk { file, bytes } => {
            ensure!(bytes / 4 == rows, "incomplete piecewise spill");
            select_spill(file, rows, ranks, progress)?
        }
    };
    for (edge, &[a, b]) in edges.iter_mut().zip(selected.as_chunks::<2>().0) {
        let (lo, hi) = (value(a), value(b));
        let t = *edge;
        *edge = if lo == hi { lo } else { (1. - t) * lo + t * hi };
    }
    edges.dedup();
    Ok(edges)
}

// Each rank is relative to its current prefix. Share a histogram among
// all ranks with that prefix, at most 2 * (64 + 1) histograms per pass.
fn select_spill(
    mut file: std::fs::File,
    rows: u64,
    mut ranks: Vec<u64>,
    mut progress: impl FnMut(u64) -> Result<()>,
) -> Result<Vec<u32>> {
    let mut prefixes = vec![0u32; ranks.len()];
    let mut mask = 0;
    let mut block = vec![[0u8; 4]; LIMIT];
    for shift in [24, 16, 8, 0] {
        let mut active = prefixes.clone();
        active.sort_unstable();
        active.dedup();
        let mut counts = vec![[0u64; 256]; active.len()];
        file.rewind()?;
        let mut remaining = rows;
        while remaining > 0 {
            let n = remaining.min(block.len() as u64) as usize;
            file.read_exact(block[..n].as_flattened_mut())?;
            for &bytes in &block[..n] {
                let k = u32::from_le_bytes(bytes);
                if let Ok(slot) = active.binary_search(&(k & mask)) {
                    counts[slot][((k >> shift) & 0xff) as usize] += 1;
                }
            }
            remaining -= n as u64;
            progress(n as u64)?;
        }
        for (prefix, rank) in prefixes.iter_mut().zip(&mut ranks) {
            let slot = active.binary_search(prefix).unwrap();
            let digit = order::bucket(&counts[slot], rank).context("missing piecewise rank")?;
            *prefix |= (digit as u32) << shift;
        }
        mask |= 0xffu32 << shift;
    }
    Ok(prefixes)
}

#[cfg(test)]
mod tests;
