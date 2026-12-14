//! Bounded storage for exact order statistics. Calibration scores and latency
//! samples use 64-bit keys; regression quartiles use compact 32-bit keys.
use anyhow::{Context, Result, ensure};
use std::{
    fs::File,
    io::{BufWriter, Read, Seek, Write},
};

pub(super) const IN_MEMORY: usize = 1 << 20;

/// Return the bucket containing the zero-based rank and update the rank
/// within that bucket. If it lies past the histogram, leave the tail offset.
pub(super) fn bucket(counts: &[u64], k: &mut u64) -> Option<usize> {
    counts.iter().position(|&n| {
        if *k < n {
            return true;
        }
        *k -= n;
        false
    })
}

pub(super) trait Key: Copy {
    fn write_le(self, dst: &mut BufWriter<File>) -> std::io::Result<()>;
}

impl Key for u64 {
    fn write_le(self, dst: &mut BufWriter<File>) -> std::io::Result<()> {
        dst.write_all(&self.to_le_bytes())
    }
}

impl Key for u32 {
    fn write_le(self, dst: &mut BufWriter<File>) -> std::io::Result<()> {
        dst.write_all(&self.to_le_bytes())
    }
}

#[derive(Default)]
pub(super) struct Buffer<const LIMIT: usize = IN_MEMORY, K = u64> {
    values: Vec<K>,
    spill: Option<BufWriter<File>>,
}

impl<const LIMIT: usize, K: Key> Buffer<LIMIT, K> {
    /// Reserve one contiguous buffer without initializing the unused pages.
    /// For known high-volume streams this avoids copying on geometric growth.
    pub(super) fn preallocated() -> Self {
        Self {
            values: Vec::with_capacity(LIMIT),
            spill: None,
        }
    }

    pub(super) fn push(&mut self, key: K) -> Result<()> {
        self.push_tracking_spill(key, |_| {})
    }

    /// Visit exactly the keys written to disk, including the buffered prefix.
    pub(super) fn push_tracking_spill(&mut self, key: K, mut record: impl FnMut(K)) -> Result<()> {
        if self.values.len() == LIMIT && self.spill.is_none() {
            let mut writer = BufWriter::with_capacity(128 << 10, tempfile::tempfile()?);
            for value in std::mem::take(&mut self.values) {
                value.write_le(&mut writer)?;
                record(value);
            }
            self.spill = Some(writer);
        }
        if let Some(writer) = &mut self.spill {
            key.write_le(writer)?;
            record(key);
        } else {
            self.values.push(key);
        }
        Ok(())
    }

    // Close the write side before selecting any rank. This also reports
    // buffered I/O errors when all requested percentiles fall in the histogram.
    pub(super) fn finish(self) -> Result<Keys<K>> {
        let Some(writer) = self.spill else {
            return Ok(Keys::Memory(self.values));
        };
        let file = writer.into_inner().map_err(|e| e.into_error())?;
        let bytes = file.metadata()?.len();
        ensure!(
            bytes.is_multiple_of(size_of::<K>() as u64),
            "incomplete order-statistic spill"
        );
        Ok(Keys::Disk { file, bytes })
    }
}

pub(super) enum Keys<K = u64> {
    Memory(Vec<K>),
    Disk { file: File, bytes: u64 },
}

impl<K> Keys<K> {
    pub(super) fn spill_bytes(&self) -> u64 {
        match self {
            Self::Memory(_) => 0,
            Self::Disk { bytes, .. } => *bytes,
        }
    }
}

impl Keys<u64> {
    /// Zero-based rank. Selecting one rank leaves every key available for
    /// later queries, including ties and queries in a different order.
    pub(super) fn select(&mut self, mut k: u64) -> Result<u64> {
        let (file, bytes) = match self {
            Self::Memory(values) => {
                ensure!(k < values.len() as u64, "missing order statistic");
                return Ok(*values.select_nth_unstable(k as usize).1);
            }
            Self::Disk { file, bytes } => (file, *bytes),
        };
        ensure!(k < bytes / 8, "missing order statistic");
        let mut block = vec![[0_u8; 8]; 16 * 1024];
        let mut buckets = vec![0_u64; 65536];
        let (mut prefix, mut mask) = (0_u64, 0_u64);
        for shift in [48, 32, 16, 0] {
            file.rewind()?;
            buckets.fill(0);
            let mut remaining = bytes / 8;
            while remaining > 0 {
                let n = remaining.min(block.len() as u64) as usize;
                file.read_exact(block[..n].as_flattened_mut())?;
                for &value in &block[..n] {
                    let bits = u64::from_le_bytes(value);
                    if bits & mask == prefix {
                        buckets[((bits >> shift) & 0xffff) as usize] += 1;
                    }
                }
                remaining -= n as u64;
            }
            let digit = bucket(&buckets, &mut k).context("missing order-statistic bucket")?;
            prefix |= (digit as u64) << shift;
            mask |= 0xffff_u64 << shift;
        }
        Ok(prefix)
    }
}
