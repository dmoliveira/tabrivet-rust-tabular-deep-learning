//! Exact order statistics. Nonnegative finite float64 scores have the same
//! order as their unsigned bits, so large inputs need only four radix scans.
use anyhow::{Context, Result, ensure};
use std::{
    fs::File,
    io::{BufWriter, Read, Seek, Write},
};

/// Zero-based index of ceil((n + 1) * coverage / 100). A rank of n + 1
/// has no finite empirical cutoff. See `proofs/Calibration.lean`.
pub(super) fn index(n: u64, coverage: u8) -> Option<u64> {
    if !(1..100).contains(&coverage) {
        return None;
    }
    let rank = ((u128::from(n) + 1) * u128::from(coverage)).div_ceil(100);
    (rank <= u128::from(n)).then(|| rank as u64 - 1)
}

const IN_MEMORY: usize = 1 << 20;

#[derive(Default)]
pub(super) struct Scores {
    values: Vec<f64>,
    spill: Option<BufWriter<File>>,
}

impl Scores {
    pub(super) fn push(&mut self, value: f64) -> Result<()> {
        ensure!(
            value.is_finite() && value >= 0.,
            "invalid calibration score"
        );
        let value = value.abs(); // canonicalize negative zero for radix order
        if self.values.len() == IN_MEMORY {
            let mut writer = BufWriter::with_capacity(128 << 10, tempfile::tempfile()?);
            for score in std::mem::take(&mut self.values) {
                writer.write_all(&score.to_le_bytes())?;
            }
            self.spill = Some(writer);
        }
        if let Some(writer) = &mut self.spill {
            writer.write_all(&value.to_le_bytes())?;
        } else {
            self.values.push(value);
        }
        Ok(())
    }

    pub(super) fn select(mut self, mut k: u64) -> Result<f64> {
        let Some(mut file) = self.spill else {
            ensure!(k < self.values.len() as u64, "missing calibration score");
            return Ok(*self
                .values
                .select_nth_unstable_by(k as usize, f64::total_cmp)
                .1);
        };
        file.flush()?;
        let file = file.get_mut();
        let bytes = file.metadata()?.len();
        ensure!(
            bytes.is_multiple_of(8) && k < bytes / 8,
            "incomplete calibration spill"
        );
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
            let digit = buckets
                .iter()
                .position(|&n| {
                    if k < n {
                        return true;
                    }
                    k -= n;
                    false
                })
                .context("missing calibration bucket")?;
            prefix |= (digit as u64) << shift;
            mask |= 0xffff_u64 << shift;
        }
        Ok(f64::from_bits(prefix))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spill_selects_exact_value_with_ties_and_short_last_block() -> Result<()> {
        let mut scores = Scores::default();
        // One more than the in-memory limit, plus an outlier at
        // either end. Adjacent values differ only in the lowest bits.
        for i in 0..=IN_MEMORY {
            scores.push(f64::from_bits(1_f64.to_bits() + (i % 2) as u64))?;
        }
        scores.push(-0.)?;
        scores.push(f64::MAX)?;
        assert_eq!(
            scores.select((IN_MEMORY / 2 + 2) as u64)?,
            f64::from_bits(1_f64.to_bits() + 1)
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_calibration_index_matches_rust() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Calibration.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(
            text.lines().count() == 105 * 99,
            "incomplete calibration fixture"
        );
        for line in text.lines() {
            let mut fields = line.split_ascii_whitespace();
            let n = fields.next().context("row count")?.parse()?;
            let coverage = fields.next().context("percentage")?.parse()?;
            let rank: u64 = fields.next().context("rank")?.parse()?;
            assert_eq!(index(n, coverage), rank.checked_sub(1));
        }
        Ok(())
    }
}
