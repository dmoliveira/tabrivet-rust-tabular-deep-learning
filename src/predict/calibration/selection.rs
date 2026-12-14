//! Nonnegative finite float64 scores have the same order as their unsigned bits.
use crate::predict::order;
use anyhow::{Result, ensure};

/// Zero-based index of ceil((n + 1) * coverage / 100). A rank of n + 1
/// has no finite empirical cutoff. See `proofs/Calibration.lean`.
pub(super) fn index(n: u64, coverage: u8) -> Option<u64> {
    if !(1..100).contains(&coverage) {
        return None;
    }
    let rank = ((u128::from(n) + 1) * u128::from(coverage)).div_ceil(100);
    (rank <= u128::from(n)).then(|| rank as u64 - 1)
}

#[derive(Default)]
pub(super) struct Scores(order::Buffer);

impl Scores {
    pub(super) fn push(&mut self, value: f64) -> Result<()> {
        ensure!(
            value.is_finite() && value >= 0.,
            "invalid calibration score"
        );
        self.0.push(value.abs().to_bits()) // canonicalize negative zero
    }

    pub(super) fn select(self, k: u64) -> Result<f64> {
        Ok(f64::from_bits(self.0.finish()?.select(k)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;
    use order::IN_MEMORY;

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
