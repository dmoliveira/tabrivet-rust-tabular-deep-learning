//! Exact training order statistics from one CSV scan.
use super::Scale;
use crate::order::{self, Buffer, Keys};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::io::{Read, Seek};

/// Training target percentiles used by [`crate::TargetScaling::Robust`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TargetQuartiles {
    pub q1: f64,
    pub median: f64,
    pub q3: f64,
    /// Temporary storage used for exact ranks, zero for in-memory fits.
    pub spill_bytes: u64,
}

impl TargetQuartiles {
    /// The fitted center and divisor, in the target's original units.
    pub fn scale(self) -> Scale {
        // Q(.75) − Q(.25) for a standard normal distribution.
        const NORMAL_IQR: f64 = 1.3489795003921634;
        let iqr = self.q3 - self.q1;
        Scale {
            mean: self.median,
            std: if iqr == 0. { 1. } else { iqr / NORMAL_IQR },
        }
    }
}

const RADIX: usize = 1 << 16;
const SIGN: u32 = 1 << 31;

// For finite float32 labels, flip the sign bit on positives and reverse
// negative magnitudes. Then unsigned integer order is numeric order.
pub(super) fn key(y: f32) -> u32 {
    let bits = if y == 0. { 0 } else { y.to_bits() };
    if bits & SIGN == 0 { bits ^ SIGN } else { !bits }
}

pub(super) fn value(k: u32) -> f64 {
    f64::from(f32::from_bits(if k & SIGN == 0 { !k } else { k ^ SIGN }))
}

// Type 7, zero-based indices. Keep the fractional part in quarters so the
// position stays exact even above 2^53 rows. See proofs/Quartiles.lean.
fn position(rows: u64, quarter: u8) -> (u64, u64, u8) {
    let numerator = u128::from(rows - 1) * u128::from(quarter);
    let lo = (numerator / 4) as u64;
    let rem = (numerator % 4) as u8;
    (lo, lo + u64::from(rem > 0), rem)
}

pub(super) struct Labels<const LIMIT: usize = { order::IN_MEMORY }> {
    keys: Buffer<LIMIT, u32>,
    high: Option<Vec<u64>>,
    min: f32,
    max: f32,
}

impl<const LIMIT: usize> Labels<LIMIT> {
    pub(super) fn new() -> Self {
        Self {
            keys: Buffer::preallocated(),
            high: None,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
        }
    }

    pub(super) fn push(&mut self, y: f32) -> Result<()> {
        self.min = self.min.min(y);
        self.max = self.max.max(y);
        // Small fits need no histogram. Count the upper bits while writing
        // the spill, so the selector never needs a second pass over it.
        self.keys.push_tracking_spill(key(y), |k| {
            let counts = self.high.get_or_insert_with(|| vec![0; RADIX]);
            counts[(k >> 16) as usize] += 1;
        })
    }

    // Return zero-based order statistics in the caller's order.
    fn select<const N: usize>(
        self,
        rows: u64,
        ranks: [u64; N],
        progress: impl FnMut(u64) -> Result<()>,
    ) -> Result<([u32; N], u64)> {
        ensure!(ranks.iter().all(|&k| k < rows), "invalid target ranks");
        let keys = self.keys.finish()?;
        let spill_bytes = keys.spill_bytes();
        let selected = match keys {
            Keys::Memory(mut values) => {
                ensure!(values.len() as u64 == rows, "missing target labels");
                // For two labels all three interpolation pairs request [0, 1].
                // Partition in increasing order, then gather in the original order.
                let mut sorted = ranks;
                sorted.sort_unstable();
                let mut start = 0;
                for k in sorted {
                    let k = k as usize;
                    if k >= start {
                        values[start..].select_nth_unstable(k - start);
                        start = k + 1;
                    }
                }
                ranks.map(|k| values[k as usize])
            }
            Keys::Disk { file, bytes } => {
                ensure!(bytes / 4 == rows, "incomplete target spill");
                let high = self.high.context("missing target histogram")?;
                select_spill(file, rows, ranks, high, progress)?
            }
        };
        Ok((selected, spill_bytes))
    }

    pub(super) fn nearest(self, rows: u64, q: f64) -> Result<(f64, u64)> {
        ensure!(rows > 0 && q > 0. && q < 1., "invalid training quantile");
        // Use the shortest round-tripping decimal. For example, ceil(100 ×
        // 0.07) must be 7 even though the binary product rounds above 7.
        // A finite f64 has at most 17 significant decimal digits; multiplying
        // those by a u64 fits u128. With >38 places the rank is always one.
        let decimal = q.to_string();
        let digits = decimal.strip_prefix("0.").context("invalid probability")?;
        let rank = if digits.len() > 38 {
            1
        } else {
            let numerator = digits.parse::<u128>()? * u128::from(rows);
            numerator.div_ceil(10u128.pow(digits.len() as u32)) as u64
        };
        let ([k], bytes) = self.select(rows, [rank - 1], |_| Ok(()))?;
        Ok((value(k), bytes))
    }

    pub(super) fn finish(
        self,
        rows: u64,
        progress: impl FnMut(u64) -> Result<()>,
    ) -> Result<TargetQuartiles> {
        ensure!(rows > 0, "empty training data");
        let extremes = [self.min, self.max];
        let p = [1, 2, 3].map(|q| position(rows, q));
        let ranks: [u64; 6] =
            std::array::from_fn(|i| if i % 2 == 0 { p[i / 2].0 } else { p[i / 2].1 });
        let (selected, spill_bytes) = self.select(rows, ranks, progress)?;
        let [q1, median, q3] = std::array::from_fn(|i| {
            let t = f64::from(p[i].2) / 4.;
            (1. - t) * value(selected[2 * i]) + t * value(selected[2 * i + 1])
        });
        let quartiles = TargetQuartiles {
            q1,
            median,
            q3,
            spill_bytes,
        };
        let scale = quartiles.scale();
        ensure!(
            extremes.iter().all(|&x| scale.normalize(x).is_finite()),
            "target overflow with robust normalization"
        );
        Ok(quartiles)
    }
}

// The CSV pass already counted high halves. Only the buckets containing a
// requested rank need low-half counts. Resolve all ranks in one file read.
fn select_spill<const N: usize>(
    mut file: std::fs::File,
    rows: u64,
    mut ranks: [u64; N],
    mut high: Vec<u64>,
    mut progress: impl FnMut(u64) -> Result<()>,
) -> Result<[u32; N]> {
    let mut prefixes = [0; N];
    for (prefix, k) in prefixes.iter_mut().zip(&mut ranks) {
        *prefix = order::bucket(&high, k).context("missing target prefix")?;
    }
    // Reuse the histogram for a prefix → low histogram lookup, 0 = skip.
    high.fill(0);
    let mut low = Vec::new();
    for prefix in prefixes {
        if high[prefix] == 0 {
            low.push(vec![0u64; RADIX]);
            high[prefix] = low.len() as u64;
        }
    }
    file.rewind()?;
    let mut block = vec![[0u8; 4]; 32 * 1024];
    let mut read = 0;
    while read < rows {
        let n = (rows - read).min(block.len() as u64) as usize;
        file.read_exact(block[..n].as_flattened_mut())?;
        for &bytes in &block[..n] {
            let k = u32::from_le_bytes(bytes);
            let slot = high[(k >> 16) as usize] as usize;
            if slot > 0 {
                low[slot - 1][k as u16 as usize] += 1;
            }
        }
        read += n as u64;
        progress(read)?;
    }
    let mut out = [0; N];
    for ((dest, prefix), k) in out.iter_mut().zip(prefixes).zip(&mut ranks) {
        let counts = &low[high[prefix] as usize - 1];
        let suffix = order::bucket(counts, k).context("missing target suffix")?;
        *dest = (prefix as u32) << 16 | suffix as u32;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn fit<const LIMIT: usize>(ys: &[f32]) -> Result<TargetQuartiles> {
        let mut labels = Labels::<LIMIT>::new();
        for &y in ys {
            labels.push(y)?;
        }
        labels.finish(ys.len() as u64, |_| Ok(()))
    }

    fn check(ys: &mut [f32]) -> Result<()> {
        let memory = fit::<{ order::IN_MEMORY }>(ys)?;
        let mut spill = fit::<0>(ys)?;
        assert_eq!(spill.spill_bytes, ys.len() as u64 * 4);
        spill.spill_bytes = 0;
        assert_eq!(memory, spill);
        ys.sort_by(f32::total_cmp);
        let expected = [0.25, 0.5, 0.75].map(|p| {
            let index = p * (ys.len() - 1) as f64;
            let a = f64::from(ys[index.floor() as usize]);
            let b = f64::from(ys[index.ceil() as usize]);
            a + index.fract() * (b - a)
        });
        assert_eq!([memory.q1, memory.median, memory.q3], expected);
        Ok(())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        #[test]
        fn exact_signed_quartiles_match_a_full_sort(xs in prop::collection::vec(-1_000_000i32..=1_000_000, 1..250)) {
            let mut ys: Vec<_> = xs.into_iter().map(|x| x as f32 / 8.).collect();
            check(&mut ys).unwrap();
        }
    }

    #[test]
    fn two_labels_share_both_endpoints_of_every_quartile() -> Result<()> {
        check(&mut [10., -2.])?;
        check(&mut [0., 0.])
    }

    #[test]
    fn nearest_rank_preserves_decimal_boundaries_on_disk_and_in_memory() -> Result<()> {
        for (q, expected) in [
            (0.07, 7.),
            (0.07001, 8.),
            (f64::MIN_POSITIVE, 1.),
            (0.999, 100.),
        ] {
            let mut memory = Labels::<100>::new();
            let mut spill = Labels::<5>::new();
            for i in (1..=100).rev() {
                memory.push(i as f32)?;
                spill.push(i as f32)?;
            }
            assert_eq!(memory.nearest(100, q)?, (expected, 0));
            assert_eq!(spill.nearest(100, q)?, (expected, 400));
        }
        Ok(())
    }

    #[test]
    fn spill_counts_the_entire_prefix_once_at_the_boundary() -> Result<()> {
        let mut labels = Labels::<4>::new();
        for y in [-500., -1., 50., 10.] {
            labels.push(y)?;
        }
        assert!(labels.high.is_none());
        labels.push(9.)?;
        labels.push(8.)?;
        let actual = labels.finish(6, |_| Ok(()))?;
        assert_eq!(actual.spill_bytes, 24);
        assert_eq!([actual.q1, actual.median, actual.q3], [1.25, 8.5, 9.75]);
        Ok(())
    }

    #[test]
    fn spilled_ranks_can_share_prefixes_and_straddle_read_blocks() -> Result<()> {
        check(&mut [-0.])?;
        check(&mut [f32::MAX, 0., -0., -f32::MAX])?;
        check(&mut [5., 5., 5., 5., 5.])?;
        let mut values = (0..65539)
            .map(|i| f32::from_bits((-2_f32).to_bits() + i % 127))
            .collect::<Vec<_>>();
        check(&mut values)?;
        let mut interrupted = Labels::<1>::new();
        for value in values {
            interrupted.push(value)?;
        }
        let err = interrupted
            .finish(65539, |_| anyhow::bail!("interrupted"))
            .unwrap_err();
        assert_eq!(err.to_string(), "interrupted");
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_quartile_indices_and_weights_match_rust() -> Result<()> {
        let result = std::process::Command::new("lean")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Quartiles.lean"])
            .output()?;
        ensure!(
            result.status.success(),
            "Lean failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let text = std::str::from_utf8(&result.stdout)?;
        let mut lines = text.lines();
        for n in (1..=257).chain([1 << 20, (1 << 20) + 1, u64::from(u32::MAX), u64::MAX]) {
            for p in 1..=3 {
                let (lo, hi, rem) = position(n, p);
                assert_eq!(
                    lines.next().context("missing quartile")?,
                    format!("{n} {p} {lo} {hi} {rem}")
                );
            }
        }
        ensure!(lines.next().is_none(), "extra quartile");
        Ok(())
    }
}
