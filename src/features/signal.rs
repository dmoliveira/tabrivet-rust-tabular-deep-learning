//! Descriptive statistics for a single real-valued signal window.
use anyhow::{Result, ensure};

/// A summary of one nonempty window, in the original signal's units.
///
/// ```
/// use tabrivet::features::SignalStats;
/// let window = SignalStats::from_samples(&[2., 4., 4., 4., 5., 5., 7., 9.])?;
/// assert_eq!([window.mean, window.std, window.min, window.max], [5., 2., 2., 9.]);
/// # Ok::<(), anyhow::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalStats {
    /// Arithmetic mean.
    pub mean: f32,
    /// Population standard deviation (divisor `n`, not `n - 1`).
    pub std: f32,
    /// Smallest sample.
    pub min: f32,
    /// Largest sample.
    pub max: f32,
}

impl SignalStats {
    /// Summarize samples in one pass with constant space.
    ///
    /// Welford's recurrence accumulates the mean and squared deviations in
    /// `f64` before rounding the results to `f32`. A singleton has zero spread.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty window or any NaN or infinite sample.
    pub fn from_samples(samples: &[f32]) -> Result<Self> {
        ensure!(!samples.is_empty(), "empty signal window");
        let (mut min, mut max) = (samples[0], samples[0]);
        let (mut mean, mut m2) = (0.0_f64, 0.0_f64);
        for (i, &sample) in samples.iter().enumerate() {
            ensure!(sample.is_finite(), "nonfinite signal sample at index {i}");
            min = min.min(sample);
            max = max.max(sample);
            let x = f64::from(sample);
            let delta = x - mean;
            mean += delta / (i + 1) as f64;
            m2 += delta * (x - mean);
        }
        Ok(Self {
            mean: mean as f32,
            std: (m2 / samples.len() as f64).sqrt() as f32,
            min,
            max,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_survives_large_offsets_and_extreme_magnitudes() -> Result<()> {
        assert_eq!(SignalStats::from_samples(&[-3.])?.std, 0.);
        assert_eq!(
            SignalStats::from_samples(&[16_777_216., 16_777_218.])?.std,
            1.
        );
        let range = SignalStats::from_samples(&[-f32::MAX, f32::MAX])?;
        assert_eq!(range.mean, 0.);
        assert_eq!(range.std, f32::MAX);
        Ok(())
    }

    #[test]
    fn rejects_incomplete_signals() {
        assert!(SignalStats::from_samples(&[]).is_err());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(SignalStats::from_samples(&[0., bad, 1.]).is_err());
        }
    }
}
