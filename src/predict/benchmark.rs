use super::Predictor;
use crate::{data, order};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{hint::black_box, path::Path, time::Instant};

/// One caller scoring a real CSV. Each latency covers a batch of encoded rows
/// through the network and prediction decoding. Throughput includes CSV input.
#[derive(Debug, Serialize)]
pub struct Benchmark {
    pub batch_size: usize,
    pub passes: usize,
    pub rows: u64,
    pub batches: usize,
    pub first_batch_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub seconds: f64,
    pub rows_per_second: f64,
    /// Temporary file bytes for out-of-window timings, zero for in-memory runs.
    pub timing_spill_bytes: u64,
    /// Process-wide peak RAM, including model loading and timing buffers.
    #[serde(flatten)]
    pub memory: crate::ProcessMemory,
}

// Center one counter per nanosecond on the typical call. A fixed window
// starting at zero would miss most multi-row batches. Short runs need no
// histogram at all.
const PILOT: usize = 2048;
const WINDOW_NS: usize = 8192;

#[derive(Default)]
struct Window {
    start: u64,
    below: u64,
    counts: Vec<u64>,
}

impl Window {
    fn select(&self, outside: &mut order::Keys, k: u64) -> Result<u64> {
        // Both tails share one store. All lower keys precede the histogram;
        // all upper keys follow the lower ones in the combined store.
        if k < self.below {
            return outside.select(k);
        }
        let mut offset = k - self.below;
        match order::bucket(&self.counts, &mut offset) {
            Some(i) => Ok(self.start + i as u64),
            None => outside.select(self.below + offset),
        }
    }
}

#[derive(Default)]
struct Timings<const LIMIT: usize = { order::IN_MEMORY }> {
    pilot: Vec<u64>,
    window: Window,
    outside: order::Buffer<LIMIT>,
    batches: usize,
}

impl<const LIMIT: usize> Timings<LIMIT> {
    fn record(&mut self, ns: u64) -> Result<()> {
        self.batches = self
            .batches
            .checked_add(1)
            .context("too many timed calls")?;
        if self.batches <= PILOT {
            self.pilot.push(ns);
            return Ok(());
        }
        if self.batches == PILOT + 1 {
            let mut pilot = std::mem::take(&mut self.pilot);
            let median = *pilot.select_nth_unstable((PILOT - 1) / 2).1;
            self.window.start = median.saturating_sub(WINDOW_NS as u64 / 2);
            self.window.counts = vec![0; WINDOW_NS];
            for value in pilot {
                self.insert(value)?;
            }
        }
        self.insert(ns)
    }

    fn insert(&mut self, ns: u64) -> Result<()> {
        let w = &mut self.window;
        if ns < w.start {
            w.below += 1;
        } else if ns - w.start < WINDOW_NS as u64 {
            w.counts[(ns - w.start) as usize] += 1;
            return Ok(());
        }
        self.outside.push(ns)
    }

    fn finish(self) -> Result<(Window, order::Keys)> {
        let keys = if self.batches <= PILOT {
            order::Keys::Memory(self.pilot)
        } else {
            self.outside.finish()?
        };
        Ok((self.window, keys))
    }
}

// Zero-based nearest rank. Unlike conformal calibration, this uses n,
// not n + 1. See proofs/Latency.lean for the bounds and tail offset.
fn index(n: u64, percent: u8) -> u64 {
    (u128::from(n) * u128::from(percent)).div_ceil(100) as u64 - 1
}

impl Predictor {
    /// Benchmark CSV throughput without writing predictions. The first batch
    /// is also used for a separate, untimed-for-throughput warm-up call.
    /// The input may be unlabeled. The final short batch counts as one call.
    /// Nearest-rank percentiles use every call at nanosecond resolution.
    /// If more than 1,048,576 calls fall outside the 8,192 ns histogram
    /// window, their timings use a temporary file (8 bytes per such call).
    pub fn benchmark(&self, path: &Path, batch_size: usize, passes: usize) -> Result<Benchmark> {
        self.benchmark_at(path, batch_size, passes, 1.)
    }

    pub(super) fn benchmark_at(
        &self,
        path: &Path,
        batch_size: usize,
        passes: usize,
        scale: f64,
    ) -> Result<Benchmark> {
        ensure!((1..=1000).contains(&passes), "passes must be 1..1000");
        let mut samples: Timings = Timings::default();
        let mut first = None;
        let mut rows = 0_u64;
        let wall = Instant::now();
        for _ in 0..passes {
            let read = data::batches(path, &self.profile, false, batch_size, |batch| {
                let score = || -> Result<()> {
                    let mut predictions = self.predict_encoded(black_box(batch), scale)?;
                    if self.profile.schema.task == crate::Task::Regression {
                        for (i, value) in predictions.iter_mut().enumerate() {
                            if let crate::Prediction::Regression { prediction } = value {
                                *prediction = self
                                    .profile
                                    .schema
                                    .restore_output(*prediction, batch.initial(i))?;
                            }
                        }
                    }
                    black_box(predictions);
                    Ok(())
                };
                if first.is_none() {
                    let start = Instant::now();
                    score()?;
                    first = Some(start.elapsed());
                }
                let start = Instant::now();
                score()?;
                samples.record(start.elapsed().as_nanos().try_into()?)
            })?;
            rows = rows.checked_add(read).context("too many benchmark rows")?;
        }
        let first = first.expect("nonempty CSV");
        let batches = samples.batches;
        let (window, mut outside) = samples.finish()?;
        let seconds = (wall.elapsed() - first).as_secs_f64();
        ensure!(seconds > 0., "run more passes for a measurable duration");
        let mut micros = |p| -> Result<f64> {
            let ns = window.select(&mut outside, index(batches as u64, p))?;
            Ok(ns as f64 / 1000.)
        };
        Ok(Benchmark {
            batch_size,
            passes,
            rows,
            batches,
            first_batch_us: first.as_secs_f64() * 1e6,
            p50_us: micros(50)?,
            p95_us: micros(95)?,
            p99_us: micros(99)?,
            seconds,
            rows_per_second: rows as f64 / seconds,
            timing_spill_bytes: outside.spill_bytes(),
            memory: crate::ProcessMemory::capture(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_percentiles_match_a_full_sort_in_memory_and_on_disk() -> Result<()> {
        for center in [0, 105_000_u64, u64::MAX] {
            let mut values = vec![center; PILOT];
            for i in 0..40_003_u64 {
                values.push(match i % 10 {
                    0 => 0,
                    1 => center.saturating_sub(4097),
                    2 => center.saturating_sub(4096),
                    3 => center.saturating_add(4095),
                    4 => center.saturating_add(4096),
                    5 => u64::MAX,
                    _ => i.wrapping_mul(0x9e37_79b9_7f4a_7c15),
                });
            }
            let mut memory: Timings = Timings::default();
            let mut spill = Timings::<32>::default();
            for &ns in &values {
                memory.record(ns)?;
                spill.record(ns)?;
            }
            let (w, mut ram) = memory.finish()?;
            let (s, mut disk) = spill.finish()?;
            values.sort_unstable();
            assert_eq!(ram.spill_bytes(), 0);
            assert!(disk.spill_bytes() > 8 * 16_384);
            for p in [100, 1, 95, 50, 51, 99, 75, 10, 20, 30, 40] {
                let k = index(values.len() as u64, p);
                let expected = values[(values.len() * usize::from(p)).div_ceil(100) - 1];
                assert_eq!(w.select(&mut ram, k)?, expected);
                assert_eq!(s.select(&mut disk, k)?, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn switching_to_counters_keeps_every_initial_call() -> Result<()> {
        for n in [1, PILOT, PILOT + 1] {
            let mut timings: Timings = Timings::default();
            for ns in (0..n).rev() {
                timings.record(ns as u64)?;
            }
            let (window, mut keys) = timings.finish()?;
            for k in 0..n as u64 {
                assert_eq!(window.select(&mut keys, k)?, k);
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires the pinned Lean toolchain"]
    fn lean_latency_rank_and_histogram_offsets_match_rust() -> Result<()> {
        let out = std::process::Command::new("lean")
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("proofs"))
            .args(["--run", "Latency.lean"])
            .output()?;
        ensure!(
            out.status.success(),
            "Lean failed\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout)?;
        ensure!(
            text.lines().count() == 5100,
            "expected 5,100 latency fixtures, got {}: {}",
            text.lines().count(),
            text.lines().take(12).collect::<Vec<_>>().join("\n")
        );
        for line in text.lines() {
            let fields = line
                .split_ascii_whitespace()
                .map(str::parse::<u64>)
                .collect::<Result<Vec<_>, _>>()?;
            let [n, p, expected, a, b, slot, rest] = fields[..] else {
                anyhow::bail!("bad latency fixture: {line}");
            };
            let mut k = index(n, p.try_into()?);
            assert_eq!(k, expected);
            let bucket = order::bucket(&[a, b], &mut k).unwrap_or(2);
            assert_eq!((bucket as u64, k), (slot, rest));
        }
        Ok(())
    }
}
