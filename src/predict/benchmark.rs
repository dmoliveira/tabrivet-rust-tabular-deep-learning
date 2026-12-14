use super::{Predictor, order};
use crate::data;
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
    /// Temporary file bytes used for long calls, zero for in-memory runs.
    pub timing_spill_bytes: u64,
    /// Process-wide peak RAM, including model loading and timing buffers.
    #[serde(flatten)]
    pub memory: crate::ProcessMemory,
}

// One counter per nanosecond for common single-row calls. Larger times
// keep their original integer keys, including extreme scheduler pauses.
const FAST_NS: usize = 8192;

struct Timings<const LIMIT: usize = { order::IN_MEMORY }> {
    counts: Vec<u64>,
    tail: order::Buffer<LIMIT>,
    batches: usize,
}

impl<const LIMIT: usize> Timings<LIMIT> {
    fn new() -> Self {
        Self {
            counts: vec![0; FAST_NS],
            tail: order::Buffer::default(),
            batches: 0,
        }
    }

    fn record(&mut self, ns: u64) -> Result<()> {
        self.batches = self
            .batches
            .checked_add(1)
            .context("too many timed calls")?;
        if ns < FAST_NS as u64 {
            self.counts[ns as usize] += 1;
        } else {
            self.tail.push(ns)?;
        }
        Ok(())
    }
}

// Zero-based nearest rank. Unlike conformal calibration, this uses n,
// not n + 1. See proofs/Latency.lean for the bounds and tail offset.
fn index(n: u64, percent: u8) -> u64 {
    (u128::from(n) * u128::from(percent)).div_ceil(100) as u64 - 1
}

fn percentile(counts: &[u64], tail: &mut order::Keys, mut k: u64) -> Result<u64> {
    match order::bucket(counts, &mut k) {
        Some(ns) => Ok(ns as u64),
        None => tail.select(k),
    }
}

impl Predictor {
    /// Benchmark CSV throughput without writing predictions. The first batch
    /// is also used for a separate, untimed-for-throughput warm-up call.
    /// The input may be unlabeled. The final short batch counts as one call.
    /// Nearest-rank percentiles use every call at nanosecond resolution.
    /// If more than 1,048,576 calls take at least 8,192 ns each, their
    /// timings use a temporary file (8 bytes per such call).
    pub fn benchmark(&self, path: &Path, batch_size: usize, passes: usize) -> Result<Benchmark> {
        ensure!((1..=1000).contains(&passes), "passes must be 1..1000");
        let mut samples: Timings = Timings::new();
        let mut first = None;
        let mut rows = 0_u64;
        let wall = Instant::now();
        for _ in 0..passes {
            let read = data::batches(path, &self.profile, false, batch_size, |batch| {
                let score = || -> Result<()> {
                    let logits = self.net.logits(black_box(batch))?;
                    black_box(self.decode_batch(&logits));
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
        let Timings {
            counts,
            tail,
            batches,
        } = samples;
        let mut tail = tail.finish()?;
        let seconds = (wall.elapsed() - first).as_secs_f64();
        ensure!(seconds > 0., "run more passes for a measurable duration");
        let mut micros = |p| -> Result<f64> {
            let ns = percentile(&counts, &mut tail, index(batches as u64, p))?;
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
            timing_spill_bytes: tail.spill_bytes(),
            memory: crate::ProcessMemory::capture(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_percentiles_match_a_full_sort_in_memory_and_on_disk() -> Result<()> {
        let mut values = Vec::new();
        let mut memory: Timings = Timings::new();
        let mut spill = Timings::<32>::new();
        for i in 0..40_003_u64 {
            let ns = match i % 10 {
                0 => 0,
                1 => FAST_NS as u64 - 1,
                2 => FAST_NS as u64,
                3 => u64::MAX,
                4..=6 => i % 700,
                _ => i.wrapping_mul(0x9e37_79b9_7f4a_7c15),
            };
            values.push(ns);
            memory.record(ns)?;
            spill.record(ns)?;
        }
        values.sort_unstable();
        let slow = values.iter().filter(|&&v| v >= FAST_NS as u64).count() as u64;
        let mut ram = memory.tail.finish()?;
        let mut disk = spill.tail.finish()?;
        assert_eq!(ram.spill_bytes(), 0);
        assert_eq!(disk.spill_bytes(), 8 * slow);
        for p in [100, 1, 95, 50, 51, 99, 75] {
            let k = index(values.len() as u64, p);
            let expected = values[(values.len() * usize::from(p)).div_ceil(100) - 1];
            assert_eq!(percentile(&memory.counts, &mut ram, k)?, expected);
            assert_eq!(percentile(&spill.counts, &mut disk, k)?, expected);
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
