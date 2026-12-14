use super::Predictor;
use crate::data;
use anyhow::{Result, ensure};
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
    /// Process-wide peak RAM, including model loading and timing buffers.
    #[serde(flatten)]
    pub memory: crate::ProcessMemory,
}

impl Predictor {
    /// Benchmark CSV throughput without writing predictions. The first batch
    /// is also used for a separate, untimed-for-throughput warm-up call.
    /// The input may be unlabeled. The final short batch counts as one call.
    pub fn benchmark(&self, path: &Path, batch_size: usize, passes: usize) -> Result<Benchmark> {
        ensure!((1..=1000).contains(&passes), "passes must be 1..1000");
        let mut samples = Vec::<u64>::new();
        let mut first = None;
        let mut rows = 0;
        let wall = Instant::now();
        for _ in 0..passes {
            rows += data::batches(path, &self.profile, false, batch_size, |batch| {
                ensure!(
                    samples.len() < 1_000_000,
                    "benchmark exceeds one million calls; increase batch size or reduce passes"
                );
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
                samples.push(start.elapsed().as_nanos().try_into()?);
                Ok(())
            })?;
        }
        let first = first.expect("nonempty CSV");
        let seconds = (wall.elapsed() - first).as_secs_f64();
        ensure!(seconds > 0., "run more passes for a measurable duration");
        samples.sort_unstable();
        let batches = samples.len();
        let percentile = |p: usize| samples[(batches * p).div_ceil(100) - 1] as f64 / 1000.;
        Ok(Benchmark {
            batch_size,
            passes,
            rows,
            batches,
            first_batch_us: first.as_secs_f64() * 1e6,
            p50_us: percentile(50),
            p95_us: percentile(95),
            p99_us: percentile(99),
            seconds,
            rows_per_second: rows as f64 / seconds,
            memory: crate::ProcessMemory::capture(),
        })
    }
}
