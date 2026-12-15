use anyhow::{Result, ensure};
use serde::Serialize;
use std::{
    fs,
    hint::black_box,
    io,
    path::PathBuf,
    time::{Duration, Instant},
};

#[derive(clap::Parser)]
pub struct Args {
    pub model: PathBuf,
    input: PathBuf,
    pub features: usize,
    rows: usize,
    pub classes: usize,
    pub batch: usize,
    warmup: usize,
    calls: usize,
}

#[derive(Serialize)]
struct Report {
    // Unix uses the supervisor's exit-time reading. Windows can read the
    // peak working set here, after the last prediction check.
    #[cfg(windows)]
    peak_rss_bytes: Option<u64>,
    load_ns: u64,
    first_ns: u64,
    wall_ns: u64,
    ns: Vec<u64>,
    predictions: Vec<f64>,
}

impl Args {
    pub fn input(&self) -> Result<Vec<f32>> {
        let Self {
            features,
            rows,
            classes,
            batch,
            warmup,
            calls,
            ..
        } = *self;
        // Wider one-hot inputs may use fewer rows; keep the original
        // 100,000-row × 256-column allocation ceiling including the tail.
        ensure!(
            (1..=4096).contains(&features)
                && (1..=100_000).contains(&rows)
                && matches!(classes, 0 | 2..=256)
                && (1..=1024).contains(&batch)
                && (rows + batch - 1) * features <= 101_023 * 256
                && warmup <= 10_000
                && (1..=1_000_000).contains(&calls),
            "invalid benchmark dimensions"
        );
        let bytes = fs::read(&self.input)?;
        ensure!(bytes.len() == 4 * rows * features, "incorrect input size");
        // Duplicate only the tail needed for requests crossing the validation boundary.
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .cycle()
            .take((rows + batch - 1) * features)
            .map(|v| f32::from_le_bytes(*v))
            .collect())
    }

    pub fn measure<T>(
        &self,
        load: Duration,
        score: impl Fn(usize) -> Result<T>,
        export: impl Fn(T, usize, &mut Vec<f64>) -> Result<()>,
    ) -> Result<()> {
        let Self {
            rows,
            classes,
            batch,
            warmup,
            calls,
            ..
        } = *self;
        let start = Instant::now();
        let first = score(0)?;
        let first_ns = start.elapsed().as_nanos() as u64;
        drop(black_box(first));
        for i in 0..warmup {
            black_box(score(i * batch % rows)?);
        }
        let mut ns = Vec::with_capacity(calls);
        let wall = Instant::now();
        for i in 0..calls {
            let offset = i * batch % rows;
            let start = Instant::now();
            let reply = score(offset)?;
            ns.push(start.elapsed().as_nanos() as u64);
            black_box(reply);
        }
        let wall_ns = wall.elapsed().as_nanos() as u64;
        let mut predictions = Vec::with_capacity(rows * (classes + 1));
        for start in (0..rows).step_by(batch) {
            export(score(start)?, batch.min(rows - start), &mut predictions)?;
        }
        serde_json::to_writer(
            io::stdout().lock(),
            &Report {
                #[cfg(windows)]
                peak_rss_bytes: proc_memstat::snapshot().peak_rss.filter(|&n| n > 0),
                load_ns: load.as_nanos() as u64,
                first_ns,
                wall_ns,
                ns,
                predictions,
            },
        )?;
        Ok(())
    }
}
