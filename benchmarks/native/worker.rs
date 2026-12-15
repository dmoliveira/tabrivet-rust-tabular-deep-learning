use anyhow::{Result, ensure};
use serde::Serialize;
use std::{
    fs,
    hint::black_box,
    io,
    path::{Path, PathBuf},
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
    /// Whole-query requests. `rows` counts queries, not individual candidates.
    #[arg(long)]
    pub groups: Option<PathBuf>,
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
            self.groups.is_none()
                && (1..=4096).contains(&features)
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

    /// Preload exactly the same complete queries for both engines. The tree
    /// worker still constructs a new DMatrix inside every timed call.
    pub fn queries<T>(&self, make: impl Fn(Vec<f32>) -> Result<T>) -> Result<Vec<T>> {
        let Some(path) = &self.groups else {
            anyhow::bail!("missing group sizes")
        };
        let counts = groups(path)?;
        ensure!(
            self.rows == counts.len()
                && self.rows <= 128
                && self.batch == 1
                && self.classes == 0
                && self.warmup == 256
                && self.calls == 4096
                && (1..=4096).contains(&self.features)
        );
        let n = counts.iter().map(|&n| u64::from(n)).sum::<u64>() * self.features as u64;
        ensure!(n <= 1 << 24 && self.input.metadata()?.len() == n * 4);
        let bytes = fs::read(&self.input)?;
        ensure!(bytes.len() as u64 == n * 4);
        let mut words = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes);
        counts
            .into_iter()
            .map(|size| {
                let x = words.by_ref().take(self.features * size as usize).collect();
                make(x)
            })
            .collect()
    }

    pub fn rank(&self, load: Duration, score: impl Fn(usize) -> Result<Vec<f32>>) -> Result<()> {
        self.measure(
            load,
            |i| {
                let scores = score(i)?;
                let top = first_ten(&scores)?;
                Ok((scores, top))
            },
            |(scores, top), _, out| {
                // Outside the timer, return both every score and the actual
                // selected indices for comparison with the full CSV export.
                out.extend(scores.into_iter().map(f64::from));
                out.extend(top.into_iter().map(|i| i as f64));
                Ok(())
            },
        )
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

pub fn groups(path: &Path) -> Result<Vec<u32>> {
    let bytes = fs::read(path)?;
    let (words, rest) = bytes.as_chunks::<4>();
    ensure!(rest.is_empty() && !words.is_empty(), "invalid groups file");
    let sizes: Vec<_> = words.iter().copied().map(u32::from_le_bytes).collect();
    ensure!(sizes.iter().all(|&s| (1..=65536).contains(&s)));
    Ok(sizes)
}

// Same selection work in both request timers. Insert after exact ties,
// including +0/-0. Avoid sorting the tail of a long candidate list.
pub fn first_ten(scores: &[f32]) -> Result<Vec<usize>> {
    ensure!(!scores.is_empty());
    let mut top = Vec::<usize>::with_capacity(10);
    for (i, &score) in scores.iter().enumerate() {
        ensure!(score.is_finite(), "non-finite ranking score");
        if top.len() == 10 {
            if score <= scores[top[9]] {
                continue;
            }
            top.pop();
        }
        let j = top.partition_point(|&k| scores[k] >= score);
        top.insert(j, i);
    }
    Ok(top)
}
