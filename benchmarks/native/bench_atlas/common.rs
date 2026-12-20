//! Local, pre-encoded float32 inputs; the same request schedule in both workers.
use anyhow::{Result, ensure};
use serde_json::json;
use std::{
    fs::{self, File},
    hint::black_box,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(clap::Parser)]
pub struct Args {
    #[arg(value_parser = ["fit", "score", "serve", "encode"])]
    pub action: String,
    pub data: PathBuf,
    pub model: PathBuf,
    pub width: usize,
    pub classes: usize,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    #[arg(long)]
    pub output: Option<PathBuf>,
}

pub fn peak() -> Option<u64> {
    proc_memstat::snapshot().peak_rss.filter(|&n| n > 0)
}

fn words<T>(path: &Path, decode: fn([u8; 4]) -> T) -> Result<Vec<T>> {
    ensure!(path.metadata()?.len() <= 512 << 20, "oversized input");
    let bytes = fs::read(path)?;
    let (chunks, tail) = bytes.as_chunks::<4>();
    ensure!(tail.is_empty(), "truncated input");
    Ok(chunks.iter().copied().map(decode).collect())
}

pub struct Matrix {
    pub x: Vec<f32>,
    pub width: usize,
    pub columns: Vec<usize>,
    pub offsets: Vec<usize>,
}

impl Matrix {
    pub fn rows(&self) -> usize {
        if self.offsets.is_empty() {
            self.x.len() / self.width
        } else {
            self.offsets.len() - 1
        }
    }

    fn slice(&self, a: usize, b: usize) -> Self {
        if self.offsets.is_empty() {
            return Self {
                x: self.x[a * self.width..b * self.width].to_vec(),
                width: self.width,
                columns: vec![],
                offsets: vec![],
            };
        }
        let i = self.offsets[a];
        let j = self.offsets[b];
        Self {
            x: self.x[i..j].to_vec(),
            width: self.width,
            columns: self.columns[i..j].to_vec(),
            offsets: self.offsets[a..=b].iter().map(|v| v - i).collect(),
        }
    }
}

impl Args {
    pub fn labels(&self, part: &str) -> Result<Vec<f32>> {
        words(&self.data.join(format!("{part}.y")), f32::from_le_bytes)
    }

    pub fn matrix(&self, part: &str) -> Result<Matrix> {
        let root = self.data.join(part);
        let width = self.width;
        ensure!((1..=100_000).contains(&width) && matches!(self.classes, 0 | 2..=256));
        let x = words(&root.with_extension("f32"), f32::from_le_bytes)?;
        ensure!(x.iter().all(|x| x.is_finite()), "non-finite input");
        let (offsets, columns) = if root.with_extension("ptr").try_exists()? {
            let offsets: Vec<_> = words(&root.with_extension("ptr"), u32::from_le_bytes)?
                .into_iter()
                .map(|i| i as usize)
                .collect();
            let columns = words(&root.with_extension("col"), |b| {
                u32::from_le_bytes(b) as usize
            })?;
            ensure!(
                offsets.len() > 1
                    && offsets[0] == 0
                    && offsets.is_sorted()
                    && offsets.last() == Some(&x.len())
                    && columns.len() == x.len()
                    && columns.iter().all(|&i| i < width)
                    && offsets
                        .windows(2)
                        .all(|r| columns[r[0]..r[1]].is_sorted_by(|a, b| a < b)),
                "invalid CSR"
            );
            (offsets, columns)
        } else {
            ensure!(
                !x.is_empty() && x.len().is_multiple_of(width),
                "wrong dense width"
            );
            (vec![], vec![])
        };
        Ok(Matrix {
            x,
            width,
            columns,
            offsets,
        })
    }

    pub fn predict<T>(
        &self,
        start: Instant,
        prepare: impl Fn(Matrix) -> Result<T>,
        score: impl Fn(&T) -> Result<Vec<f64>>,
    ) -> Result<()> {
        let load_ns = start.elapsed().as_nanos();
        let width = self.classes.max(1);
        let path = self
            .output
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing output"))?;
        let mut out = BufWriter::new(File::create_new(path)?);
        let mut export = |values: &[f64], n| -> Result<()> {
            ensure!(values.len() == width * n && values.iter().all(|v| v.is_finite()));
            for v in values {
                out.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        };
        if self.action == "score" {
            let test = self.matrix("test")?;
            for a in (0..test.rows()).step_by(512) {
                let b = (a + 512).min(test.rows());
                export(&score(&prepare(test.slice(a, b))?)?, b - a)?;
            }
            out.flush()?;
            println!("{}", json!({"rows":test.rows()}));
            return Ok(());
        }
        ensure!(self.action == "serve", "expected serve or score");
        let probe = self.matrix("probe")?;
        ensure!(probe.rows() == 64);
        let single = (0..64)
            .map(|i| prepare(probe.slice(i, i + 1)))
            .collect::<Result<Vec<_>>>()?;
        let batch = prepare(probe)?;
        let start = Instant::now();
        let first = score(&single[0])?;
        let first_ns = start.elapsed().as_nanos();
        let measure = |inputs: &[T], calls: usize| -> Result<Vec<u64>> {
            for i in 0..64 {
                black_box(score(&inputs[i % inputs.len()])?);
            }
            let mut times = Vec::with_capacity(calls);
            for i in 0..calls {
                let input = &inputs[i % inputs.len()];
                let clock = Instant::now();
                let result = score(input)?;
                times.push(clock.elapsed().as_nanos() as u64);
                black_box(result);
            }
            Ok(times)
        };
        let one = measure(&single, 512)?;
        let many = measure(std::slice::from_ref(&batch), 128)?;
        export(&first, 1)?;
        for row in single {
            export(&score(&row)?, 1)?;
        }
        export(&score(&batch)?, 64)?;
        out.flush()?;
        println!(
            "{}",
            json!({"load_ns":load_ns, "first_ns":first_ns, "single":one,
                             "batch":many, "peak_rss_bytes":peak()})
        );
        Ok(())
    }
}
