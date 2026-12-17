//! Copy this single file into examples/ at both frozen revisions. See
//! benchmarks/shared-speed-protocol.md. No allocation instrumentation.
#[path = "../benchmarks/native/shared/answers.rs"]
mod answers;
#[path = "../benchmarks/native/call_clock.rs"]
mod clock;
#[path = "../benchmarks/native/shared/inputs.rs"]
mod inputs;

use answers::Expected;
use anyhow::{Result, ensure};
use clap::{Parser, ValueEnum};
use inputs::{Data, Request, digest};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs::File, hint::black_box, io::Read, path::PathBuf, time::Instant};
use tabrivet::{Row, matrix::DenseMatrix};

#[derive(Clone, Copy, ValueEnum)]
enum Route {
    Row,
    Rows,
    Dense,
    Csr,
}

#[derive(Clone, Copy, ValueEnum)]
enum Output {
    Raw,
    Scaled,
}

#[derive(Parser)]
struct Args {
    /// One dataset directory under shared-fixtures/42.
    dir: PathBuf,
    route: Route,
    /// One row or up to 32.
    batch: usize,
    /// Zero for full predictions, 1 for Spambase or 3 for Digits shortlists.
    k: usize,
    output: Output,
    /// 64 with one row, 128 with up to 32 rows.
    passes: usize,
    /// Return just the verified identities, without a timing loop.
    #[arg(long, conflicts_with = "histogram")]
    verify: bool,
    /// Time every call individually in a separate process.
    #[arg(long)]
    histogram: bool,
}

impl Args {
    fn requests<'a>(&self, data: &Data, rows: &'a [Row<'a>]) -> Result<Vec<Request<'a>>> {
        ensure!(
            matches!((self.batch, self.passes), (1, 64) | (32, 128))
                && (!matches!(self.route, Route::Row) || self.batch == 1)
                && (self.k == 0 || self.k == data.k && !matches!(self.route, Route::Dense)),
            "unexpected batch, route, pass count or shortlist for {}",
            data.name
        );
        rows.chunks(self.batch)
            .map(|r| {
                Ok(match self.route {
                    Route::Row => Request::Row(r[0]),
                    Route::Rows => Request::Rows(r),
                    Route::Dense => Request::Dense(data.model.transform_batch(r)?),
                    Route::Csr => Request::Csr(data.model.transform_sparse(r, 1 << 20)?),
                })
            })
            .collect()
    }
}

fn fitted(input: &DenseMatrix, requests: &[Request<'_>], batch: usize) -> Result<String> {
    let mut hash = Sha256::new();
    for (i, row) in input.rows().enumerate() {
        let j = i % batch;
        match &requests[i / batch] {
            Request::Dense(x) => ensure!(x.row(j)? == row, "different dense input"),
            Request::Csr(x) => {
                let expected = row
                    .iter()
                    .enumerate()
                    .filter(|&(_, v)| *v != 0.)
                    .map(|(col, v)| (col as u32, *v));
                ensure!(
                    x.shape().1 == row.len() && x.row(j)?.iter().copied().eq(expected),
                    "different CSR input"
                );
            }
            Request::Row(_) | Request::Rows(_) => {}
        }
        for &v in row {
            hash.update(if v == 0. { 0_f32 } else { v }.to_le_bytes());
        }
    }
    Ok(hex::encode(hash.finalize()))
}

// Avoid retaining a second copy of the binary in the process peak.
fn executable() -> Result<String> {
    let mut file = File::open(env::current_exe()?)?;
    let mut buffer = [0; 16384];
    let mut hash = Sha256::new();
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            return Ok(hex::encode(hash.finalize()));
        }
        hash.update(&buffer[..n]);
    }
}

fn run(args: Args) -> Result<Value> {
    ensure!(
        usize::BITS == 64 && !cfg!(feature = "train") && !cfg!(debug_assertions),
        "use a 64-bit --release --no-default-features build"
    );
    ensure!(
        env::var("RAYON_NUM_THREADS").as_deref() == Ok("1"),
        "set RAYON_NUM_THREADS=1"
    );
    let start = (!args.verify).then(Instant::now);
    let data = Data::open(&args.dir, false)?;
    let rows = data.rows();
    let model = &data.model;
    let view = match args.output {
        Output::Raw => None,
        Output::Scaled => {
            let Some(t) = &data.temperature else {
                anyhow::bail!("regression has no temperature")
            };
            Some(model.temperature_scaled(t)?)
        }
    };
    let requests = args.requests(&data, &rows)?;
    let load_ns = start.map(clock::ns);
    let score = |r: &Request<'_>| black_box(r).score(model, view.as_ref(), args.k);
    let start = (!args.verify).then(Instant::now);
    let first = black_box(score(&requests[0])?);
    let first_ns = start.map(clock::ns);
    let (matrix, csv) = {
        let matrix = fitted(&model.transform_batch(&rows)?, &requests, args.batch)?;
        let raw = model.predict_mixed_batch(&rows)?;
        let scaled = view.as_ref().map(|s| s.predict_batch(&rows)).transpose()?;
        let expected = Expected::new(&raw, scaled.as_deref().unwrap_or(&raw), args.k)?;
        expected.check(&first, 0, args.batch)?;
        drop(first);
        for (i, request) in requests.iter().enumerate() {
            let offset = i * args.batch;
            expected.check(
                &score(request)?,
                offset,
                args.batch.min(rows.len() - offset),
            )?;
        }
        data.check_output(view.is_some(), args.k, &expected.csv_sha256)?;
        (matrix, expected.csv_sha256)
    };
    let output = json!({
        "worker_sha256":executable()?,
        "source_sha256":digest(include_bytes!("shared_calls.rs")),
        "input":data.identity, "fitted_sha256":matrix, "csv_sha256":csv,
        "route":args.route.to_possible_value().unwrap().get_name(),
        "batch":args.batch, "scaled":view.is_some(), "k":args.k,
        "calls_per_pass":requests.len(), "passes":args.passes,
    });
    if args.verify {
        return Ok(output);
    }
    let mut times = clock::measure(&requests, args.passes, args.histogram, |request| {
        drop(black_box(score(request)?));
        Ok(())
    })?;
    times["output"] = output;
    times["load_ns"] = json!(load_ns);
    times["first_ns"] = json!(first_ns);
    times["setup_ns"] = Value::Null;
    times["buffer_bytes"] = Value::Null;
    Ok(times)
}

fn main() -> Result<()> {
    println!("{}", run(Args::parse())?);
    Ok(())
}
