//! Native regression control using the prepared split and Atlas request schedule.
mod common;

use anyhow::{Result, ensure};
use clap::Parser;
use common::{Args, Matrix, peak};
use serde_json::json;
use std::{fs::File, io::BufWriter, io::Write, time::Instant};
use tabrivet::matrix::{
    CsrMatrix, DenseMatrix,
    ridge::{Config, Ridge},
};

const BUDGET: usize = 1 << 20;

enum Features {
    Dense(DenseMatrix),
    Sparse(CsrMatrix),
}

fn prepare(m: Matrix) -> Result<Features> {
    if m.offsets.is_empty() {
        return Ok(Features::Dense(DenseMatrix::from_flat(m.width, m.x)?));
    }
    let pairs = m.columns.into_iter().map(|j| j as u32).zip(m.x).collect();
    Ok(Features::Sparse(CsrMatrix::from_csr_parts(
        m.width, m.offsets, pairs,
    )?))
}

fn fit(args: &Args) -> Result<()> {
    let x = prepare(args.matrix("fit")?)?;
    let y = args.labels("fit")?;
    let config = Config {
        alpha: if args.data.ends_with("movies") {
            10.
        } else {
            1.
        },
        tolerance: 1e-10,
        max_iterations: 4096,
    };
    let start = Instant::now();
    let fit = match x {
        Features::Dense(ref m) => config.fit(m, &y, BUDGET)?,
        Features::Sparse(ref m) => config.fit_sparse(m, &y, BUDGET)?,
    };
    let solver_s = start.elapsed().as_secs_f64();
    let mut out = BufWriter::new(File::create_new(&args.model)?);
    let parameters = (fit.model.coefficients(), fit.model.intercept());
    serde_json::to_writer(&mut out, &parameters)?;
    out.flush()?;
    println!(
        "{}",
        json!({"alpha":config.alpha, "solver_s":solver_s, "iterations":fit.iterations,
            "relative_residual":fit.relative_residual, "workspace":config.fit_bytes(args.width)?,
            "peak_rss_bytes":peak()})
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.classes == 0 && args.action != "encode",
        "regression only"
    );
    if args.action == "fit" {
        return fit(&args);
    }
    let start = Instant::now();
    let bytes = std::fs::read(&args.model)?;
    let (coefficients, intercept) = serde_json::from_slice(&bytes)?;
    let model = Ridge::from_parameters(coefficients, intercept)?;
    args.predict(start, prepare, |m| match m {
        Features::Dense(x) => model.predict(x, BUDGET),
        Features::Sparse(x) => model.predict_sparse(x, BUDGET),
    })
}
