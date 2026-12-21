//! Native ridge control using the prepared split and Atlas request schedule.
mod common;

use anyhow::{Result, ensure};
use clap::Parser;
use common::{Args, Matrix, peak};
use serde_json::json;
use std::{fs::File, io::BufWriter, io::Write, time::Instant};
use tabrivet::matrix::{
    CsrMatrix, DenseMatrix,
    ridge::{Config, Ridge, RidgeClassifier},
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
    if args.classes != 0 {
        let mut labels = Vec::with_capacity(y.len());
        for v in y {
            ensure!(v >= 0. && v < args.classes as f32 && v.fract() == 0.);
            labels.push(v as usize);
        }
        let start = Instant::now();
        let fit = match &x {
            Features::Dense(m) => config.fit_classifier(m, &labels, args.classes, BUDGET)?,
            Features::Sparse(m) => {
                config.fit_classifier_sparse(m, &labels, args.classes, BUDGET)?
            }
        };
        let solver_s = start.elapsed().as_secs_f64();
        let mut out = BufWriter::new(File::create_new(&args.model)?);
        let parameters: Vec<_> = fit
            .model
            .models()
            .iter()
            .map(|r| (r.coefficients(), r.intercept()))
            .collect();
        serde_json::to_writer(&mut out, &parameters)?;
        out.flush()?;
        println!(
            "{}",
            json!({"alpha":config.alpha, "solver_s":solver_s, "iterations":fit.iterations,
                "relative_residuals":fit.relative_residuals,
                "workspace":config.classifier_bytes(args.width, args.classes)?,
                "peak_rss_bytes":peak()})
        );
        return Ok(());
    }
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
    ensure!(args.action != "encode", "expected pre-encoded rows");
    if args.action == "fit" {
        return fit(&args);
    }
    let start = Instant::now();
    let bytes = std::fs::read(&args.model)?;
    if args.classes != 0 {
        let saved: Vec<(Vec<f64>, f64)> = serde_json::from_slice(&bytes)?;
        let models = saved
            .into_iter()
            .map(|(w, b)| Ridge::from_parameters(w, b))
            .collect::<Result<_>>()?;
        let model = RidgeClassifier::from_models(models)?;
        ensure!(model.classes() == args.classes, "class count");
        return args.predict(start, prepare, |m| match m {
            Features::Dense(x) => model.decision_function(x, BUDGET),
            Features::Sparse(x) => model.decision_function_sparse(x, BUDGET),
        });
    }
    let (coefficients, intercept) = serde_json::from_slice(&bytes)?;
    let model = Ridge::from_parameters(coefficients, intercept)?;
    args.predict(start, prepare, |m| match m {
        Features::Dense(x) => model.predict(x, BUDGET),
        Features::Sparse(x) => model.predict_sparse(x, BUDGET),
    })
}
