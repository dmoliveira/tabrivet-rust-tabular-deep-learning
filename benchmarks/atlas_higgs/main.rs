//! Private pipe: native float32 [label, inputs...] in; p(1) then JSON out.
mod csv_block;

use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::io::{self, Read, Write};
use std::time::Instant;
use tabrivet::matrix::{
    CsrMatrix, DenseMatrix,
    classifier::{Architecture, Classifier, Config, Fit},
};

const WIDTH: usize = 28;
const HOLDOUT: usize = 500_000;

fn row(input: &mut impl Read) -> Result<(usize, [f32; WIDTH])> {
    let mut bytes = [0; (WIDTH + 1) * 4];
    input.read_exact(&mut bytes)?;
    let values = bytes.as_chunks::<4>().0;
    let y = f32::from_ne_bytes(values[0]);
    ensure!(y == 0. || y == 1., "bad label");
    let x = std::array::from_fn(|i| f32::from_ne_bytes(values[i + 1]));
    ensure!(x.iter().all(|v| v.abs() <= 8.), "bad feature");
    Ok((y as usize, x))
}

fn sparse(input: &mut impl Read, n: usize) -> Result<(CsrMatrix, Vec<usize>)> {
    let mut labels = Vec::with_capacity(n);
    let mut offsets = Vec::with_capacity(n + 1);
    let mut entries = Vec::with_capacity(n * WIDTH);
    offsets.push(0);
    for _ in 0..n {
        let (y, x) = row(input)?;
        labels.push(y);
        for (j, v) in x.into_iter().enumerate() {
            if v != 0. {
                entries.push((j as u32, v));
            }
        }
        offsets.push(entries.len());
    }
    Ok((CsrMatrix::from_csr_parts(WIDTH, offsets, entries)?, labels))
}

fn dense(input: &mut impl Read, n: usize) -> Result<(DenseMatrix, Vec<usize>)> {
    let mut labels = Vec::with_capacity(n);
    let mut entries = Vec::with_capacity(n * WIDTH);
    for _ in 0..n {
        let (y, x) = row(input)?;
        labels.push(y);
        entries.extend_from_slice(&x);
    }
    Ok((DenseMatrix::from_flat(WIDTH, entries)?, labels))
}

fn pilot<M, R: Read>(
    input: &mut R,
    split: impl Fn(&mut R, usize) -> Result<(M, Vec<usize>)>,
    train: impl FnOnce(Config, (&M, &[usize]), (&M, &[usize]), usize) -> Result<Fit>,
    predict: impl FnOnce(&Classifier, &M, usize) -> Result<DenseMatrix>,
    study: Option<&str>,
) -> Result<()> {
    let (x, y) = split(input, 10_000_000)?;
    let (valid, v) = split(input, HOLDOUT)?;
    let (test, _) = split(input, HOLDOUT)?;
    ensure!(input.read(&mut [0])? == 0, "extra rows");
    let config = Config {
        active_inputs: WIDTH,
        epochs: 1,
        seed: 42,
        learning_rate: 0.03,
        ..Config::new(Architecture::Relu { hidden: 32 }, 2)
    };
    let start = Instant::now();
    let fit = train(config, (&x, &y), (&valid, &v), 1 << 30)?;
    let fit_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let p = predict(&fit.model, &test, 1 << 30)?;
    let infer_s = start.elapsed().as_secs_f64();
    ensure!(p.shape() == (HOLDOUT, 2));
    let mut output = io::BufWriter::new(io::stdout().lock());
    for row in p.rows() {
        ensure!((row[0] + row[1] - 1.).abs() < 1e-6);
        output.write_all(&row[1].to_ne_bytes())?;
    }
    let mut stats = json!({
        "fit_s": fit_s, "infer_s": infer_s,
        "peak_rss_bytes": proc_memstat::snapshot().peak_rss
    });
    if let Some(path) = study {
        ensure!(fit.best_epoch == 1 && fit.history.len() == 1);
        let mut file = io::BufWriter::new(std::fs::File::create_new(path)?);
        for w in fit.model.parameters() {
            file.write_all(&w.to_le_bytes())?;
        }
        file.flush()?;
        stats["online_loss"] = json!(fit.history[0].online_loss);
        stats["validation_loss"] = json!(fit.history[0].validation_loss);
    }
    writeln!(output, "{stats}")?;
    output.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let mut input = io::BufReader::with_capacity(1 << 20, io::stdin().lock());
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (layout, study) = match args.as_slice() {
        [] => ("dense", None),
        [flag, name, path] if flag == "--layout" => (name.as_str(), Some(path.as_str())),
        [flag, rows, header] if flag == "--csv" => {
            let mut out = io::BufWriter::with_capacity(1 << 18, io::stdout().lock());
            csv_block::write(&mut input, &mut out, rows.parse()?, header.parse()?)?;
            out.flush()?;
            let peak = proc_memstat::snapshot().peak_rss.context("missing RSS")?;
            eprintln!("{peak}");
            return Ok(());
        }
        _ => anyhow::bail!(
            "expected no arguments, --layout csr|dense WEIGHTS or --csv ROWS true|false"
        ),
    };
    match layout {
        "csr" => pilot(
            &mut input,
            sparse,
            Config::fit,
            Classifier::predict_proba,
            study,
        ),
        "dense" => pilot(
            &mut input,
            dense,
            Config::fit_dense,
            Classifier::predict_proba_dense,
            study,
        ),
        _ => anyhow::bail!("unsupported pilot layout"),
    }
}
