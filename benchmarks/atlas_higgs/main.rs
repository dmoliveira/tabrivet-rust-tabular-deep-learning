//! Private pipe: native float32 [label, inputs...] in; p(1) then JSON out.
use anyhow::{Result, ensure};
use serde_json::json;
use std::io::{self, Read, Write};
use std::time::Instant;
use tabrivet::matrix::{
    CsrMatrix,
    classifier::{Architecture, Config},
};

const WIDTH: usize = 28;
const HOLDOUT: usize = 500_000;

fn split(input: &mut impl Read, n: usize) -> Result<(CsrMatrix, Vec<usize>)> {
    let mut labels = Vec::with_capacity(n);
    let mut offsets = Vec::with_capacity(n + 1);
    let mut entries = Vec::with_capacity(n * WIDTH);
    offsets.push(0);
    for _ in 0..n {
        let mut bytes = [0; (WIDTH + 1) * 4];
        input.read_exact(&mut bytes)?;
        let mut row = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_ne_bytes);
        let y = row.next().unwrap();
        ensure!(y == 0. || y == 1., "bad label");
        labels.push(y as usize);
        for (j, x) in row.enumerate() {
            ensure!(x.abs() <= 8., "bad feature");
            if x != 0. {
                entries.push((j as u32, x));
            }
        }
        offsets.push(entries.len());
    }
    Ok((CsrMatrix::from_csr_parts(WIDTH, offsets, entries)?, labels))
}

fn main() -> Result<()> {
    let mut input = io::BufReader::with_capacity(1 << 20, io::stdin().lock());
    let (train, y) = split(&mut input, 10_000_000)?;
    let (valid, v) = split(&mut input, HOLDOUT)?;
    let (test, _) = split(&mut input, HOLDOUT)?;
    ensure!(input.read(&mut [0])? == 0, "extra rows");
    let config = Config {
        active_inputs: WIDTH,
        epochs: 1,
        seed: 42,
        learning_rate: 0.03,
        ..Config::new(Architecture::Relu { hidden: 32 }, 2)
    };
    let start = Instant::now();
    let fit = config.fit((&train, &y), (&valid, &v), 1 << 30)?;
    let fit_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let p = fit.model.predict_proba(&test, 1 << 30)?;
    let infer_s = start.elapsed().as_secs_f64();
    ensure!(p.shape() == (HOLDOUT, 2));
    let mut output = io::BufWriter::new(io::stdout().lock());
    for row in p.rows() {
        ensure!((row[0] + row[1] - 1.).abs() < 1e-6);
        output.write_all(&row[1].to_ne_bytes())?;
    }
    let stats = json!({
        "fit_s": fit_s, "infer_s": infer_s,
        "peak_rss_bytes": proc_memstat::snapshot().peak_rss
    });
    writeln!(output, "{stats}")?;
    output.flush()?;
    Ok(())
}
