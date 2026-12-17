//! Check the lesson against the frozen split and the manual's seed 42 examples.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

#[derive(Deserialize)]
struct Guide {
    seed: u64,
    temperature: f64,
    examples: Vec<Example>,
}

#[derive(Deserialize)]
struct Example {
    row: usize,
    actual: usize,
    winner: usize,
    raw: [f64; 10],
    scaled: [f64; 10],
}

type Ranking = [(usize, f64); 10];
type Penalty = (usize, usize, usize, usize, f64, f64, f64, f64);

pub(super) fn verify(root: &Path, dir: &Path) -> Result<()> {
    for (file, expected) in [
        (
            "selection.csv",
            "485fe6841e65f783dfe100c00b6dedf81c80c56e5837f350939e14a09b854553",
        ),
        (
            "calibration.csv",
            "18776aa0befbf5f69ee63d58cd6b04e0beb86e96143a29bca2a2b53405a64df6",
        ),
    ] {
        let hash = Sha256::digest(fs::read(dir.join(file))?);
        ensure!(hex::encode(hash) == expected, "unexpected Prism {file}");
    }
    let fits: Vec<Guide> = serde_json::from_slice(&fs::read(
        root.join("design/shared-temperature-digits.json"),
    )?)?;
    let guide = fits
        .iter()
        .find(|f| f.seed == 42)
        .context("missing seed 42")?;
    let t = tabrivet::Temperature::load(&dir.join("temperature.json"))?.value();
    // Different CPU kernels can round the trained weights differently.
    ensure!((t - guide.temperature).abs() < 1e-4, "unexpected Prism T");
    let mut raw = csv::Reader::from_path(dir.join("raw.csv"))?.into_deserialize::<Ranking>();
    let mut scaled = csv::Reader::from_path(dir.join("scaled.csv"))?.into_deserialize::<Ranking>();
    let mut penalties =
        csv::Reader::from_path(dir.join("penalties.csv"))?.into_deserialize::<Penalty>();
    let mut test = csv::Reader::from_path(root.join("examples/digits/test.csv"))?;
    let mut together = Vec::new();
    let mut misses = 0;
    let mut checked = 0;
    for (i, record) in test.records().enumerate() {
        let row = i + 1;
        let actual: usize = record?[64].parse()?;
        let a = raw.next().context("missing raw ranking")??;
        let b = scaled.next().context("missing scaled ranking")??;
        let powers = a.map(|(_, p)| p.powf(1. / t));
        let total = powers.iter().sum::<f64>();
        let mut digits = a.map(|(id, _)| id);
        digits.sort_unstable();
        ensure!(
            digits == std::array::from_fn(|id| id)
                && a.iter()
                    .zip(b)
                    .zip(powers)
                    .all(|((&(id, _), (other, q)), w)| {
                        id == other && (w / total - q).abs() < 1e-12
                    }),
            "inconsistent Prism probabilities at row {row}"
        );
        let rank = a
            .iter()
            .position(|p| p.0 == actual)
            .context("missing digit")?;
        let (p, q) = (a[rank].1, b[rank].1);
        let loss = |v: f64| -v.max(1e-15).ln();
        ensure!(
            penalties.next().context("missing penalty")??
                == (row, actual, a[0].0, rank + 1, p, q, loss(p), loss(q)),
            "inconsistent Prism penalty at row {row}"
        );
        if rank > 0 {
            misses += 1;
            if q > p && b[0].1 > a[0].1 {
                together.push(row);
            }
        }
        if let Some(e) = guide.examples.iter().find(|e| e.row == row) {
            for (ranking, reference) in [(a, e.raw), (b, e.scaled)] {
                ensure!(
                    e.actual == actual
                        && e.winner == ranking[0].0
                        && ranking
                            .iter()
                            .all(|&(id, v)| (reference[id] - v).abs() < 1e-4),
                    "Prism differs from the guide at row {row}"
                );
            }
            checked += 1;
        }
    }
    ensure!(raw.next().is_none() && scaled.next().is_none() && penalties.next().is_none());
    ensure!(
        misses == 60
            && checked == 5
            && guide.examples.len() == checked
            && together
                .iter()
                .copied()
                .eq(guide.examples[2..].iter().map(|e| e.row)),
        "check the Prism examples and mistake counts"
    );
    println!("Checked both Prism splits, all penalties and five seed 42 examples.");
    Ok(())
}
