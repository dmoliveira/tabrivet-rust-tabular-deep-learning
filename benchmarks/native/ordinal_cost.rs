//! Measure one CPU thread decoding already materialized probabilities.
use anyhow::{Result, ensure};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{hint::black_box, time::Instant};
use tabrivet::ordinal::{Scale, Weighting};

const ROWS: usize = 65_536;

fn main() -> Result<()> {
    println!("thresholds rows round ns/row");
    for width in [4, 16, 64] {
        let s = Scale {
            exceedance_columns: (0..width).map(|i| format!("p_gt{i}")).collect(),
            levels: (0..=width).map(|i| (i as f64).powi(2)).collect(),
            weighting: Weighting::Gaps,
        };
        let decoder = s.bind(
            &s.exceedance_columns
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        )?;
        let mut rng = ChaCha8Rng::seed_from_u64(34);
        let scores: Vec<_> = (0..ROWS * width).map(|_| rng.random::<f64>()).collect();
        // Warm up and verify the gap-weighted expectation on every row.
        for row in scores.chunks_exact(width) {
            let f = decoder.decode(row)?;
            let expected: f64 = row
                .iter()
                .enumerate()
                .map(|(i, p)| p * (2 * i + 1) as f64)
                .sum();
            ensure!((f.mean - expected).abs() < 1e-9 && f.masses.iter().all(|&p| p >= 0.));
        }
        for round in 1..=7 {
            let start = Instant::now();
            for row in scores.chunks_exact(width) {
                black_box(decoder.decode(black_box(row))?);
            }
            let ns = start.elapsed().as_nanos() as f64 / ROWS as f64;
            println!("{width} {ROWS} {round} {ns:.3}");
        }
    }
    Ok(())
}
