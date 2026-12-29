//! Synthetic complete-group timing. Run one process per layout for peak RSS.
use anyhow::{Result, ensure};
use std::{hint::black_box, time::Instant};
use tabrivet::{
    ProcessMemory,
    matrix::{CompleteGroupRobust, DenseMatrix},
};

fn main() -> Result<()> {
    let mode = std::env::args().nth(1).unwrap_or_default();
    ensure!(
        mode == "balanced" || mode == "imbalanced",
        "choose balanced or imbalanced"
    );
    let (rows, width) = (4_000usize, 90usize);
    let group = |row: usize| {
        if mode == "balanced" {
            row % 100
        } else if row < 3_901 {
            0
        } else {
            row - 3_900
        }
    };
    let keys: Vec<i64> = (0..rows)
        .map(|row| i64::MAX - group(row) as i64 * 1_000_003)
        .collect();
    let values: Vec<f32> = (0..rows)
        .flat_map(|row| {
            (0..width).map(move |column| {
                ((row * 73 + column * 131) % 1009) as f32 / 17. - 30. + group(row) as f32 / 4.
            })
        })
        .collect();
    let x = DenseMatrix::from_flat(width, values)?;
    let options = CompleteGroupRobust {
        mad_scale: 1.4826,
        scale_floor: 0.1,
        clip: 2.,
        recenter: true,
    };
    let budget = x.complete_group_robust_bytes(&keys)?;
    let mut millis = Vec::new();
    let mut checksum = 0.;
    for round in 0..=6 {
        let start = Instant::now();
        let result = black_box(x.normalize_complete_groups(&keys, options, budget)?);
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        checksum = result
            .as_flat()
            .iter()
            .map(|&x| f64::from(x).abs())
            .sum::<f64>();
        if round > 0 {
            millis.push(elapsed);
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "mode":mode,"rows":rows,"columns":width,"groups":100,"threads":1,
            "output_bytes":rows * width * size_of::<f32>(),
            "index_bytes":rows * size_of::<(i64, usize)>(),
            "scratch_bytes":rows * size_of::<f64>(),"budget_bytes":budget,
            "warmup":1,"milliseconds":millis,"checksum":checksum,
            "whole_process_memory":ProcessMemory::capture()
        })
    );
    Ok(())
}
