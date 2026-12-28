//! Synthetic timing probes. One process per workload for independent RSS.
#[path = "diagnostic_cost/nested.rs"]
mod nested;

use anyhow::{Result, ensure};
use std::{
    fs::{self, File},
    hint::black_box,
    io::{BufWriter, Write},
    time::Instant,
};
use tabrivet::{
    ClassificationScores, Config, ProcessMemory, Schema, Task,
    data::{BinaryBalance, CsvFolds, GroupFolds, MissingLink},
};

fn timed<T>(mut f: impl FnMut() -> Result<T>) -> Result<(T, f64)> {
    let begin = Instant::now();
    let value = black_box(f()?);
    Ok((value, begin.elapsed().as_secs_f64() * 1e3))
}

// Reverse the order each round. Discard the first pair as a warm-up.
fn paired<T: PartialEq>(mut run: impl FnMut(bool) -> Result<T>) -> Result<()> {
    for round in 0..=6 {
        let reversed = round % 2 == 1;
        let (first, a) = timed(|| run(reversed))?;
        let (second, b) = timed(|| run(!reversed))?;
        ensure!(first == second, "summary metrics differ");
        if round > 0 {
            let (off, on) = if reversed { (b, a) } else { (a, b) };
            println!("off_ms={off:.3} on_ms={on:.3}");
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_default();
    let n = args
        .next()
        .unwrap_or_else(|| "65536".into())
        .parse::<usize>()?;
    ensure!((256..=2_000_000).contains(&n), "use 256..2000000 rows");
    let tmp = tempfile::tempdir()?;
    let file = tmp.path().join("input.csv");
    println!("{mode} n={n}");
    match mode.as_str() {
        "single-stage" | "nested" => return nested::measure(tmp.path(), n, mode == "nested"),
        "rows" | "classes" => {
            let policy = if mode == "classes" {
                BinaryBalance::Classes
            } else {
                BinaryBalance::Rows
            };
            let (result, ms) = timed(|| {
                GroupFolds::from_binary_counts_with(
                    (0..n).map(|i| (i, if i < n * 13 / 100 { [1, 1] } else { [2, 0] })),
                    5,
                    42,
                    policy,
                )
            })?;
            let sizes = result.plan.sizes();
            println!(
                "groups={} rows={} plan_ms={ms:.3} positive_gap={}",
                sizes.iter().map(|s| s.groups).sum::<usize>(),
                sizes.iter().map(|s| s.rows).sum::<u64>(),
                result.class_spread().positive
            );
        }
        "validation" => {
            let train = tmp.path().join("fit.csv");
            fs::write(&train, "x,y\n0,0\n1,0\n2,0\n3,1\n")?;
            let mut csv = BufWriter::new(File::create(&file)?);
            writeln!(csv, "x,y")?;
            for i in 0..n {
                writeln!(csv, "{},{}", (i * 73) % 257, usize::from(i % 11 == 0))?;
            }
            csv.flush()?;
            let mut c = Config::new(
                Schema::new(Task::Binary, "y", vec!["x".into()]),
                train,
                &file,
            );
            c.training.epochs = 1;
            c.training.batch_size = 512;
            c.training.threads = 1;
            c.model.width = 8;
            let model = tabrivet::fit(&c, tmp.path().join("model"))?;
            paired(|enabled| {
                if enabled {
                    let report = model.classification_report(&file, 512)?;
                    ensure!(report.roc_auc.is_some());
                    Ok(report.metrics)
                } else {
                    model.evaluate(&file, 512)
                }
            })?;
        }
        "sort" => {
            // With the 2M-row cap the compact binary sorter can spill just
            // one full run. The tail stays in memory during the final merge.
            let keys = (8 << 20) / size_of::<u64>();
            println!(
                "key_payload_bytes={} expected_spill_bytes={}",
                n * size_of::<u64>(),
                ((n - 1) / keys) * keys * size_of::<u64>()
            );
            for round in 0..=6 {
                let mut s = ClassificationScores::new(2)?;
                let ingest = Instant::now();
                for i in 0..n {
                    s.push_logits(usize::from(i % 11 == 0), &[((i * 73) % 65537) as f32])?;
                }
                let push_ms = ingest.elapsed().as_secs_f64() * 1e3;
                let begin = Instant::now();
                ensure!(black_box(s.finish()?).roc_auc.is_some());
                if round > 0 {
                    println!(
                        "push_ms={push_ms:.3} finish_ms={:.3}",
                        begin.elapsed().as_secs_f64() * 1e3
                    );
                }
            }
        }
        "multiclass" => {
            let scores: Vec<_> = (0..257)
                .map(|i| {
                    std::array::from_fn::<_, 256, _>(|j| ((i * 17 + j * 73) % 257) as f32 / 32.)
                })
                .collect();
            paired(|enabled| {
                let mut s = ClassificationScores::new(256)?;
                if enabled {
                    s = s.with_one_vs_rest(&[0, 37, 255], true)?;
                }
                for i in 0..n {
                    s.push_logits(i % 256, &scores[i % 257])?;
                }
                let report = s.finish()?;
                ensure!(report.one_vs_rest.is_some() == enabled);
                Ok(report.metrics)
            })?;
        }
        "single" | "linked" => {
            ensure!(
                n <= 131072 && n.is_multiple_of(2),
                "use an even group count up to 131072"
            );
            let mut csv = BufWriter::new(File::create(&file)?);
            writeln!(csv, "lab,tool")?;
            for i in 0..n {
                for j in 0..2 {
                    writeln!(csv, "{i:08},{:08}", i ^ j)?;
                }
            }
            csv.flush()?;
            let ((keys, bytes), ms) = timed(|| {
                if mode == "single" {
                    let p = CsvFolds::from_csv(&file, "lab", 4, 42)?;
                    Ok((n, p.summary().id_bytes))
                } else {
                    let p = CsvFolds::from_linked_csv(
                        &file,
                        "lab",
                        &["tool"],
                        MissingLink::Reject,
                        4,
                        42,
                    )?;
                    ensure!(p.components == n / 2 && p.largest_component == 4);
                    Ok((p.distinct_keys, p.key_bytes))
                }
            })?;
            println!("keys={keys} bytes={bytes} plan_ms={ms:.3}");
        }
        _ => anyhow::bail!(
            "choose rows, classes, validation, sort, multiclass, single, linked, single-stage or nested"
        ),
    }
    println!("peak_mib={:?}", ProcessMemory::capture().peak_rss_mib);
    Ok(())
}
