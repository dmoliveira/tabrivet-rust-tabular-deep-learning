//! Matched outer predictions, different numbers of base fits. Run each
//! mode in its own process. Time includes planning, training and export.
use super::*;
use sha2::{Digest, Sha256};
use std::path::Path;
use tabrivet::{
    FoldOptions, FoldOutputs,
    cross_validation::nested::{Plan, Split},
};

const SPLIT: Split = Split {
    outer_folds: 3,
    inner_folds: 4,
    outer_seed: 4,
    inner_seed: 17,
};

pub(super) fn measure(root: &Path, n: usize, nested: bool) -> Result<()> {
    ensure!(
        n.is_multiple_of(2) && n <= 524_288,
        "use two rows per group"
    );
    let mut config = Config::new(
        Schema::new(Task::Regression, "y", vec!["x".into()]),
        root.join("source.csv"),
        root.join("fixed.csv"),
    );
    config.training.epochs = 2;
    config.training.seed = 42;
    config.training.threads = 1;
    config.training.batch_size = 128;
    config.model.width = 16;
    config.model.blocks = 1;
    let mut data = BufWriter::new(File::create(&config.data.train)?);
    writeln!(data, "group,x,y")?;
    for row in 0..n {
        let id = row % (n / 2);
        let x = row * 73 % 257;
        writeln!(data, "{id},{x},{}", x / 3 + id % 13)?;
    }
    data.flush()?;
    fs::write(
        &config.data.validation,
        "group,x,y\nv1,7,3\nv2,240,84\nv3,100,40\n",
    )?;
    let path = |i: usize| root.join(format!("run-{i}"));
    let start = Instant::now();
    let (source, fits, files) = if nested {
        let plan = Plan::new(&config, Some("group"), SPLIT)?;
        let mut fits = 0;
        for i in 0..SPLIT.outer_folds {
            fits += plan.outer(i)?.run(&path(i), None)?.fits.len();
        }
        (plan.summary().input.sha256.clone(), fits, SPLIT.outer_folds)
    } else {
        let options = FoldOptions {
            group: Some("group"),
            folds: SPLIT.outer_folds,
            split_seed: SPLIT.outer_seed,
            weight_column: None,
        };
        let out = FoldOutputs {
            out_of_fold: true,
            ..Default::default()
        };
        let report = options.run_with(&config, &path(0), out, None)?;
        (report.source.sha256, report.folds.len(), 1)
    };
    let ms = start.elapsed().as_secs_f64() * 1000.;
    let peak = ProcessMemory::capture().peak_rss_mib;
    // Outside the timer, compare the exact same held-out predictions in
    // fold then source order. The CSV slot of the refit is always inner_k.
    let mut hashes = vec![Sha256::new(); SPLIT.outer_folds];
    let mut held = 0;
    for i in 0..files {
        let mut csv = csv::Reader::from_path(path(i).join("out-of-fold.csv"))?;
        let mut rows = 0;
        for record in csv.records() {
            let record = record?;
            rows += 1;
            ensure!(record[0].parse::<usize>()? == rows);
            let slot = record[1].parse::<usize>()?;
            if nested && slot != SPLIT.inner_folds {
                continue;
            }
            let hash = &mut hashes[if nested { i } else { slot }];
            hash.update((rows as u64).to_le_bytes());
            hash.update(record[2].parse::<f64>()?.to_le_bytes());
            held += 1;
        }
        ensure!(rows == n);
    }
    ensure!(held == n);
    let mut hash = Sha256::new();
    for fold in hashes {
        hash.update(fold.finalize());
    }
    println!(
        "fits={fits} exported={} elapsed_ms={ms:.3} peak_mib={peak:?}",
        files * n
    );
    println!(
        "source={source} outer_sha256={}",
        hex::encode(hash.finalize())
    );
    Ok(())
}
