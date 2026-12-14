//! Score and extract embeddings in separate passes or score the extracted rows.
use super::{
    Args, MODES, Report, Sample, Timing, Worker, digest, median, read_json, save, study, trials,
    valid_hash,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;

const FILE: &str = "native-embedding-reuse.json";
const AUDITED: &str = "ebf2e8a6400fbf4c863124abd66e9327b769f9cc30778b147c554552b43ad956";
const BATCH: usize = 8192;
const PASSES: [&str; 2] = ["separate", "reuse"];

#[derive(Serialize, Deserialize)]
struct Case {
    mode: String,
    trials: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    worker_sha256: String,
    report: Report,
    batch: usize,
    cases: [Case; 3],
}

fn measure(worker: &mut Worker<'_>, mode: &str) -> Result<Case> {
    let mut trials = Vec::new();
    for (round, pass) in trials::schedule(&PASSES) {
        let sample = worker.sample(BATCH, mode, round, Some(pass))?;
        if round > 0 {
            trials.push(sample);
        }
    }
    Ok(Case {
        mode: mode.into(),
        trials,
    })
}

/// Medians in separate, reuse order. Peak is process MiB.
#[derive(Serialize)]
pub(in crate::compare) struct Comparison {
    pub mode: String,
    pub predict_ms: [f64; 2],
    pub embed_ms: [f64; 2],
    pub combined_ms: [f64; 2],
    pub by_round_ms: [[f64; 2]; 6],
    pub check_ms: [f64; 2],
    pub transform_ms: [f64; 2],
    pub wall_ms: [f64; 2],
    pub peak: [Option<f64>; 2],
    /// Median within-round change in combined time (reuse minus separate).
    pub paired_ms: f64,
    pub faster: usize,
}

fn summarize(case: Case, i: usize, offset_bytes: usize) -> Result<Comparison> {
    ensure!(case.mode == MODES[i], "unexpected embedding mode");
    let times = case
        .trials
        .iter()
        .map(|s| s.trial.clone())
        .collect::<Vec<_>>();
    trials::check(&times, trials::schedule(&PASSES))?;
    for sample in &case.trials {
        sample.check(BATCH, i, offset_bytes)?;
    }
    let mut wall_ms = [0.; 2];
    let mut peak = [None; 2];
    for (j, pass) in PASSES.into_iter().enumerate() {
        (wall_ms[j], peak[j]) = trials::measurements(&times, pass).context("missing timings")?;
    }
    // Filtering the checked schedule preserves round order for both passes.
    let values = |stage: fn(&Timing) -> f64| {
        PASSES.map(|pass| {
            case.trials
                .iter()
                .filter(|s| s.trial.mode() == pass)
                .map(|s| 1e3 * stage(&s.timing))
                .collect::<Vec<_>>()
        })
    };
    let medians = |stage| values(stage).map(|mut v| median(&mut v));
    let combined = values(|t| t.predict_seconds + t.embed_seconds);
    let by_round_ms = std::array::from_fn(|i| [combined[0][i], combined[1][i]]);
    let mut changes = by_round_ms.map(|[a, b]| b - a);
    Ok(Comparison {
        mode: case.mode,
        predict_ms: medians(|t| t.predict_seconds),
        embed_ms: medians(|t| t.embed_seconds),
        combined_ms: combined.map(|mut v| median(&mut v)),
        by_round_ms,
        check_ms: medians(|t| t.check_seconds),
        transform_ms: medians(|t| t.transform_seconds),
        wall_ms,
        peak,
        paired_ms: median(&mut changes),
        faster: changes.iter().filter(|&&d| d < 0.).count(),
    })
}

pub(in crate::compare) fn comparisons(
    dir: &Path,
    archive: bool,
) -> Result<(Report, Vec<Comparison>)> {
    let path = dir.join(FILE);
    if archive {
        ensure!(
            digest(&path)? == AUDITED,
            "embedding-reuse archive differs from the audited run"
        );
    }
    let study: Study = serde_json::from_value(read_json(&path)?)?;
    ensure!(
        valid_hash(&study.worker_sha256) && study.batch == BATCH,
        "invalid embedding worker or batch"
    );
    study.report.check()?;
    if archive {
        ensure!(
            study.report == super::comparisons(dir, true)?.0,
            "report differs from {}",
            super::FILE
        );
    }
    let offset_bytes = if archive { 8 } else { size_of::<usize>() };
    let results = study
        .cases
        .into_iter()
        .enumerate()
        .map(|(i, case)| summarize(case, i, offset_bytes))
        .collect::<Result<_>>()?;
    Ok((study.report, results))
}

pub fn run(args: Args) -> Result<()> {
    let dir = if let Some(model) = args.model {
        let (worker_sha256, report, cases) = study(&model, |w| {
            let [a, b, c] = MODES;
            Ok([measure(w, a)?, measure(w, b)?, measure(w, c)?])
        })?;
        let study = Study {
            worker_sha256,
            report,
            batch: BATCH,
            cases,
        };
        let dir = crate::output_dir("embedding-reuse.")?;
        save(&dir.join(FILE), &serde_json::to_value(study)?)?;
        dir
    } else {
        "benchmarks/results".into()
    };
    let (_, results) = comparisons(&dir, args.archive)?;
    println!("Batch {BATCH} · median ms · both = predict + embed per worker");
    for c in results {
        for (i, pass) in PASSES.into_iter().enumerate() {
            println!(
                "{} {pass} · predict {:.2}, embed {:.2}, both {:.2}, check {:.2}, transform {:.2}, wall {:.2} · peak {} MiB",
                c.mode,
                c.predict_ms[i],
                c.embed_ms[i],
                c.combined_ms[i],
                c.check_ms[i],
                c.transform_ms[i],
                c.wall_ms[i],
                trials::format_mib(c.peak[i])
            );
        }
        println!(
            "{} · paired both (reuse − separate) {:+.2} ms · reuse faster {}/6",
            c.mode, c.paired_ms, c.faster
        );
    }
    println!("Verified {}", dir.join(FILE).display());
    Ok(())
}
