//! Paired release workers. The earlier 2,877-item study supplies identities only.
use super::{Raw, Study, Trial};
use crate::{
    artifact,
    compare::{
        digest, document,
        trials::{self, Metric, SIDES, metric},
        valid_hash,
    },
    output_dir,
    replay::timed,
};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, bufread::GzDecoder, write::GzEncoder};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs::File,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::Command,
};

const FILE: &str = "native-request-speed.json";
const TRACE: &str = "native-request-speed.u64.gz";
const AUDITED: &str = "5626c0d36677c6ded659acc8da2ad97af00d4706459c102979b13503d22b6386";
const COMPAT: &str = "hybrid-compat";
const SPLIT_INPUTS: &str = "385fc3f6cdeb87a143792092c34d29b8bb7cbf9ed01f4cd67baaf77a5d55ebda";
const CASES: [(&str, u64); 4] = [
    ("session", 1),
    ("serial", 4),
    ("parallel", 4),
    ("parallel", 16),
];

#[derive(clap::Args)]
pub struct Args {
    /// Separate copy of the previous release requests example.
    #[arg(long, required_unless_present = "archive")]
    previous: Option<PathBuf>,
    /// Prepared Retail-full catalog and events.
    #[arg(long, required_unless_present = "archive", value_parser = crate::datasets::input_path())]
    directory: Option<PathBuf>,
    /// Verify the published comparison offline, or pass a local run directory.
    #[arg(long, num_args=0..=1, default_missing_value="benchmarks/results", conflicts_with_all = ["previous", "directory"])]
    archive: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct Evidence {
    previous_sha256: String,
    current_sha256: String,
    catalog_sha256: String,
    events_sha256: String,
    samples_sha256: String,
    samples: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    side: String,
    report: Value,
    trial: Trial,
}

fn reference(data: &Path) -> Result<Study> {
    let [_, full] = super::archived(data)?;
    ensure!(full.report["queries"]["rows"] == 1569 && full.report["passes"] == 32);
    Ok(full)
}

fn measure(previous: &Path, directory: &Path, full: &Study) -> Result<PathBuf> {
    ensure!(
        cfg!(any(target_os = "linux", target_os = "macos")),
        "need exit RSS"
    );
    let previous = previous.canonicalize()?;
    let previous_sha256 = digest(&previous)?;
    let current = artifact("requests", &["--release", "--no-default-features"])?;
    let current_sha256 = digest(&current)?;
    ensure!(
        current_sha256 != previous_sha256,
        "need distinct release workers"
    );
    let check = || -> Result<()> {
        ensure!(
            digest(&previous)? == previous_sha256
                && digest(&current)? == current_sha256
                && digest(&directory.join("catalog.csv"))? == full.catalog_sha256
                && digest(&directory.join("events.csv"))? == full.events_sha256,
            "changed executable or wrong Retail-full inputs"
        );
        Ok(())
    };
    check()?;
    let out = output_dir("request-speed.")?;
    println!("Saving paired requests to {}", out.display());
    let path = out.join(TRACE);
    // 8.38 MiB. Defer compression until after the last worker.
    let mut trace = Vec::new();
    let mut samples = vec![];
    for (method, batch) in CASES {
        for (round, side) in trials::schedule(&SIDES) {
            let bin = if side == SIDES[0] {
                &previous
            } else {
                &current
            };
            let mut cmd = Command::new(bin);
            cmd.arg("--data").arg(directory).args([
                "--method",
                method,
                "--batch",
                &batch.to_string(),
            ]);
            let mut job = timed(&cmd, None, 0)?;
            let result = &mut job["result"];
            ensure!(
                result["report"] == full.report
                    && result["method"] == method
                    && result["batch"] == batch,
                "wrong validation or workload: {side} {round} {method} × {batch}"
            );
            let mut raw = Raw {
                round,
                method: method.into(),
                batch,
                ns: serde_json::from_value(result["ns"].take())?,
            };
            // Preserve request order before Raw sorts the calls in place.
            trace.extend(raw.ns.iter().flat_map(|ns| ns.to_le_bytes()));
            let (search_ns, stats) = raw.summarize()?;
            samples.push(Sample {
                side: side.into(),
                report: result["report"].take(),
                trial: Trial {
                    round,
                    method: raw.method,
                    batch,
                    calls: raw.ns.len(),
                    search_ns,
                    stats,
                    threads: serde_json::from_value(result["threads"].take())?,
                    peak_rss_bytes: result["peak_rss_bytes"].as_u64(),
                    peak_at_exit_bytes: job["peak_rss_bytes"].as_u64(),
                    wall_seconds: job["wall_seconds"].as_f64().context("missing wall time")?,
                },
            });
        }
    }
    check()?;
    let mut gz = GzEncoder::new(File::create_new(&path)?, Compression::default());
    gz.write_all(&trace)?;
    gz.finish()?;
    let evidence = Evidence {
        previous_sha256,
        current_sha256,
        catalog_sha256: full.catalog_sha256.clone(),
        events_sha256: full.events_sha256.clone(),
        samples_sha256: digest(&path)?,
        samples,
    };
    serde_json::to_writer(File::create_new(out.join(FILE))?, &evidence)?;
    Ok(out)
}

#[derive(Serialize)]
pub(crate) struct Summary {
    pub method: &'static str,
    pub batch: u64,
    pub p50_us: Metric,
    pub p95_us: Metric,
    pub p99_us: Metric,
    pub p999_us: Option<Metric>,
    pub late_percent: Metric,
    pub rows_per_second: Metric,
    pub wall_seconds: Metric,
    pub peak_mib: Metric,
}

fn summary(dir: &Path, full: &Study) -> Result<Vec<Summary>> {
    let e: Evidence = document(dir.join(FILE))?;
    let path = dir.join(TRACE);
    ensure!(
        valid_hash(&e.previous_sha256)
            && valid_hash(&e.current_sha256)
            && e.previous_sha256 != e.current_sha256
            && e.catalog_sha256 == full.catalog_sha256
            && e.events_sha256 == full.events_sha256
            && digest(&path)? == e.samples_sha256,
        "invalid worker, inputs or trace"
    );
    let mut trace = BufReader::new(GzDecoder::new(BufReader::new(File::open(path)?)));
    let mut samples = e.samples.into_iter();
    let mut rows = vec![];
    for (method, batch) in CASES {
        let calls = (1569 * 32 / batch) as usize;
        let mut pairs = [[[0.; 8]; 2]; 6];
        for (round, side) in trials::schedule(&SIDES) {
            let sample = samples.next().context("missing process")?;
            let t = sample.trial;
            ensure!(
                sample.side == side
                    && sample.report == full.report
                    && (t.round, t.method.as_str(), t.batch) == (round, method, batch)
                    && t.threads == if method == "parallel" { 4 } else { 1 }
                    && t.calls == calls
                    && t.wall_seconds >= t.search_ns as f64 / 1e9,
                "wrong process: {side} {round} {method} × {batch}"
            );
            let peak = t
                .peak_at_exit_bytes
                .filter(|&n| n > 0)
                .context("missing exit RSS")?;
            ensure!(t.peak_rss_bytes.is_none_or(|n| (1..=peak).contains(&n)));
            let mut raw = Raw {
                round,
                method: t.method,
                batch,
                ns: Vec::with_capacity(calls),
            };
            for _ in 0..calls {
                let mut bytes = [0; 8];
                trace.read_exact(&mut bytes)?;
                raw.ns.push(u64::from_le_bytes(bytes));
            }
            let (ns, stats) = raw.summarize()?;
            ensure!(
                ns == t.search_ns && stats == t.stats,
                "changed request statistics"
            );
            if round != 0 {
                let met = raw.ns.partition_point(|&duration| duration <= 100_000);
                pairs[round - 1][usize::from(side == SIDES[1])] = [
                    stats["p50_us"].as_f64().context("missing p50")?,
                    stats["p99_us"].as_f64().context("missing p99")?,
                    calls as f64 * batch as f64 * 1e9 / ns as f64,
                    t.wall_seconds,
                    peak as f64 / 1_048_576.,
                    stats["p95_us"].as_f64().context("missing p95")?,
                    stats["p999_us"].as_f64().unwrap_or_default(),
                    (calls - met) as f64 * 100. / calls as f64,
                ];
            }
        }
        let column = |i: usize| pairs.map(|p| p.map(|v| v[i]));
        rows.push(Summary {
            method,
            batch,
            p50_us: metric(column(0), false),
            p99_us: metric(column(1), false),
            rows_per_second: metric(column(2), true),
            wall_seconds: metric(column(3), false),
            peak_mib: metric(column(4), false),
            p95_us: metric(column(5), false),
            p999_us: (calls >= 10_000).then(|| metric(column(6), false)),
            late_percent: metric(column(7), false),
        });
    }
    ensure!(
        samples.next().is_none()
            && trace.fill_buf()?.is_empty()
            && trace.into_inner().into_inner().fill_buf()?.is_empty(),
        "extra process or calls"
    );
    Ok(rows)
}

pub(crate) fn archived(data: &Path) -> Result<Vec<Summary>> {
    ensure!(
        digest(&data.join(FILE))? == AUDITED,
        "changed request-speed archive"
    );
    summary(data, &reference(data)?)
}

/// Same August controls and execution order as the adaptive-index study.
/// These pairs isolate the cost of accepting separate scoring inputs.
pub(crate) fn compatibility(data: &Path) -> Result<Vec<Summary>> {
    let dir = data.join(COMPAT);
    ensure!(
        digest(&dir.join(FILE))? == SPLIT_INPUTS,
        "changed split-input comparison"
    );
    let rows = summary(&dir, &reference(data)?)?;
    let session = &rows[0];
    ensure!(
        [&session.p50_us, &session.p95_us]
            .iter()
            .all(|m| m.paired_delta <= 0.05 * m.previous)
            && rows.iter().all(|r| r.peak_mib.paired_delta <= 1.),
        "investigate single-input latency or peak RSS per hybrid-age-protocol.md"
    );
    Ok(rows)
}

pub fn run(args: Args) -> Result<()> {
    let data = Path::new("benchmarks/results");
    let rows = if let Some(dir) = args.archive {
        if dir == data {
            archived(data)?
        } else if dir == data.join(COMPAT) {
            compatibility(data)?
        } else {
            summary(&dir, &reference(data)?)?
        }
    } else {
        let full = reference(data)?;
        let out = measure(
            &args.previous.context("missing --previous")?,
            &args.directory.context("missing --directory")?,
            &full,
        )?;
        summary(&out, &full)?
    };
    println!(
        "Retail-full · 6 paired processes per side · medians and paired Δ (current − previous)"
    );
    for row in rows {
        println!("{} × {}", row.method, row.batch);
        for (name, value) in [
            ("p50 µs ↓", Some(row.p50_us)),
            ("p95 µs ↓", Some(row.p95_us)),
            ("p99 µs ↓", Some(row.p99_us)),
            ("p99.9 µs ↓", row.p999_us),
            ("over 100 µs (%) ↓", Some(row.late_percent)),
            ("shoppers/s ↑", Some(row.rows_per_second)),
            ("wall s ↓", Some(row.wall_seconds)),
            ("exit peak MiB ↓", Some(row.peak_mib)),
        ] {
            let Some(m) = value else { continue };
            println!(
                "  {name}: {:.3} → {:.3} ({:+.3}, {}/6 wins)",
                m.previous, m.current, m.paired_delta, m.wins
            );
        }
    }
    Ok(())
}
