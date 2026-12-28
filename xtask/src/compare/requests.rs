//! Each method × batch combination runs in its own fresh process.
//! All timings cover complete requests; aggregate rates use search time.
pub(crate) mod queue;
pub(crate) mod speed;

use super::{digest, document, report::median, stats};
use crate::{artifact, output_dir, replay::timed};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, read::MultiGzDecoder, write::GzEncoder};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
};

#[derive(clap::Args)]
pub struct Args {
    /// Prepared catalog and events. Use data/shopping/retail-full after retail --all-items.
    #[arg(default_value = "examples/retail", value_parser = crate::datasets::input_path())]
    directory: PathBuf,
    /// Verify a saved runs/requests.* folder and read its timings without running any workers.
    #[arg(long, conflicts_with = "directory")]
    from_run: Option<PathBuf>,
    /// Read a bundled study by catalog size, without downloads or new measurements.
    #[arg(long, value_name = "PRODUCTS", value_parser = ["128", "2877"], conflicts_with_all = ["directory", "from_run"])]
    archive: Option<String>,
    /// Count complete requests taking at most this many microseconds.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    deadline_us: Option<u32>,
}

const CASES: [(&str, u64); 8] = [
    ("serial", 1),
    ("session", 1),
    ("serial", 4),
    ("session", 4),
    ("parallel", 4),
    ("serial", 16),
    ("session", 16),
    ("parallel", 16),
];

// Each case runs once in each position. Within rounds each ordered
// pair of different cases occurs exactly once in adjacent positions.
fn schedule() -> impl Iterator<Item = (usize, &'static str, u64)> {
    (0..CASES.len()).flat_map(|round| {
        [0, 1, 7, 2, 6, 3, 5, 4].map(|offset| {
            let (method, batch) = CASES[(round + offset) % CASES.len()];
            (round + 1, method, batch)
        })
    })
}

#[derive(Serialize, Deserialize)]
pub(super) struct Study {
    pub catalog_sha256: String,
    pub events_sha256: String,
    pub worker_sha256: String,
    pub samples_sha256: String,
    pub report: Value,
    trials: Vec<Trial>,
}

pub(super) const ARCHIVE: &str = "native-requests.json";

pub(super) fn archived(data: &Path) -> Result<[Study; 2]> {
    #[derive(Deserialize)]
    struct Evidence {
        revision: String,
        studies: [Study; 2],
    }
    let evidence: Evidence = document(data.join(ARCHIVE))?;
    ensure!(
        evidence.revision == "6c70879",
        "unexpected request revision"
    );
    for (study, products) in evidence.studies.iter().zip([128, 2877]) {
        ensure!(
            study.report["queries"]["columns"] == products
                && study.worker_sha256
                    == "4628aee7d2f4df7347f52fcd45c52f69e769f7045967e7c0469f056cd9a10d0e"
                && study.has_exit_peaks(),
            "unexpected request catalog, worker or RAM counter"
        );
    }
    Ok(evidence.studies)
}

#[derive(Serialize, Deserialize)]
struct Trial {
    round: usize,
    method: String,
    batch: u64,
    threads: usize,
    calls: usize,
    search_ns: u64,
    stats: Value,
    wall_seconds: f64,
    peak_rss_bytes: Option<u64>,
    peak_at_exit_bytes: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct Raw {
    round: usize,
    method: String,
    batch: u64,
    ns: Vec<u64>,
}

impl Raw {
    fn summarize(&mut self) -> Result<(u64, Value)> {
        let search_ns = self
            .ns
            .iter()
            .try_fold(0u64, |sum, &ns| sum.checked_add(ns))
            .context("request durations overflow")?;
        let stats = stats::summarize(&mut self.ns, self.batch, search_ns)?;
        Ok((search_ns, json!(stats)))
    }
}

pub(super) struct Summary {
    pub method: &'static str,
    pub batch: u64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub rows_per_second: f64,
    pub peak_mib: Option<f64>,
    pub wall_seconds: f64,
    pub calls_per_round: usize,
    /// One row per round and one column per requested deadline.
    pub on_time: Vec<Vec<usize>>,
}

impl Study {
    fn has_exit_peaks(&self) -> bool {
        self.trials.iter().all(|t| t.peak_at_exit_bytes.is_some())
    }

    /// Recompute every statistic from its own raw calls before comparing
    /// processes. Never pool durations from different trials.
    pub fn verify(&self, samples: &Path, deadlines_us: &[u32]) -> Result<Vec<Summary>> {
        ensure!(
            digest(samples)? == self.samples_sha256,
            "changed request samples"
        );
        let mut lines = BufReader::new(MultiGzDecoder::new(File::open(samples)?)).lines();
        let report = &self.report;
        let rows = report["queries"]["rows"]
            .as_u64()
            .context("missing shoppers")?;
        ensure!(
            report["passes"] == 32
                && (1..=31_250).contains(&rows)
                && report["quality"]["ranking"]["groups"] == rows
                && report["quality"]["ranking"]["at_k"][0]["k"] == 10
                && report["quality"]["ranking"]["at_k"][1]["k"] == 50
                && self.trials.len() == CASES.len().pow(2),
            "incomplete request study"
        );
        let mut met = BTreeMap::<_, Vec<_>>::new();
        for (t, (round, method, batch)) in self.trials.iter().zip(schedule()) {
            let mut raw: Raw =
                serde_json::from_str(&lines.next().context("missing request samples")??)?;
            ensure!(
                (t.round, t.method.as_str(), t.batch) == (round, method, batch)
                    && (raw.round, raw.method.as_str(), raw.batch) == (round, method, batch)
                    && t.threads == if method == "parallel" { 4 } else { 1 }
                    && t.calls == raw.ns.len()
                    && t.calls as u64 == rows * 32 / batch
                    && t.wall_seconds >= t.search_ns as f64 / 1e9
                    && t.peak_at_exit_bytes != Some(0)
                    && t.peak_rss_bytes != Some(0),
                "invalid request trial {round} {method} × {batch}"
            );
            let (search_ns, stats) = raw.summarize()?;
            ensure!(
                t.search_ns == search_ns && t.stats == stats,
                "request statistics differ"
            );
            // summarize sorted these durations in place. Include exact ties.
            let counts = deadlines_us
                .iter()
                .map(|&us| raw.ns.partition_point(|&ns| ns <= u64::from(us) * 1000))
                .collect();
            met.entry((method, batch)).or_default().push(counts);
        }
        ensure!(lines.next().is_none(), "extra request samples");
        let exit = self.has_exit_peaks();
        let mut summaries = Vec::new();
        for (method, batch) in CASES {
            let group = self
                .trials
                .iter()
                .filter(|t| t.method == method && t.batch == batch);
            let stat = |key: &str| -> Result<f64> {
                let mut values = group
                    .clone()
                    .map(|t| t.stats[key].as_f64().context("missing request metric"))
                    .collect::<Result<Vec<_>>>()?;
                Ok(median(&mut values))
            };
            let peaks = group
                .clone()
                .map(|t| {
                    let bytes = if exit {
                        t.peak_at_exit_bytes
                    } else {
                        t.peak_rss_bytes
                    };
                    bytes.map(|n| n as f64 / 1_048_576.)
                })
                .collect::<Option<Vec<_>>>();
            summaries.push(Summary {
                method,
                batch,
                p50_us: stat("p50_us")?,
                p95_us: stat("p95_us")?,
                p99_us: stat("p99_us")?,
                rows_per_second: stat("rows_per_second")?,
                peak_mib: peaks.map(|mut v| median(&mut v)),
                wall_seconds: median(&mut group.map(|t| t.wall_seconds).collect::<Vec<_>>()),
                calls_per_round: (rows * 32 / batch) as usize,
                on_time: met
                    .remove(&(method, batch))
                    .context("missing request case")?,
            });
        }
        Ok(summaries)
    }
}

fn measure(data: &Path) -> Result<PathBuf> {
    let bin = artifact("requests", &["--release", "--no-default-features"])?;
    let inputs = || -> Result<_> {
        Ok((
            digest(&data.join("catalog.csv"))?,
            digest(&data.join("events.csv"))?,
            digest(&bin)?,
        ))
    };
    let identities = inputs()?;
    let out = output_dir("requests.")?;
    println!("Saving request timings to {}", out.display());
    let samples = out.join("samples.jsonl.gz");
    let mut raw = GzEncoder::new(
        BufWriter::new(File::create_new(&samples)?),
        Compression::default(),
    );
    let mut reference = None;
    let mut trials = Vec::new();
    for (round, method, batch) in schedule() {
        let mut cmd = Command::new(&bin);
        cmd.arg("--data")
            .arg(data)
            .args(["--method", method, "--batch", &batch.to_string()]);
        let mut job = timed(&cmd, None, 0)?;
        let result = &mut job["result"];
        let report = result["report"].take();
        ensure!(
            result["method"] == method
                && result["batch"] == batch
                && reference.get_or_insert_with(|| report.clone()) == &report,
            "different window, graph, IDs, scores or quality at {round} {method} × {batch}"
        );
        let mut calls = Raw {
            round,
            method: method.into(),
            batch,
            ns: serde_json::from_value(result["ns"].take())?,
        };
        serde_json::to_writer(&mut raw, &calls)?;
        raw.write_all(b"\n")?;
        let (search_ns, stats) = calls.summarize()?;
        trials.push(Trial {
            round,
            method: calls.method,
            batch,
            calls: calls.ns.len(),
            search_ns,
            stats,
            threads: serde_json::from_value(result["threads"].take())?,
            peak_rss_bytes: result["peak_rss_bytes"].as_u64(),
            peak_at_exit_bytes: if cfg!(any(target_os = "macos", target_os = "linux")) {
                job["peak_rss_bytes"].as_u64()
            } else {
                None
            },
            wall_seconds: job["wall_seconds"]
                .as_f64()
                .context("missing process time")?,
        });
    }
    raw.finish()?.flush()?;
    ensure!(inputs()? == identities, "request inputs or worker changed");
    let (catalog_sha256, events_sha256, worker_sha256) = identities;
    let study = Study {
        catalog_sha256,
        events_sha256,
        worker_sha256,
        samples_sha256: digest(&samples)?,
        report: reference.context("no requests")?,
        trials,
    };
    serde_json::to_writer_pretty(File::create_new(out.join("study.json"))?, &study)?;
    Ok(out)
}

pub fn run(args: Args) -> Result<()> {
    let (study, path, samples) = if let Some(products) = args.archive {
        let data = Path::new("benchmarks/results");
        let [compact, expanded] = archived(data)?;
        let study = if products == "128" { compact } else { expanded };
        println!("Archived measurements · {products} products");
        (
            study,
            data.join(ARCHIVE),
            data.join(format!("native-requests-{products}.jsonl.gz")),
        )
    } else {
        let out = match args.from_run {
            Some(dir) => dir,
            None => measure(&args.directory)?,
        };
        let path = out.join("study.json");
        let study = document(&path)?;
        (study, path, out.join("samples.jsonl.gz"))
    };
    let summaries = study.verify(&samples, args.deadline_us.as_slice())?;
    let r = &study.report;
    let scores = &r["quality"]["ranking"]["at_k"];
    println!(
        "{} graph shoppers · {} incoming · recall@50 ↑ {:.2}% · NDCG@10 ↑ {:.4}",
        r["reference"]["rows"],
        r["queries"]["rows"],
        100. * scores[1]["recall"].as_f64().context("missing recall")?,
        scores[0]["ndcg"].as_f64().context("missing NDCG")?
    );
    println!(
        "Medians of 8 processes · µs per request ↓ · shoppers/s ↑ · peak RAM and process wall ↓"
    );
    if let Some(us) = args.deadline_us {
        println!("On time ↑ · complete requests ≤ {us} µs across all 8 rounds");
    }
    for s in summaries {
        let on_time = if args.deadline_us.is_some() {
            let calls = s.calls_per_round * s.on_time.len();
            let met = s.on_time.iter().map(|row| row[0]).sum::<usize>();
            let pct = 100. * met as f64 / calls as f64;
            // A rounded 100.00% would hide occasional slow requests.
            let rate = if met < calls && pct > 99.99 {
                ">99.99%".into()
            } else if met > 0 && pct < 0.01 {
                "<0.01%".into()
            } else {
                format!("{pct:.2}%")
            };
            format!(" · {met}/{calls} on time ({rate}) · {} late", calls - met)
        } else {
            String::new()
        };
        let peak = s
            .peak_mib
            .map_or("unavailable".into(), |m| format!("{m:.2} MiB"));
        println!(
            "{:>8} × {:>2} · p50 {:.2} · p95 {:.2} · p99 {:.2} · {:.0}/s · {peak} · {:.3} s{on_time}",
            s.method, s.batch, s.p50_us, s.p95_us, s.p99_us, s.rows_per_second, s.wall_seconds
        );
    }
    let calls = study.trials.iter().map(|t| t.calls).sum::<usize>();
    println!(
        "Verified {calls} timed requests from {} processes. {}",
        study.trials.len(),
        path.display()
    );
    Ok(())
}
