//! Single-message calls on the published sparse text models. Each sample
//! retains its process boundary; the two clocks are never pooled.
mod collect;
mod verify;

use super::{
    RESULTS,
    sources::{Case, studies},
};
use crate::compare::trials::{Comparison, Trial, format_mib};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

const MODES: [&str; 2] = ["owned", "session"];
const FILE: &str = "native-text-calls.json.gz";
const PROTOCOL: &str = "benchmarks/text-calls-protocol.md";
const PLAN: &str = "740967bcb705df07a89f08137a271982f554d5c841373eb1b4209227be9f56c2";
const AUDITED: &str = "9b702838e9cc528334ced495f84171b8324af9266287adb598ab274d56e6aa53";
// Additional views of the exact per-process histograms. Equality is on time.
pub(in crate::compare) const DEADLINES_NS: [u64; 9] =
    [250, 500, 750, 1000, 1500, 2000, 3000, 5000, 10000];

#[derive(clap::Args)]
pub struct Args {
    /// Local `cargo xtask sentiment` run with both seed-42 model pairs.
    #[arg(long, required_unless_present = "archive")]
    sentiment: Option<PathBuf>,
    /// Local `cargo xtask topics` run with the June validation CSV.
    #[arg(long, required_unless_present = "archive")]
    topics: Option<PathBuf>,
    /// Check published timings offline or replay a local comparison.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with_all=["sentiment","topics"])]
    archive: Option<PathBuf>,
}

fn workloads() -> Result<Vec<(&'static str, Case)>> {
    let mut cases = Vec::new();
    for (logistic, relu) in studies("logistic")?.into_iter().zip(studies("relu32")?) {
        cases.push(("logistic", logistic));
        cases.push(("relu32", relu));
    }
    Ok(cases)
}

fn passes(case: &Case) -> usize {
    if case.name == "news" { 2 } else { 256 }
}

#[derive(Serialize, Deserialize, Default, PartialEq)]
struct Events {
    allocations: u64,
    reallocations: u64,
    frees: u64,
    allocated_bytes: u64,
    freed_bytes: u64,
}

#[derive(Serialize, Deserialize)]
struct Counts {
    calls: usize,
    owned: Events,
    session: Events,
}

#[derive(Serialize, Deserialize)]
struct Allocation {
    content_sha256: String,
    buffer_bytes: usize,
    ascii: Counts,
    non_ascii: Counts,
    all: Counts,
}

#[derive(Serialize, Deserialize)]
struct Timing {
    load_ns: u64,
    setup_ns: Option<u64>,
    first_ns: u64,
    buffer_bytes: Option<usize>,
    calls: usize,
    elapsed_ns: u64,
    /// Empty for throughput. Otherwise exact [nanoseconds, frequency] pairs.
    bins: Vec<[u64; 2]>,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    trial: Trial,
    timing: Timing,
}

#[derive(Serialize, Deserialize)]
struct Workload {
    method: String,
    case: Case,
    passes: usize,
    model_file_sha256: String,
    bits_sha256: String,
    allocations: Allocation,
    throughput: Vec<Sample>,
    latency: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    protocol_sha256: String,
    worker_sha256: String,
    allocation_worker_sha256: String,
    workloads: Vec<Workload>,
}

pub(in crate::compare) struct Summary {
    pub title: &'static str,
    pub rows: usize,
    pub calls: usize,
    pub time: Comparison,
    pub calls_per_second: [f64; 2],
    pub range_ns: [f64; 2],
    pub latency_ns: [[f64; 3]; 2],
    pub p99_delta_ns: f64,
    pub p99_faster: usize,
    /// For each mode and measured round, completions by each deadline.
    pub on_time: [Vec<[u64; DEADLINES_NS.len()]>; 2],
    pub load_us: [f64; 2],
    pub first_ns: [f64; 2],
    pub setup_ns: f64,
    pub buffers: usize,
    pub non_ascii: usize,
    pub allocations: [u64; 2],
    pub resizes: [u64; 2],
    pub allocated_bytes: [u64; 2],
}

impl Summary {
    pub fn mean_ns(&self) -> [f64; 2] {
        [
            self.time.previous.operation_ms,
            self.time.current.operation_ms,
        ]
        .map(|ms| ms * 1e6 / self.calls as f64)
    }
    pub fn delta_ns(&self) -> f64 {
        self.time.paired_ms * 1e6 / self.calls as f64
    }
}

pub(in crate::compare) use verify::summaries;

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect::measure(&args)?,
    };
    println!("Owned → session · six pairs · lower times, allocation counts and peaks are better");
    for s in summaries(&dir)? {
        let [a, b] = s.mean_ns();
        println!(
            "{} · {} calls per trial · {a:.1} → {b:.1} ns/call · paired {:+.1} ns ({}/6 faster)",
            s.title,
            s.calls,
            s.delta_ns(),
            s.time.faster
        );
        for (i, mode) in MODES.iter().enumerate() {
            let [p50, p95, p99] = s.latency_ns[i];
            let t = [&s.time.previous, &s.time.current][i];
            println!(
                "  {mode}: {:.0} calls/s · p50/95/99 {p50}/{p95}/{p99} ns · wall {:.2} ms · peak {} MiB · {} allocations, {} resizes ({} bytes) per {} messages",
                s.calls_per_second[i],
                t.wall_ms,
                format_mib(t.peak_mib),
                s.allocations[i],
                s.resizes[i],
                s.allocated_bytes[i],
                s.rows
            );
        }
        println!(
            "  paired range {:+.1} to {:+.1} ns · load {:.1} → {:.1} µs · setup {} ns · first {} → {} ns · {} retained bytes · {} non-ASCII messages",
            s.range_ns[0],
            s.range_ns[1],
            s.load_us[0],
            s.load_us[1],
            s.setup_ns,
            s.first_ns[0],
            s.first_ns[1],
            s.buffers,
            s.non_ascii
        );
        println!(
            "  paired p99 {:+.1} ns ({}/6 faster) · wall {:+.2} ms ({}/6 faster) · peak {} MiB",
            s.p99_delta_ns,
            s.p99_faster,
            s.time.paired_wall_ms,
            s.time.wall_faster,
            s.time
                .paired_peak_mib
                .map_or_else(|| "—".into(), |v| format!("{v:+.3}"))
        );
    }
    Ok(())
}
