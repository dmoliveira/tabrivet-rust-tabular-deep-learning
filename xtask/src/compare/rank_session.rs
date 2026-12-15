//! One validation query at a time: public batch SDK + top_k vs RankSession.
mod collect;
pub(crate) mod projection;

use super::{
    calls::{self, Events, Reading, Sample, middle_sum},
    digest,
    paired::ranking::{Dataset, UniformPrefix, uniform_prefixes},
    valid_hash,
};
use anyhow::{Context, Result, ensure};
use flate2::read::MultiGzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
};

const PROTOCOL: &str = "benchmarks/rank-session-protocol.md";
const PLAN: &str = "10bce2d15ea5f52755c7565f69a32410b61b1c25ca67e4badc212d2f67c48d3d";
const RESULTS: &str = "benchmarks/results";
const FILE: &str = "native-rank-session.json.gz";
const AUDITED: &str = "602256fb98f37c9ed6e91bb98d7a9202d90d8c88737459958292731866501305";
const MODES: [&str; 2] = ["batch", "session"];
const FORMATS: [&str; 4] = ["dense", "rows", "csr", "embeddings"];

#[derive(clap::Args)]
pub struct Args {
    /// A complete local `cargo xtask rank-weighting` run (native fits suffice).
    #[arg(long, required_unless_present = "archive")]
    ranking: Option<PathBuf>,
    /// Replay the published measurements or a local rank-session run.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with="ranking")]
    archive: Option<PathBuf>,
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Plan {
    dataset: Dataset,
    queries: usize,
    candidates: usize,
    hits: usize,
    passes: usize,
    content_sha256: String,
    validation_sha256: String,
    prefix_sha256: String,
    top_sha256: String,
    full_sha256: String,
}

impl Plan {
    /// Independent of both SDK heap selectors. Use the validation export's
    /// finite f32 values, preserving row order for ties, including ±0.
    fn new(input: UniformPrefix) -> Self {
        let mut top = Sha256::new();
        let mut full = Sha256::new();
        let mut hits = 0;
        for query in &input.queries {
            let mut order: Vec<_> = query.iter().copied().enumerate().collect();
            order.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("finite archived scores"));
            let n = 10.min(order.len());
            hits += n;
            for (hash, list) in [(&mut top, &order[..n]), (&mut full, order.as_slice())] {
                hash.update((list.len() as u32).to_le_bytes());
                for &(i, score) in list {
                    hash.update((i as u32).to_le_bytes());
                    hash.update(score.to_le_bytes());
                }
            }
        }
        Self {
            dataset: input.dataset,
            queries: input.queries.len(),
            candidates: input.queries.iter().map(Vec::len).sum(),
            hits,
            passes: if input.dataset == Dataset::Restaurants {
                512
            } else {
                32
            },
            content_sha256: input.content_sha256,
            validation_sha256: input.validation_sha256,
            prefix_sha256: input.prefix_sha256,
            top_sha256: hex::encode(top.finalize()),
            full_sha256: hex::encode(full.finalize()),
        }
    }
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Allocation {
    format: String,
    queries: usize,
    content_sha256: String,
    top_sha256: String,
    full_sha256: String,
    buffer_bytes: usize,
    batch: Events,
    session: Events,
}

impl Allocation {
    fn check(&self, plan: &Plan, format: &str) -> Result<()> {
        let a = &self.batch;
        ensure!(
            self.format == format
                && self.queries == plan.queries
                && self.content_sha256 == plan.content_sha256
                && self.top_sha256 == plan.top_sha256
                && self.full_sha256 == plan.full_sha256,
            "changed model, queries, ranked scores or indices"
        );
        // v1 reserves one input and two width-16 f32 rows, plus ten
        // (f64,u64) heap slots and ten (f64,usize) results. A 32-bit
        // target may lay out the latter in 12 rather than 16 bytes.
        let scratch = 4 * (plan.dataset.width() + 2 * 16);
        ensure!(
            [12, 16]
                .map(|n| scratch + 10 * (16 + n))
                .contains(&self.buffer_bytes),
            "unexpected ranking session capacity"
        );
        ensure!(
            a.allocations >= self.queries as u64
                && a.frees == a.allocations
                && a.allocated_bytes >= a.allocations
                && a.freed_bytes == a.allocated_bytes
                && self.session == Events::default(),
            "inconsistent batch totals or warmed session allocated"
        );
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Workload {
    format: String,
    allocations: Allocation,
    throughput: Vec<Sample>,
    latency: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Experiment {
    plan: Plan,
    model_file_sha256: String,
    workloads: Vec<Workload>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    version: u8,
    protocol_sha256: String,
    worker_sha256: String,
    allocation_worker_sha256: String,
    experiments: Vec<Experiment>,
}

pub(super) struct Summary {
    pub dataset: Dataset,
    pub format: &'static str,
    pub queries: usize,
    pub candidates: usize,
    pub hits: usize,
    pub batch: Events,
    pub stats: calls::Summary,
}

struct Criteria {
    faster: bool,
    regression: bool,
    tail_ok: bool,
    peak_ok: bool,
}

impl Criteria {
    fn met(&self) -> bool {
        self.faster && self.tail_ok && self.peak_ok
    }
}

fn criteria(rounds: &[[Reading; 2]; 6], reduction_percent: i128) -> Criteria {
    // Every pair has the same number of queries. Compare the integer
    // elapsed times directly; a float conversion can round exactly 2% down.
    let peaks = rounds.map(|[a, b]| Some(i128::from(b.peak_bytes?) - i128::from(a.peak_bytes?)));
    let base = middle_sum(rounds.map(|[a, _]| i128::from(a.elapsed_ns)));
    let warm = rounds.map(|[a, b]| i128::from(b.elapsed_ns) - i128::from(a.elapsed_ns));
    let tail = rounds.map(|[a, b]| i128::from(b.latency_ns[2]) - i128::from(a.latency_ns[2]));
    let change = 100 * middle_sum(warm);
    Criteria {
        faster: warm.iter().filter(|&&d| d < 0).count() >= 5 && change <= -reduction_percent * base,
        regression: change > 2 * base,
        tail_ok: 20 * middle_sum(tail)
            <= middle_sum(rounds.map(|[a, _]| i128::from(a.latency_ns[2]))),
        peak_ok: peaks.iter().all(Option::is_some)
            && middle_sum(peaks.map(Option::unwrap)) <= 2 * 1_048_576,
    }
}

impl Summary {
    pub fn recommended(&self) -> bool {
        criteria(&self.stats.rounds, 2).met()
    }

    fn print(&self) {
        let s = &self.stats;
        println!(
            "{} · {} · {} queries / {} candidates / {} hits per pass · {} calls/trial · {}",
            self.dataset.title(),
            self.format,
            self.queries,
            self.candidates,
            self.hits,
            s.calls,
            if self.recommended() {
                "recommend session for speed"
            } else {
                "speed criteria not met"
            }
        );
        print_queries(s, MODES);
        print_startup(s);
        println!(
            "  allocations/resizes/frees per pass: {}/{}/{} ({} bytes) → 0/0/0 · {} retained bytes",
            self.batch.allocations,
            self.batch.reallocations,
            self.batch.frees,
            self.batch.allocated_bytes,
            s.buffers
        );
        print_resolution(s);
    }
}

fn print_startup(s: &calls::Summary) {
    println!(
        "  load {:.1} → {:.1} µs · session setup {} ns · first {} → {} ns",
        s.load_us[0],
        s.load_us[1],
        s.setup(),
        s.first_ns[0],
        s.first_ns[1]
    );
}

fn print_queries(s: &calls::Summary, modes: [&str; 2]) {
    let [a, b] = s.mean_ns();
    let [lo, hi] = s.range_ns;
    println!(
        "  {a:.1} → {b:.1} ns/query · paired Δ {:+.1} ns ({:+.2}%, {}/6 faster) · range {lo:+.1} to {hi:+.1} ns",
        s.delta_ns(),
        s.change_percent(),
        s.time.faster
    );
    let peak = |mib: Option<f64>| {
        mib.map_or_else(
            || "—".into(),
            |x| format!("{} bytes ({x:.3} MiB)", x * 1_048_576.),
        )
    };
    for (i, mode) in modes.iter().enumerate() {
        let [p50, p95, p99] = s.latency_ns[i];
        let t = [&s.time.previous, &s.time.current][i];
        println!(
            "  {mode}: {:.0} queries/s · p50/95/99 {p50}/{p95}/{p99} ns · wall {:.3} ms · peak {}",
            s.calls_per_second[i],
            t.wall_ms,
            peak(t.peak_mib)
        );
    }
    println!(
        "  paired Δ p99 {:+.1} ns ({}/6 faster) · wall {:+.3} ms ({}/6 faster) · peak {}",
        s.p99_delta_ns,
        s.p99_faster,
        s.time.paired_wall_ms,
        s.time.wall_faster,
        peak(s.time.paired_peak_mib)
    );
}

fn print_resolution(s: &calls::Summary) {
    if s.zero_ticks != [0, 0] {
        println!(
            "  calls below clock resolution: {} → {} of {} per side",
            s.zero_ticks[0],
            s.zero_ticks[1],
            s.calls * 6
        );
    }
}

fn read<T: serde::de::DeserializeOwned>(dir: &Path, name: &str, audited: &str) -> Result<T> {
    let file = dir.join(name);
    if dir == Path::new(RESULTS) {
        ensure!(digest(&file)? == audited, "changed {name}");
    }
    let mut reader = BufReader::new(MultiGzDecoder::new(File::open(file)?)).take(32 << 20);
    let study = serde_json::from_reader(&mut reader)?;
    ensure!(reader.limit() > 0, "oversized ranking study");
    Ok(study)
}

pub(super) fn summaries(dir: &Path) -> Result<Vec<Summary>> {
    let study: Study = read(dir, FILE, AUDITED)?;
    let prefixes = uniform_prefixes()?;
    ensure!(
        study.version == 1
            && study.protocol_sha256 == PLAN
            && digest(Path::new(PROTOCOL))? == PLAN
            && valid_hash(&study.worker_sha256)
            && valid_hash(&study.allocation_worker_sha256)
            && study.worker_sha256 != study.allocation_worker_sha256
            && study.experiments.len() == prefixes.len(),
        "invalid ranking session study"
    );
    let mut summaries = Vec::new();
    for (ex, prefix) in study.experiments.into_iter().zip(prefixes) {
        let p = Plan::new(prefix);
        ensure!(
            ex.plan == p
                && valid_hash(&ex.model_file_sha256)
                && ex.workloads.len() == FORMATS.len(),
            "unexpected ranking inputs for {:?}",
            p.dataset
        );
        let mut retained = None;
        for (w, format) in ex.workloads.into_iter().zip(FORMATS) {
            let bytes = w.allocations.buffer_bytes;
            ensure!(
                w.format == format && retained.replace(bytes).is_none_or(|prev| prev == bytes),
                "changed format order or session capacity"
            );
            w.allocations.check(&p, format)?;
            let stats = calls::analyze(
                &w.throughput,
                &w.latency,
                &MODES,
                p.queries * p.passes,
                [None, Some(bytes)],
            )
            .with_context(|| format!("{} · {format}", p.dataset.title()))?;
            summaries.push(Summary {
                dataset: p.dataset,
                format,
                queries: p.queries,
                candidates: p.candidates,
                hits: p.hits,
                batch: w.allocations.batch,
                stats,
            });
        }
    }
    Ok(summaries)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect::measure(&args.ranking.context("missing --ranking")?)?,
    };
    let studies = summaries(&dir)?;
    println!("Batch → session · six pairs · time and RAM ↓ · queries/s ↑");
    for s in studies {
        s.print();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_limits_are_inclusive_down_to_one_tick_and_one_byte() {
        let batch = Reading {
            elapsed_ns: 40_000_000,
            latency_ns: [1000, 2000, 10_000],
            peak_bytes: Some(4 << 20),
            ..Reading::default()
        };
        let session = Reading {
            elapsed_ns: 39_200_000,
            latency_ns: [1000, 2000, 10_500],
            peak_bytes: Some(5 << 20),
            ..Reading::default()
        };
        let passes = |s| criteria(&[[batch, s]; 6], 2).met();
        assert!(passes(session));
        assert!(!passes(Reading {
            elapsed_ns: 39_200_001,
            ..session
        }));
        assert!(!passes(Reading {
            latency_ns: [1000, 2000, 10_501],
            ..session
        }));
        assert!(!passes(Reading {
            peak_bytes: Some((5 << 20) + 1),
            ..session
        }));
        let mut rounds = [[batch, session]; 6];
        rounds[0][1] = batch;
        assert!(criteria(&rounds, 2).met());
        rounds[1][1] = batch;
        assert!(!criteria(&rounds, 2).met());
        rounds[1][1] = Reading {
            peak_bytes: None,
            ..session
        };
        assert!(!criteria(&rounds, 2).met());
    }

    #[test]
    fn projection_limits_use_paired_changes_even_when_the_medians_are_equal() {
        // Five rounds improve by exactly 5% of the old median. The sixth
        // crosses the median and masks the change if we subtract medians.
        let mut rounds = [90, 95, 100, 100, 110, 115].map(|elapsed_ns| {
            let before = Reading {
                elapsed_ns,
                ..Reading::default()
            };
            [
                before,
                Reading {
                    elapsed_ns: elapsed_ns - 5,
                    ..before
                },
            ]
        });
        rounds[0][1].elapsed_ns = 120;
        assert!(criteria(&rounds, 5).faster);
        rounds[1][1].elapsed_ns += 1;
        rounds[2][1].elapsed_ns += 1;
        assert!(!criteria(&rounds, 5).faster);

        let base = Reading {
            elapsed_ns: 100,
            ..Reading::default()
        };
        let regresses =
            |elapsed_ns| criteria(&[[base, Reading { elapsed_ns, ..base }]; 6], 5).regression;
        assert!(!regresses(102));
        assert!(regresses(103));
    }
}
