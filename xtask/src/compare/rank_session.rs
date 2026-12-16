//! One validation query at a time: public batch SDK + top_k vs RankSession.
mod collect;
pub(crate) mod ensemble;
pub(crate) mod inputs;
pub(crate) mod projection;

use super::{
    calls::{self, Events, Sample, builds::read, criteria},
    digest,
    paired::ranking::{Dataset, UniformPrefix, uniform_prefixes},
    valid_hash,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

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
    /// Replay the published measurements or a local run of this study.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS, conflicts_with="ranking")]
    archive: Option<PathBuf>,
    /// Print paired measurements, heap counters and recommendations as JSON.
    #[arg(long, requires = "archive", conflicts_with = "ranking")]
    json: bool,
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
    fn numeric_width(&self) -> usize {
        match self.dataset {
            Dataset::Retail | Dataset::Msweb => self.dataset.width(),
            Dataset::Restaurants => 0,
        }
    }

    fn output(&self, format: &str) -> serde_json::Value {
        json!({"content_sha256": self.content_sha256, "format": format, "top_sha256": self.top_sha256})
    }

    /// Independent of both SDK heap selectors. Use the validation export's
    /// finite f32 values, preserving row order for ties, including ±0.
    fn new(input: UniformPrefix) -> Self {
        Self::from_scores(
            &input,
            input.content_sha256.clone(),
            &input.queries,
            f32::to_le_bytes,
        )
    }

    // Preserve the original f32 fingerprints. Ensemble means must instead
    // keep their f64 precision through both the stable sort and the digest.
    fn from_scores<T: Copy + PartialOrd, const N: usize>(
        input: &UniformPrefix,
        content_sha256: String,
        queries: &[Vec<T>],
        encode: fn(T) -> [u8; N],
    ) -> Self {
        let mut top = Sha256::new();
        let mut full = Sha256::new();
        let mut hits = 0;
        for query in queries {
            let mut order: Vec<_> = query.iter().copied().enumerate().collect();
            order.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("finite archived scores"));
            let n = 10.min(order.len());
            hits += n;
            for (hash, list) in [(&mut top, &order[..n]), (&mut full, order.as_slice())] {
                hash.update((list.len() as u32).to_le_bytes());
                for &(i, score) in list {
                    hash.update((i as u32).to_le_bytes());
                    hash.update(encode(score));
                }
            }
        }
        Self {
            dataset: input.dataset,
            queries: queries.len(),
            candidates: queries.iter().map(Vec::len).sum(),
            hits,
            passes: if input.dataset == Dataset::Restaurants {
                512
            } else {
                32
            },
            content_sha256,
            validation_sha256: input.validation_sha256.clone(),
            prefix_sha256: input.prefix_sha256.clone(),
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
        // The original studies used dense scratch. A fresh session can
        // skip categorical slots even when replaying the same model.
        self.check_widths(plan, format, &[plan.dataset.width(), plan.numeric_width()])
    }

    fn check_widths(&self, plan: &Plan, format: &str, widths: &[usize]) -> Result<()> {
        self.check_response(plan, format)?;
        // v1 reserves one input and two width-16 f32 rows, plus ten
        // (f64,u64) heap slots and ten (f64,usize) results. A 32-bit
        // target may lay out the latter in 12 rather than 16 bytes.
        ensure!(
            widths.iter().any(|&width| {
                let scratch = 4 * (width + 2 * 16);
                [12, 16]
                    .map(|n| scratch + 10 * (16 + n))
                    .contains(&self.buffer_bytes)
            }),
            "unexpected ranking session capacity"
        );
        Ok(())
    }

    fn check_response(&self, plan: &Plan, format: &str) -> Result<()> {
        let a = &self.batch;
        ensure!(
            self.format == format
                && self.queries == plan.queries
                && self.content_sha256 == plan.content_sha256
                && self.top_sha256 == plan.top_sha256
                && self.full_sha256 == plan.full_sha256,
            "changed model, queries, ranked scores or indices"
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

impl Workload {
    fn summary(self, p: &Plan, format: &'static str) -> Result<Summary> {
        ensure!(self.format == format, "changed format order");
        let stats = calls::analyze(
            &self.throughput,
            &self.latency,
            &MODES,
            p.queries * p.passes,
            [None, Some(self.allocations.buffer_bytes)],
        )
        .with_context(|| format!("{} · {format}", p.dataset.title()))?;
        Ok(Summary {
            dataset: p.dataset,
            format,
            queries: p.queries,
            candidates: p.candidates,
            hits: p.hits,
            batch: self.allocations.batch,
            session: self.allocations.session,
            stats,
        })
    }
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
    session: Events,
    pub stats: calls::Summary,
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
        s.print(MODES, "query", "queries");
        println!(
            "  allocations/resizes/frees per pass: {}/{}/{} ({} bytes) → 0/0/0 · {} retained bytes",
            self.batch.allocations,
            self.batch.reallocations,
            self.batch.frees,
            self.batch.allocated_bytes,
            s.buffers
        );
        s.print_resolution();
    }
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
                retained.replace(bytes).is_none_or(|prev| prev == bytes),
                "changed session capacity"
            );
            w.allocations.check(&p, format)?;
            summaries.push(w.summary(&p, format)?);
        }
    }
    Ok(summaries)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect::measure(&args.ranking.context("missing --ranking")?)?,
    };
    report("rank-session", PLAN, "dense", &summaries(&dir)?, args.json)
}

fn report(
    name: &str,
    protocol: &str,
    primary: &str,
    studies: &[Summary],
    as_json: bool,
) -> Result<()> {
    if as_json {
        return calls::print_json(
            name,
            protocol,
            MODES,
            None,
            studies.iter().map(|s| {
                json!({
                    "dataset": s.dataset, "format": s.format, "calls_per_probe": s.queries,
                    "primary": s.dataset == Dataset::Retail && s.format == primary,
                    "candidates_per_pass": s.candidates, "hits_per_pass": s.hits,
                    "heap": [s.batch, s.session], "recommend_session": s.recommended(),
                    "metrics": s.stats.report("queries_per_second", 2),
                })
            }),
        );
    }
    println!("Batch → session · six pairs · time and RAM ↓ · queries/s ↑");
    for s in studies {
        s.print();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use calls::Reading;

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
