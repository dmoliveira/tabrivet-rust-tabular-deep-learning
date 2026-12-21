//! Three implementations of BM25 on the original same-story task. Only
//! fresh runs build the separate, locked benchmark package.
mod collect;
mod costs;

use super::{
    Answers, RESULTS, Window, atlas, builds, digest, fingerprint, inputs, quality, sha256,
    valid_hash,
};
use anyhow::{Context, Result, ensure};
use costs::Batch;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const FILE: &str = "native-story-engines.json.gz";
const AUDITED: &str = "7e23ca934163e659e6cc92a156a9ce7c82d6f7212182ef323a1de7211175f1e4";
const PROTOCOL: &str = "272070ef317a1e05730c59d36233bf0bfbec66b4951e4ccca7bf6ef8b2edc8b3";
// The archived plan binds the version of the local TabRivet path dependency too.
const ARCHIVED_LOCK: &str = "3a935239ac451b4c5635e0864d33ac1bbba3704fc9c878c10f4e246f19cd2a2b";
const LOCK: &str = "36900e4d8534133577e089bc3aeba8361e13e8988b71a2f67fea13dea215b59d";
const ISOLATION: &str = "2b0fea4a093d012e741542c11f587d25f94279d9dd9cef3169f81ccaba9a847d";
const ENGINES: [&str; 3] = ["tabrivet", "tantivy", "bm25"];
// Warm-up, then the six orders frozen in story-engines-protocol.md.
const ORDERS: [[usize; 3]; 7] = [
    [0, 1, 2],
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [0, 2, 1],
    [2, 1, 0],
    [1, 0, 2],
];
const BATCH: usize = 256;
const QUERIES: [&str; 2] = [
    "bcfce0afbcec2eeca2410f5473fc61490d499d297f64c710a02295a6842f25f9",
    "d49949e8a92da2ba8888be37e07bb14364f41ae233da400645f8495775af8235",
];
// Catalog occurrences, distinct words in the union with the queries,
// and catalog lengths rounded by Tantivy's single-byte length encoding.
const WORDS: [(usize, usize, usize); 2] = [(513406, 22485, 0), (614879, 25298, 0)];

#[derive(clap::Args)]
pub struct Args {
    /// Prepared News directory. Fresh comparisons require Unix ps.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive", value_parser = crate::datasets::input_path())]
    news: Option<PathBuf>,
    /// Replay both windows offline without building external engines.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include all cutoffs, agreement, measurements and input digests.
    #[arg(long, requires = "archive", conflicts_with = "news")]
    json: bool,
}

fn plan(lock: &str) -> Value {
    json!({
        "version":1, "protocol_sha256":PROTOCOL, "story_search_sha256":super::AUDITED,
        "build_guard_sha256":ISOLATION, "lock_sha256":lock, "engines":ENGINES,
        "versions":{"tantivy":"0.27.0","bm25":"2.3.2"}, "workers":1, "release":true,
        "default_features":false, "top_k":10, "k1":1.2, "b":0.75,
        "splits":["validation","test"], "batch":BATCH, "batch_sha256":QUERIES,
        "order":ORDERS, "primary":["test","ndcg_at_10"]
    })
}

fn positions(queries: usize) -> impl Iterator<Item = usize> {
    (0..BATCH).map(move |j| (2 * j + 1) * queries / (2 * BATCH))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    plan: Value,
    worker_sha256: String,
    cases: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    split: String,
    catalog_sha256: String,
    queries_sha256: String,
    batch_sha256: String,
    results: [Export; 3],
    observations: Vec<Observation>,
    sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Export {
    report: Value,
    csv_sha256: String,
    answers: Answers,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    round: usize,
    process: atlas::Timing,
    report: Clock,
    csv_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Clock {
    engine: String,
    build_ns: u64,
    query_export_ns: u64,
    documents: usize,
    queries: usize,
    matches: usize,
    #[serde(deserialize_with = "Option::deserialize")]
    peak_rss_bytes: Option<u64>,
}

impl Study {
    fn binding(&self, case: &Case) -> Result<String> {
        let key = (
            &self.plan,
            &self.worker_sha256,
            &case.split,
            &case.catalog_sha256,
            &case.queries_sha256,
            &case.batch_sha256,
            &case.results,
            &case.observations,
        );
        sha256(serde_json::to_vec(&key)?.as_slice())
    }
}

impl Case {
    // Construct the reference timed CSV from each engine's *full* answers.
    // Only TabRivet must match the historical BM25 score bits.
    fn batches(&self, window: &Window, i: usize) -> Result<[Batch; 3]> {
        let queries = window.answers[1].len();
        let documents = window.stories.len() - queries;
        ensure!(
            self.split == window.split
                && self.catalog_sha256 == window.catalog_sha256
                && self.queries_sha256 == window.queries_sha256
                && self.batch_sha256 == QUERIES[i],
            "different split, catalog or query sample"
        );
        let prior = &window.layout;
        let stats = self.results.each_ref().map(|r| &r.report["diagnostics"]);
        let (tokens, union, rounded) = WORDS[i];
        ensure!(
            stats
                .iter()
                .all(|d| d["tokens"] == tokens && d["terms"] == prior.terms)
                && stats[0]["postings"] == prior.postings
                && stats[1]["rounded_lengths"] == rounded
                && stats[1]["directory_bytes"].as_u64().is_some_and(|n| n > 0)
                && stats[2]["union_terms"] == union
                && stats[0]["index_bytes"] == window.export(i + 1, 1)?.1["index_bytes"],
            "different vocabulary, token count or index layout"
        );
        ensure!(
            self.results[0].answers == window.answers[1],
            "different TabRivet BM25 answers"
        );
        let check = |arm: usize| -> Result<Batch> {
            let result = &self.results[arm];
            let engine = ENGINES[arm];
            ensure!(result.answers.len() == queries, "missing {engine} answers");
            let full = fingerprint(result.answers.iter(), documents)?;
            ensure!(
                result.csv_sha256 == full.csv_sha256
                    && result.report
                        == json!({
                            "engine":engine,"documents":documents,"queries":queries,
                            "matches":full.matches,"diagnostics":stats[arm]
                        }),
                "different {engine} export"
            );
            let batch = fingerprint(positions(queries).map(|q| &result.answers[q]), documents)?;
            Ok(Batch {
                documents,
                matches: batch.matches,
                csv_sha256: batch.csv_sha256,
            })
        };
        Ok([check(0)?, check(1)?, check(2)?])
    }

    fn report(&self, window: &Window, batch: &[Batch; 3]) -> Result<Value> {
        let answers = self.results.each_ref().map(|r| &r.answers);
        let (mut report, comparisons) = quality::compare(&window.stories, answers, ENGINES)?;
        report["split"] = json!(self.split);
        report["catalog_sha256"] = json!(self.catalog_sha256);
        report["queries_sha256"] = json!(self.queries_sha256);
        report["batch_sha256"] = json!(self.batch_sha256);
        report["sha256"] = json!(self.sha256);
        report["costs"] = costs::summary(&self.observations, batch)?;
        report["observations"] = json!(self.observations);
        for (arm, mut pair) in (1..ENGINES.len()).zip(comparisons) {
            let engine = ENGINES[arm];
            let mut counts = agreement(answers[0], answers[arm]);
            counts["win_tie_loss"] = json!(pair.win_tie_loss);
            counts["ndcg_at_10_delta"] = json!(pair.ndcg_at_10_delta);
            report["agreement"][engine] = counts;
            for example in pair.examples.iter_mut().filter(|e| e.is_object()) {
                let q = example["query_index"]
                    .as_u64()
                    .context("missing query ID")? as usize;
                // Preserve the shortest round-tripping f32 decimals in the viewer.
                example["scores"] = json!(answers.map(|a| {
                    a[q].iter()
                        .map(|&(_, bits)| f32::from_bits(bits).to_string())
                        .collect::<Vec<_>>()
                }));
            }
            report["examples"][engine] = json!(pair.examples);
        }
        for (arm, engine) in ENGINES.into_iter().enumerate() {
            let s = &mut report["quality"][engine];
            let r = &self.results[arm];
            s["matches"] = r.report["matches"].clone();
            s["empty_lists"] = json!(r.answers.iter().filter(|a| a.is_empty()).count());
            s["full_lists"] = json!(r.answers.iter().filter(|a| a.len() == 10).count());
            s["csv_sha256"] = json!(r.csv_sha256);
            s["diagnostics"] = r.report["diagnostics"].clone();
            s["batch_csv_sha256"] = json!(batch[arm].csv_sha256);
        }
        Ok(report)
    }
}

// Every query contributes to agreement, even without a same-story title.
fn agreement(a: &Answers, b: &Answers) -> Value {
    let (mut ordered, mut sets, mut first, mut empty) = (0usize, 0usize, 0usize, 0usize);
    let (mut ids, mut bits, mut slots) = (0usize, 0usize, 0usize);
    for (x, y) in a.iter().zip(b) {
        let same = x.iter().map(|p| p.0).eq(y.iter().map(|p| p.0));
        ordered += usize::from(same);
        // The export check already rejected duplicates and lists longer than ten.
        sets += usize::from(
            same || x.len() == y.len() && x.iter().all(|p| y.iter().any(|q| q.0 == p.0)),
        );
        empty += usize::from(x.is_empty() && y.is_empty());
        first += usize::from(x.first().zip(y.first()).is_some_and(|(p, q)| p.0 == q.0));
        slots += x.len().max(y.len());
        for (left, right) in x.iter().zip(y) {
            ids += usize::from(left.0 == right.0);
            bits += usize::from(left == right);
        }
    }
    json!({"ordered_lists":ordered,"same_sets":sets,"first_choices":first+empty,
        "first_ids":first,"both_empty":empty,"same_id_ranks":ids,
        "same_score_ranks":bits,"slots":slots})
}

fn original(prior: &super::topics::Study) -> Result<super::Study> {
    ensure!(
        digest(Path::new("benchmarks/story-engines-protocol.md"))? == PROTOCOL
            && digest(Path::new("benchmarks/story-filter-isolation.md"))? == ISOLATION
            && digest(Path::new("benchmarks/engines/Cargo.lock"))? == LOCK,
        "changed engine comparison inputs"
    );
    let study: super::Study = builds::read(Path::new(RESULTS), super::FILE, super::AUDITED)?;
    ensure!(study.build.plan == super::plan() && study.records.len() == 2);
    for (i, record) in study.records.iter().enumerate() {
        record
            .window
            .check_source(i + 1, &prior.inputs[&record.window.split])?;
    }
    Ok(study)
}

pub(in crate::compare) fn replay(dir: &Path) -> Result<Value> {
    let source = original(&inputs()?)?;
    let study: Study = builds::read(dir, FILE, AUDITED)?;
    // `builds::read` checks the published directory. Recognize byte-identical
    // copies elsewhere, without accepting the old lock for a new collection.
    let lock = if dir == Path::new(RESULTS) || digest(&dir.join(FILE))? == AUDITED {
        ARCHIVED_LOCK
    } else {
        LOCK
    };
    ensure!(
        study.plan == plan(lock) && valid_hash(&study.worker_sha256) && study.cases.len() == 2,
        "changed study plan, worker or window count"
    );
    let mut cases = Vec::new();
    for (i, case) in study.cases.iter().enumerate() {
        ensure!(
            study.binding(case)? == case.sha256,
            "changed engine case binding"
        );
        let window = &source.records[i].window;
        let batch = case.batches(window, i)?;
        cases.push(case.report(window, &batch)?);
    }
    Ok(json!({"plan":study.plan,"worker_sha256":study.worker_sha256,"cases":cases}))
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect::run(&args.news.context("--news is required")?)?,
    };
    let report = replay(&dir)?;
    if args.json {
        println!("{report:#}");
        return Ok(());
    }
    for case in report["cases"].as_array().context("missing cases")? {
        println!(
            "{} · {} catalog · {} queries · {} skipped for quality",
            case["split"], case["catalog"], case["queries"], case["skipped"]
        );
        for name in ENGINES {
            let q = &case["quality"][name];
            println!(
                "  {name}: NDCG@10 ↑ {} · equal story ↑ {} · {} matches",
                q["at_k"][3]["ndcg"], q["equal_story_ndcg_at_10"], q["matches"]
            );
            if name == ENGINES[0] {
                continue;
            }
            let a = &case["agreement"][name];
            println!(
                "    vs TabRivet: {} same first IDs, {} both empty, {} identical ID lists · W/T/L {}",
                a["first_ids"], a["both_empty"], a["ordered_lists"], a["win_tie_loss"]
            );
            println!("  {name} → TabRivet · build + {BATCH} queries and export");
            for key in [
                "operation_ms",
                "build_ms",
                "query_export_ms",
                "wall_ms",
                "peak_bytes",
                "peak_mib",
            ] {
                let v = &case["costs"][name][key];
                if v.is_null() {
                    println!("    {key} ↓ unavailable");
                } else {
                    println!(
                        "    {key} ↓ {:.3} → {:.3} · paired Δ {:+.3} · {}/6 lower",
                        v["previous"].as_f64().unwrap(),
                        v["current"].as_f64().unwrap(),
                        v["paired_delta"].as_f64().unwrap(),
                        v["wins"]
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
