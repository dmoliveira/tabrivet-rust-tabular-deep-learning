//! How many outgoing links does a peer recommender need? Fit each graph
//! in a fresh process, keeping the reference and validation visitors fixed.
use super::{digest, read_json, report::median, save, valid_hash, votes::summarize};
use crate::replay::timed;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fs, path::Path, process::Command};

#[derive(clap::Args)]
pub struct Args {
    /// Recompute the published comparisons without running workers.
    #[arg(long)]
    archive: bool,
    /// Show results for the first 1, 3, 5 or 10 recommendations.
    #[arg(long, default_value = "10", value_parser = ["1", "3", "5", "10"])]
    slots: String,
}

const SOURCE: &str = "examples/msweb";
const FILE: &str = "native-peer-links.json";
const RANKS: &str = "native-peer-links.csv";
const LIMITS: [u16; 7] = [1, 5, 10, 20, 50, 100, 293];
const N: usize = LIMITS.len();
const PEOPLE: usize = 3398;
pub(super) const SLOTS: [usize; 4] = [1, 3, 5, 10];

// Rotate a balanced order and its reverse. Each limit occupies every
// position twice and precedes every other limit twice within rounds.
fn schedule() -> impl Iterator<Item = (usize, usize)> {
    let order = [0, 1, 6, 2, 5, 3, 4];
    (0..2 * N).flat_map(move |round| {
        (0..N).map(move |i| {
            let j = if round % 2 == 0 { i } else { N - 1 - i };
            (round + 1, (order[j] + round / 2) % N)
        })
    })
}

#[derive(Serialize, Deserialize)]
struct Sample {
    round: usize,
    neighbors: u16,
    graph_seconds: f64,
    retrieval_seconds: f64,
    total_seconds: f64,
    wall_seconds: f64,
    peak_at_exit_bytes: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct Study {
    worker_sha256: String,
    reference_sha256: String,
    validation_sha256: String,
    ranks_sha256: String,
    outputs: [Value; N],
    samples: Vec<Sample>,
}

fn inputs() -> Result<(String, String)> {
    let dir = Path::new(SOURCE);
    Ok((
        digest(&dir.join("reference.csv"))?,
        digest(&dir.join("validation.csv"))?,
    ))
}

fn header() -> [String; N] {
    LIMITS.map(|limit| format!("links_{limit}"))
}

fn measure(dir: &Path) -> Result<()> {
    let bin = crate::artifact("peer_links", &["--release", "--no-default-features"])?;
    let worker_sha256 = digest(&bin)?;
    let (reference_sha256, validation_sha256) = inputs()?;
    let mut outputs = [const { Value::Null }; N];
    let mut samples = Vec::new();
    let warm = (0..N).map(|i| (0, i));
    for (round, i) in warm.chain(schedule()) {
        let neighbors = LIMITS[i];
        let mut cmd = Command::new(&bin);
        cmd.args(["--ranks", "--neighbors", &neighbors.to_string()]);
        let mut job = timed(&cmd, None, 0)?;
        let mut result = job["result"].take();
        let fields = result.as_object_mut().context("missing link report")?;
        let mut take = |key: &str| fields.remove(key).with_context(|| format!("missing {key}"));
        let sample = Sample {
            round,
            neighbors,
            graph_seconds: serde_json::from_value(take("graph_seconds")?)?,
            retrieval_seconds: serde_json::from_value(take("retrieval_seconds")?)?,
            total_seconds: serde_json::from_value(take("total_seconds")?)?,
            wall_seconds: serde_json::from_value(job["wall_seconds"].take())?,
            peak_at_exit_bytes: job["peak_rss_bytes"].as_u64(),
        };
        take("peak_rss_bytes")?;
        take("peak_rss_mib")?;
        if round == 0 {
            outputs[i] = result;
        } else {
            ensure!(
                result == outputs[i],
                "changed {neighbors}-link output in round {round}"
            );
            samples.push(sample);
        }
    }
    ensure!(
        digest(&bin)? == worker_sha256
            && inputs()? == (reference_sha256.clone(), validation_sha256.clone()),
        "worker or input changed during the experiment"
    );
    // Keep the paired ranks as ordinary spreadsheet columns, in CSV order.
    let mut ranks = vec![[0u8; N]; PEOPLE];
    for (col, output) in outputs.iter_mut().enumerate() {
        let fields = output.as_object_mut().context("missing report")?;
        let list: Vec<u8> =
            serde_json::from_value(fields.remove("ranks").context("missing ranks")?)?;
        ensure!(list.len() == PEOPLE, "unexpected validation population");
        for (row, rank) in ranks.iter_mut().zip(list) {
            row[col] = rank;
        }
    }
    let path = dir.join(RANKS);
    let mut file = csv::Writer::from_writer(fs::File::create_new(&path)?);
    file.write_record(header())?;
    for row in ranks {
        file.serialize(row)?;
    }
    file.flush()?;
    let study = Study {
        worker_sha256,
        reference_sha256,
        validation_sha256,
        ranks_sha256: digest(&path)?,
        outputs,
        samples,
    };
    save(&dir.join(FILE), &serde_json::to_value(study)?)
}

#[derive(Serialize)]
pub(super) struct Outcome {
    pub hits: u64,
    pub gained: u64,
    pub lost: u64,
    pub ndcg: f64,
    pub areas: u64,
    pub short: u64,
}

#[derive(Serialize)]
pub(super) struct ResultRow {
    pub neighbors: u16,
    pub edges: u64,
    pub bytes: u64,
    pub build_ms: f64,
    pub retrieve_ms: f64,
    pub wall_ms: f64,
    pub peak_mib: Option<f64>,
    pub at: Vec<Outcome>,
    pub example: Value,
}

pub(super) fn results(dir: &Path, archive: bool) -> Result<Vec<ResultRow>> {
    let study: Study = serde_json::from_value(read_json(&dir.join(FILE))?)?;
    let path = dir.join(RANKS);
    let (reference, validation) = inputs()?;
    ensure!(
        study.reference_sha256 == reference
            && study.validation_sha256 == validation
            && study.ranks_sha256 == digest(&path)?
            && valid_hash(&study.worker_sha256),
        "wrong graph inputs, paired ranks or worker"
    );
    if archive {
        // Bind the independently replayed graph and ranked-score digests,
        // all exposure fields and the example to these exact paired ranks.
        let hash = crate::install::sha256(&serde_json::to_vec(&study.outputs)?[..])?;
        ensure!(
            study.reference_sha256
                == "bc290e160c8767a0aaeb925ff26a8f7409e1e87bf2e3f67bbe285bfbed2dc0fb"
                && study.validation_sha256
                    == "e67750c725e918e2b2b8320abc517a39bc1f7b780f78eec9b11a6b043118f16b"
                && study.ranks_sha256
                    == "7b7b3e2d1be2598563633923e922816221b91f31f9a5370244551e1857962a08"
                && study.worker_sha256
                    == "6c5f6441283d451a705eeb093fab66ffa5008cc9ecb78a7c8fc64e5d9fdb4b71"
                && hash == "f042c0136fd8caf0ab2aa03bacfcb04416b7b3da92445afae58d27555d180d0b"
                && study.outputs[N - 1]["validation"]
                    == read_json(&dir.join("native-peer-votes.json"))?["validation"]["peer_vote"],
            "changed peer-link study or full-graph control"
        );
    }
    let mut grids = [[[0u32; 11]; 11]; N];
    let mut records = csv::Reader::from_path(path)?;
    ensure!(
        records.headers()?.iter().eq(header()),
        "wrong neighbor limits"
    );
    for (index, row) in records.deserialize::<[usize; N]>().enumerate() {
        let ranks = row?;
        ensure!(ranks.iter().all(|&r| r <= 10), "rank outside 0..10");
        if index == 0 {
            for (result, rank) in study.outputs.iter().zip(ranks) {
                check_example(&result["example"], rank)?;
            }
        }
        for (grid, r) in grids.iter_mut().zip(ranks) {
            grid[ranks[N - 1]][r] += 1;
        }
    }
    ensure!(
        study.samples.len() == schedule().count(),
        "incomplete link trials"
    );
    for (sample, (round, i)) in study.samples.iter().zip(schedule()) {
        ensure!(
            sample.round == round
                && sample.neighbors == LIMITS[i]
                && sample.graph_seconds > 0.
                && sample.retrieval_seconds > 0.
                && sample.total_seconds >= sample.graph_seconds + sample.retrieval_seconds
                && sample.wall_seconds >= sample.total_seconds
                && sample.peak_at_exit_bytes != Some(0),
            "invalid link trial in round {round}"
        );
    }
    let offset_bytes = if archive {
        8
    } else {
        size_of::<usize>() as u64
    };
    let mut rows = Vec::new();
    for (i, neighbors) in LIMITS.into_iter().enumerate() {
        let result = &study.outputs[i];
        let graph = &result["graph"];
        let edges = graph["nonzero"].as_u64().context("missing edge count")?;
        let bytes = graph["sparse_bytes"].as_u64().context("missing CSR size")?;
        ensure!(
            result["neighbors"] == neighbors
                && graph["rows"] == 294
                && graph["columns"] == 294
                && graph["dense_bytes"] == 294 * 294 * 4
                && graph["density"].as_f64() == Some(edges as f64 / (294. * 294.))
                && (1..=294 * u64::from(neighbors)).contains(&edges)
                && bytes == 295 * offset_bytes + 8 * edges
                && ["graph_sha256", "candidates_sha256"]
                    .iter()
                    .all(|k| result[k].as_str().is_some_and(valid_hash)),
            "invalid graph for {neighbors} links"
        );
        let report = &result["validation"];
        super::charts::check_peer_rule(report, PEOPLE as u64)?;
        let mut at = Vec::new();
        for (j, k) in SLOTS.into_iter().enumerate() {
            let s = summarize(&grids[i..=i], k)?;
            let list = &report["ranking"]["at_k"][j];
            let exposure = &report["exposure"][j];
            ensure!(
                s.visitors == PEOPLE as u64
                    && list["k"] == k
                    && exposure["k"] == k
                    && list["hits"] == s.hits[1]
                    && (list["ndcg"].as_f64().context("NDCG")? - s.ndcg[1]).abs() < 1e-12
                    && (list["mrr"].as_f64().context("MRR")? - s.mrr[1]).abs() < 1e-12,
                "paired outcomes differ at {neighbors} links and {k} slots"
            );
            at.push(Outcome {
                hits: s.hits[1],
                gained: s.hits[1] - s.both,
                lost: s.hits[0] - s.both,
                ndcg: s.ndcg[1],
                areas: exposure["distinct_items"].as_u64().context("area count")?,
                short: exposure["lists_shorter_than_k"]
                    .as_u64()
                    .context("short lists")?,
            });
        }
        let samples = study.samples.iter().filter(|s| s.neighbors == neighbors);
        let ms = |field: fn(&Sample) -> f64| {
            median(
                &mut samples
                    .clone()
                    .map(|s| field(s) * 1000.)
                    .collect::<Vec<_>>(),
            )
        };
        let peak_mib = samples
            .clone()
            .map(|s| s.peak_at_exit_bytes.map(|b| b as f64 / 1_048_576.))
            .collect::<Option<Vec<_>>>()
            .map(|mut v| median(&mut v));
        rows.push(ResultRow {
            neighbors,
            edges,
            bytes,
            at,
            peak_mib,
            build_ms: ms(|s| s.graph_seconds),
            retrieve_ms: ms(|s| s.retrieval_seconds),
            wall_ms: ms(|s| s.wall_seconds),
            example: result["example"].clone(),
        });
    }
    Ok(rows)
}

// First validation visitor: areas 1 and 4 visible, area 3 hidden.
fn check_example(example: &Value, rank: usize) -> Result<()> {
    let hits = example["suggestions"]
        .as_array()
        .context("missing suggestions")?;
    ensure!(
        example["visitor"] == "d10003"
            && example["visible"] == serde_json::json!([1, 4])
            && example["hidden"] == 3
            && (1..=10).contains(&hits.len())
            && hits
                .iter()
                .position(|h| h["area"] == 3)
                .map_or(0, |i| i + 1)
                == rank,
        "first list does not match validation visitor or rank"
    );
    let mut seen = [false; 294];
    let mut previous = (f64::INFINITY, 0);
    for hit in hits {
        let id = hit["area"].as_u64().context("invalid area")?;
        let score = hit["score"].as_f64().context("missing score")?;
        ensure!(
            id < 294
                && id != 1
                && id != 4
                && !seen[id as usize]
                && score > 0.
                && (score < previous.0 || (score == previous.0 && id > previous.1)),
            "invalid first list, score or tie order"
        );
        seen[id as usize] = true;
        previous = (score, id);
    }
    Ok(())
}

pub fn run(args: Args) -> Result<()> {
    let dir = if args.archive {
        "benchmarks/results".into()
    } else {
        let out = crate::output_dir("peer-links.")?;
        measure(&out)?;
        out
    };
    let slots = args.slots.parse::<usize>()?;
    let index = SLOTS
        .iter()
        .position(|&k| k == slots)
        .context("unknown cutoff")?;
    println!("Web · {PEOPLE} validation visitors · top {slots} · gained/lost vs all links");
    println!(
        "Links   CSR B   Hits ↑  Gained  Lost   NDCG ↑  Areas  Short ↓   Wall ms ↓   Peak MiB ↓"
    );
    for r in results(&dir, args.archive)? {
        let a = &r.at[index];
        let ram = r.peak_mib.map_or_else(|| "—".into(), |v| format!("{v:.2}"));
        println!(
            "{:>5} {:>7} {:>8} {:>7} {:>5} {:>8.5} {:>6} {:>8} {:>11.3} {ram:>12}",
            r.neighbors, r.bytes, a.hits, a.gained, a.lost, a.ndcg, a.areas, a.short, r.wall_ms
        );
    }
    println!("Verified {}", dir.display());
    Ok(())
}
