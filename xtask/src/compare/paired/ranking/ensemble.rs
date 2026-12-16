//! Rank the candidate-wise mean of three frozen score columns. Reuse the
//! original grades and first-seed lists; archive only the new tie blocks.
mod collect;
mod serving;

use super::{
    AUDITED, DATASETS, Dataset, Experiment, Method, Plan, RESULTS, SEEDS, Study, digest, document,
    map::{Quality, metrics},
    trace, valid_hash,
};
use crate::{compare::save, install::sha256};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const FILE: &str = "native-rank-ensemble.json";
const TRACE: &str = "rank-ensemble.jsonl.gz";
const PLAN: &str = "bed09ba1856baf3007a70c8a6c77ad5678289eefdd6b06a493744319a41eb321";
const PUBLISHED: &str = "d21d1e11e50e15bcaaf18263d4d8f981a4fdd8a1a42baa17ac62b4f76c9672b1";
const MODES: [&str; 3] = ["single", "resident", "stream"];

#[derive(clap::Args)]
pub struct Args {
    /// Original full rank-weighting run, including all models and exported scores.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    ranking: Option<PathBuf>,
    /// Replay the frozen rankings and six paired rounds per dataset.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include all cutoffs, both tie orders, model sizes and timing pairs.
    #[arg(long, requires = "archive", conflicts_with = "ranking")]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    protocol_sha256: String,
    ranking_sha256: String,
    cli_sha256: String,
    trace_sha256: String,
    records: Vec<String>,
    serving: Vec<serving::Series>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    dataset: Dataset,
    split: String,
    method: Method,
    input_sha256: String,
    scores_sha256: [String; 3],
    orders: Vec<trace::Order>,
    // Only native models have serving exports. The resident and streamed
    // score CSVs must be identical, including every row past the cutoff.
    #[serde(deserialize_with = "Option::deserialize")]
    exports: Option<Exports>,
    // One small, complete validation split for the manual's worked example.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    example: Vec<[f64; 3]>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Exports {
    scores_sha256: String,
    top3_sha256: String,
    top3_rows: usize,
}

#[derive(Serialize)]
pub(in crate::compare) struct Comparison {
    pub dataset: Dataset,
    pub split: String,
    pub method: Method,
    pub model_bytes: [u64; 3],
    pub single: Quality,
    pub mean: Quality,
    pub single_reversed: Quality,
    pub mean_reversed: Quality,
}

#[derive(Serialize)]
pub(in crate::compare) struct Analysis {
    cli_sha256: String,
    seeds: [u64; 3],
    pub quality: Vec<Comparison>,
    pub costs: Vec<Value>,
    pub example: Vec<[f64; 3]>,
}

fn source() -> Result<Study> {
    ensure!(
        digest(Path::new("benchmarks/rank-ensemble-protocol.md"))? == PLAN,
        "changed ranking ensemble plan"
    );
    let study = super::manifest(Path::new(RESULTS))?;
    ensure!(study.experiments.iter().map(|e| e.dataset).eq(DATASETS));
    for ex in &study.experiments {
        ensure!(ex.selected == ex.choose()?, "changed validation choice");
        if ex.dataset == Dataset::Restaurants {
            // Viewer labels and IDs are joined to the stored triples by position.
            ensure!(
                digest(&ex.dataset.source().join("validation.csv"))?
                    == ex.inputs["validation"].csv_sha256,
                "changed diner or candidate order"
            );
        }
    }
    Ok(study)
}

// Drive collection and replay in the same order. All labels, individual
// tie blocks and validation selections are from the audited original run.
fn visit(
    study: &Study,
    files: Option<&Path>,
    mut inspect: impl FnMut(&Experiment, &trace::Labels, &trace::Lists) -> Result<()>,
) -> Result<()> {
    trace::visit(Path::new(RESULTS), study, files, |i, labels, lists, _| {
        let ex = &study.experiments[i];
        if lists.case.seed == SEEDS[0]
            && [ex.selected, Method::XGBoost].contains(&lists.case.method)
        {
            inspect(ex, labels, lists)?;
        }
        Ok(())
    })
}

fn mean(scores: [f64; 3]) -> f64 {
    (scores[0] + scores[1] + scores[2]) / 3.
}

fn score_hash(rows: &[[f64; 3]], value: impl Fn([f64; 3]) -> f64) -> Result<String> {
    let mut writer = csv::Writer::from_writer(Vec::new());
    writer.write_record(["score"])?;
    for &scores in rows {
        writer.serialize([value(scores)])?;
    }
    sha256(writer.into_inner()?.as_slice())
}

impl Record {
    fn check(
        &self,
        ex: &Experiment,
        labels: &trace::Labels,
        first: &trace::Lists,
    ) -> Result<Comparison> {
        let method = first.case.method;
        let split = &labels.split;
        let fits = ex.paired(method)?;
        let grades = &labels.grades;
        ensure!(
            self.dataset == ex.dataset
                && self.split == *split
                && self.method == method
                && self.input_sha256 == ex.inputs[split].csv_sha256
                && self.scores_sha256.each_ref() == fits.map(|f| &f.exports[split].csv_sha256)
                && self.orders.len() == grades.len(),
            "mismatched ranking inputs or incomplete list count"
        );
        for (blocks, y) in self.orders.iter().zip(grades) {
            trace::check_blocks(blocks, y.len())?;
        }
        let native = method != Method::XGBoost;
        ensure!(self.exports.is_some() == native);
        if let Some(export) = &self.exports {
            let count: usize = grades.iter().map(|y| y.len().min(3)).sum();
            ensure!(
                export.top3_rows == count
                    && valid_hash(&export.top3_sha256)
                    && valid_hash(&export.scores_sha256),
                "missing recommendations"
            );
        }
        if self
            .scores_sha256
            .iter()
            .all(|v| v == &self.scores_sha256[0])
        {
            ensure!(
                self.orders == first.orders,
                "identical predictions changed the order"
            );
        }
        if native && ex.dataset == Dataset::Restaurants && split == "validation" {
            let rows = &self.example;
            ensure!(rows.len() == ex.inputs[split].rows);
            for (i, hash) in self.scores_sha256.iter().enumerate() {
                ensure!(
                    score_hash(rows, |row| row[i])? == *hash,
                    "changed example scores"
                );
            }
            ensure!(score_hash(rows, mean)? == self.exports.as_ref().unwrap().scores_sha256);
            let values: Vec<_> = rows.iter().copied().map(mean).collect();
            let mut remaining = values.as_slice();
            for (blocks, y) in self.orders.iter().zip(grades) {
                let scores = remaining.split_off(..y.len()).context("short example")?;
                ensure!(*blocks == trace::order(scores)?, "changed example order");
            }
            ensure!(remaining.is_empty());
        } else {
            ensure!(self.example.is_empty(), "unexpected extra scores");
        }
        let [single, single_reversed] = metrics::score(grades, &first.orders)?;
        let [mean, mean_reversed] = metrics::score(grades, &self.orders)?;
        Ok(Comparison {
            dataset: self.dataset,
            method,
            split: split.clone(),
            model_bytes: fits.map(|f| f.model_bytes),
            single,
            mean,
            single_reversed,
            mean_reversed,
        })
    }
}

pub(in crate::compare) fn verified(root: &Path) -> Result<Analysis> {
    let study = source()?;
    let path = root.join(FILE);
    if root == Path::new(RESULTS) {
        ensure!(
            digest(&path)? == PUBLISHED,
            "changed ranking ensemble archive"
        );
    }
    let archive: Archive = document(path)?;
    ensure!(
        archive.version == 1
            && archive.protocol_sha256 == PLAN
            && archive.ranking_sha256 == AUDITED
            && valid_hash(&archive.cli_sha256)
            && archive.records.len() == 12
            && archive.serving.len() == DATASETS.len(),
        "incomplete or mismatched ensemble study"
    );
    let mut reader = trace::Reader::open(&root.join(TRACE), &archive.trace_sha256)?;
    let mut quality = vec![];
    let mut example = vec![];
    visit(&study, None, |ex, labels, first| {
        let hash = archive
            .records
            .get(quality.len())
            .context("missing trace digest")?;
        let row: Record = reader.next(Some(hash))?;
        quality.push(row.check(ex, labels, first)?);
        example.extend(row.example);
        Ok(())
    })?;
    reader.finish()?;
    ensure!(quality.len() == archive.records.len());
    let mut costs = vec![];
    for (ex, series) in study.experiments.iter().zip(&archive.serving) {
        let expected = quality
            .iter()
            .find(|q| q.dataset == ex.dataset && q.method == ex.selected && q.split == "validation")
            .context("missing validation set")?;
        costs.push(series.check(&archive, ex, expected)?);
    }
    Ok(Analysis {
        cli_sha256: archive.cli_sha256,
        seeds: SEEDS,
        quality,
        costs,
        example,
    })
}

pub fn run(args: Args) -> Result<()> {
    let fresh = args.ranking.is_some();
    let root = match args.archive {
        Some(root) => root,
        None => collect::run(&args.ranking.context("missing --ranking")?, &source()?)?,
    };
    let result = verified(&root)?;
    if fresh {
        save(&root.join("summary.json"), &serde_json::to_value(&result)?)?;
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(());
    }
    println!("Seed 42 → score mean · NDCG@10 ↑ · MAP@10 ↑ · hit@1 ↑");
    for q in result.quality {
        let (a, b) = (q.single.at_k, q.mean.at_k);
        println!(
            "{} {} {:?} · {:.6} → {:.6} · {:.6} → {:.6} · {:.6} → {:.6}",
            q.dataset.title(),
            q.split,
            q.method,
            a[3].ndcg,
            b[3].ndcg,
            a[3].map,
            b[3].map,
            a[0].hit_rate,
            b[0].hit_rate
        );
    }
    for cost in result.costs {
        for key in ["resident_vs_single", "stream_vs_resident"] {
            let row = &cost[key];
            println!("{} · {key} · validation", cost["dataset"]);
            crate::compare::trials::costs::print_costs(row);
            for metric in ["load_ms", "evaluate_ms"] {
                let m = &row[metric];
                println!(
                    "{metric} ↓ {:.3} → {:.3} · paired Δ {:+.3} · {}/6 lower",
                    m["previous"].as_f64().unwrap(),
                    m["current"].as_f64().unwrap(),
                    m["paired_delta"].as_f64().unwrap(),
                    m["wins"]
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn keep_f64_score_differences_and_the_entire_boundary_tie() -> Result<()> {
    let high = mean([1., 1., f64::from(1.0_f32.next_up())]);
    assert_eq!(high as f32, 1.);
    let mut scores = [1.; 14];
    scores[10..].fill(high);
    let blocks = trace::order(&scores)?;
    trace::check_blocks(&blocks, scores.len())?;
    assert_eq!(blocks[0], [10, 11, 12, 13]);
    assert_eq!(blocks[1].len(), 10);
    let mut labels = vec![0; 14];
    labels[9] = 2;
    let [early, late] = metrics::score(&[labels], &[blocks])?;
    assert_eq!(early.at_k[3].map, 0.);
    assert_eq!(late.at_k[3].map, 1. / 5.);
    Ok(())
}
