//! Re-score frozen RankNet and XGBoost lists at four lengths. Only the
//! scoring CLI is timed. Replay needs neither model nor original score CSV.
pub(super) mod metrics;

use super::{
    Case, Dataset, Method, Plan, RESULTS, SEEDS, atlas, digest, document, methods, trace,
    valid_hash,
};
use crate::compare::{report::median, save};
use anyhow::{Context, Result, ensure};
use metrics::Mean;
pub(in crate::compare::paired) use metrics::{Quality, mean};
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const PLAN: &str = "f732477dc2b3391770a783fa30c2add2e0c8d441e1dfe284522e8f130c68ea2b";

/// Full stable sort of the small native CV exports, with the same complete
/// query denominators as the large, compact ranking trace.
pub(in crate::compare::paired) fn full_sort(grades: &[Vec<u8>], scores: &[f64]) -> Result<Quality> {
    let values = scores.iter().map(|&v| v as f32).collect::<Vec<_>>();
    ensure!(
        scores.iter().zip(&values).all(|(&v, &f)| f64::from(f) == v),
        "expected native f32 scores"
    );
    let mut remaining = values.as_slice();
    let mut orders = Vec::with_capacity(grades.len());
    for y in grades {
        let group = remaining
            .split_off(..y.len())
            .context("short ranking export")?;
        orders.push(trace::order(group)?);
    }
    ensure!(remaining.is_empty(), "extra ranking scores");
    Ok(metrics::score(grades, &orders)?[0])
}
pub(super) const FILE: &str = "native-rank-map.json";
pub(super) const AUDITED: &str = "d8a235c36a6e681fa1a93a949f71cd9e79594156fbb3f90c8f51b06e35209a19";

#[derive(clap::Args)]
pub struct Args {
    /// Measure the 54 original CSV exports from a full rank-weighting run.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    ranking: Option<PathBuf>,
    /// Rebuild all scores from the frozen grades and ordered tie blocks.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Show all seeds, both tie orders, exit peaks and three-seed summaries.
    #[arg(long, requires = "archive", conflicts_with = "ranking")]
    json: bool,
}

#[derive(Serialize)]
struct Reference {
    #[serde(flatten)]
    case: Case,
    split: String,
    selected: Method,
    input_sha256: String,
    scores_sha256: String,
    stable: Quality,
    reversed: Quality,
}

fn references(exports: Option<&Path>) -> Result<Vec<Reference>> {
    ensure!(
        digest(Path::new("benchmarks/rank-map-protocol.md"))? == PLAN,
        "changed scoring plan"
    );
    let root = Path::new(RESULTS);
    let study = super::manifest(root)?;
    let mut rows = Vec::new();
    trace::visit(root, &study, exports, |i, labels, lists, _| {
        let ex = &study.experiments[i];
        let [stable, reversed] = metrics::score(&labels.grades, &lists.orders)?;
        let input = &ex.inputs[&labels.split];
        ensure!(
            (
                stable.rows,
                stable.groups,
                stable.groups - stable.skipped_zero_gain
            ) == (input.rows, input.groups, input.eligible)
        );
        rows.push(Reference {
            case: lists.case,
            split: labels.split.clone(),
            selected: ex.selected,
            input_sha256: input.csv_sha256.clone(),
            scores_sha256: lists.csv_sha256.clone(),
            stable,
            reversed,
        });
        Ok(())
    })?;
    ensure!(rows.len() == 54);
    Ok(rows)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Output {
    kind: String,
    ndcg_at_10: f64,
    mrr_at_10: f64,
    #[serde(flatten)]
    quality: Quality,
    input_sha256: String,
    scores_sha256: String,
    elapsed_seconds: f64,
    #[serde(deserialize_with = "Option::deserialize")]
    peak_rss_bytes: Option<u64>,
    #[serde(deserialize_with = "Option::deserialize")]
    peak_rss_mib: Option<f64>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    case: Case,
    split: String,
    process: atlas::Timing,
    #[serde(deserialize_with = "Option::deserialize")]
    peak_rss_mib: Option<f64>,
    report: Output,
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / 1_048_576.
}

impl Observation {
    fn check(&self, r: &Reference) -> Result<()> {
        let cli = &self.report;
        ensure!(
            self.case == r.case
                && self.split == r.split
                && cli.input_sha256 == r.input_sha256
                && cli.scores_sha256 == r.scores_sha256,
            "changed scoring inputs or process order"
        );
        self.process.check()?;
        ensure!(
            cli.elapsed_seconds > 0.
                && cli.elapsed_seconds <= self.process.wall_seconds
                && self.peak_rss_mib == self.process.peak_rss_bytes.map(mib)
                && cli.peak_rss_bytes != Some(0)
                && cli
                    .peak_rss_bytes
                    .zip(self.process.peak_rss_bytes)
                    .is_none_or(|(scoring, exit)| scoring <= exit)
                && cli.peak_rss_mib
                    == cli
                        .peak_rss_bytes
                        .map(|b| (mib(b) * 100.).round_ties_even() / 100.),
            "invalid operation timing or peak RSS"
        );
        ensure!(
            cli.kind == "ranking"
                && cli.ndcg_at_10 == cli.quality.at_k[3].ndcg
                && cli.mrr_at_10 == cli.quality.at_k[3].mrr,
            "different summary"
        );
        r.stable.check(&cli.quality)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Measurements {
    version: u8,
    protocol_sha256: String,
    ranking_sha256: String,
    cli_sha256: String,
    processes: Vec<Observation>,
}

fn measure(dir: &Path, refs: &[Reference]) -> Result<PathBuf> {
    let cli = crate::artifact("tabrivet", &["--release", "--no-default-features"])?;
    let cli_sha256 = digest(&cli)?;
    let out = crate::output_dir("rank-map.")?;
    println!("Saving ranking reports in {}", out.display());
    let mut processes = Vec::new();
    for r in refs {
        let d = r.case.dataset;
        let (group, target) = d.columns();
        let file = format!("{}.csv", r.split);
        let (process, report) = atlas::worker(
            Command::new(&cli)
                .arg("score-ranking")
                .arg(dir.join(d.key()).join(&file))
                .args(["--group", group, "--target", target, "--scores"])
                .arg(r.case.folder(dir).join(&file)),
        )?;
        let observed = Observation {
            case: r.case,
            split: r.split.clone(),
            peak_rss_mib: process.peak_rss_bytes.map(mib),
            process,
            report: serde_json::from_value(report)?,
        };
        observed
            .check(r)
            .with_context(|| format!("{:?} {}", r.case, r.split))?;
        processes.push(observed);
    }
    ensure!(cli_sha256 == digest(&cli)?, "CLI changed during scoring");
    let archive = Measurements {
        version: 1,
        protocol_sha256: PLAN.into(),
        ranking_sha256: super::AUDITED.into(),
        cli_sha256,
        processes,
    };
    save(&out.join(FILE), &serde_json::to_value(archive)?)?;
    Ok(out)
}

#[derive(Serialize)]
pub(in crate::compare) struct Run {
    #[serde(flatten)]
    reference: Reference,
    pub elapsed_seconds: f64,
    pub wall_seconds: f64,
    pub peak_rss_bytes: Option<u64>,
    pub peak_rss_mib: Option<f64>,
}

#[derive(Serialize)]
pub(in crate::compare) struct Summary {
    pub dataset: Dataset,
    pub method: Method,
    pub split: &'static str,
    pub selected: Method,
    /// Zero-based indices in `runs`, in seed order (42, 7, 123).
    pub indices: [usize; 3],
    pub stable: [Mean; 4],
    pub reversed: [Mean; 4],
    pub operation_ms: f64,
    pub wall_ms: f64,
    pub peak_rss_bytes: Option<u64>,
    pub peak_rss_mib: Option<f64>,
}

#[derive(Serialize)]
pub(in crate::compare) struct Analysis {
    cli_sha256: String,
    pub runs: Vec<Run>,
    pub summaries: Vec<Summary>,
}

impl Run {
    pub fn stable(&self) -> &Quality {
        &self.reference.stable
    }

    pub fn reversed(&self) -> &Quality {
        &self.reference.reversed
    }
}

fn analyze(root: &Path, refs: Vec<Reference>) -> Result<Analysis> {
    let path = root.join(FILE);
    if root == Path::new(RESULTS) {
        ensure!(digest(&path)? == AUDITED, "changed MAP archive");
    }
    let data: Measurements = document(path)?;
    ensure!(
        data.version == 1
            && data.protocol_sha256 == PLAN
            && data.ranking_sha256 == super::AUDITED
            && valid_hash(&data.cli_sha256)
            && data.processes.len() == refs.len(),
        "changed scoring study"
    );
    let mut runs = Vec::new();
    for (obs, reference) in data.processes.into_iter().zip(refs) {
        obs.check(&reference)
            .with_context(|| format!("{:?} {}", reference.case, reference.split))?;
        runs.push(Run {
            reference,
            elapsed_seconds: obs.report.elapsed_seconds,
            wall_seconds: obs.process.wall_seconds,
            peak_rss_bytes: obs.process.peak_rss_bytes,
            peak_rss_mib: obs.peak_rss_mib,
        });
    }
    let mut summaries = Vec::new();
    for split in ["validation", "test"] {
        for dataset in super::DATASETS {
            for method in methods(true) {
                let [a, b, c] = SEEDS.map(|seed| {
                    let case = Case {
                        dataset,
                        method,
                        seed,
                    };
                    runs.iter()
                        .position(|r| r.reference.case == case && r.reference.split == split)
                        .context("missing scoring process")
                });
                let indices = [a?, b?, c?];
                let rows = indices.map(|i| &runs[i]);
                let peak = super::report::peak(rows.iter().map(|r| r.peak_rss_bytes));
                summaries.push(Summary {
                    dataset,
                    method,
                    split,
                    indices,
                    selected: rows[0].reference.selected,
                    stable: metrics::mean(rows.map(Run::stable)),
                    reversed: metrics::mean(rows.map(Run::reversed)),
                    operation_ms: median(&mut rows.map(|r| 1000. * r.elapsed_seconds)),
                    wall_ms: median(&mut rows.map(|r| 1000. * r.wall_seconds)),
                    peak_rss_bytes: peak,
                    peak_rss_mib: peak.map(mib),
                });
            }
        }
    }
    Ok(Analysis {
        cli_sha256: data.cli_sha256,
        runs,
        summaries,
    })
}

pub(in crate::compare) fn verified(root: &Path) -> Result<Analysis> {
    analyze(root, references(None)?)
}

pub fn run(args: Args) -> Result<()> {
    let analysis = if let Some(root) = args.archive {
        verified(&root)?
    } else {
        let dir = args.ranking.context("missing --ranking")?;
        let refs = references(Some(&dir))?;
        analyze(&measure(&dir, &refs)?, refs)?
    };
    if args.json {
        println!("{}", serde_json::to_string_pretty(&analysis)?);
        return Ok(());
    }
    println!("Mean MAP@1/3/5/10 ↑ · reversed MAP@10 ↑ · median scoring / wall ms ↓ · peak MiB ↓");
    for s in &analysis.summaries {
        let [a, b, c, d] = &s.stable;
        let peak = s
            .peak_rss_mib
            .map_or_else(|| "—".into(), |m| format!("{m:.3}"));
        println!(
            "{} · {} · {:?} (native validation pick: {:?}) · {:.6}/{:.6}/{:.6}/{:.6} · {:.6} · {:.3}/{:.3} · {peak}",
            s.dataset.title(),
            s.split,
            s.method,
            s.selected,
            a.map,
            b.map,
            c.map,
            d.map,
            s.reversed[3].map,
            s.operation_ms,
            s.wall_ms
        );
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn reject_misaligned_exports_and_impossible_costs_but_keep_null_counters() -> Result<()> {
    use serde_json::{Value, json};
    let data: Value = document(Path::new("..").join(RESULTS).join(FILE))?;
    let mut row = data["processes"][0].clone();
    let first: Observation = serde_json::from_value(row.clone())?;
    let r = Reference {
        case: first.case,
        split: first.split,
        selected: Method::Swap,
        input_sha256: first.report.input_sha256,
        scores_sha256: first.report.scores_sha256,
        stable: first.report.quality,
        reversed: first.report.quality,
    };
    let check = |x| serde_json::from_value::<Observation>(x)?.check(&r);
    check(row.clone())?;
    for (path, value) in [
        (
            "/report/scores_sha256",
            data["processes"][1]["report"]["scores_sha256"].clone(),
        ),
        ("/report/at_k/2/map", json!(0.)),
        ("/report/at_k/3/k", json!(9)),
        ("/report/elapsed_seconds", json!(5.)),
        ("/peak_rss_mib", Value::Null),
    ] {
        let mut bad = row.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(check(bad).is_err(), "{path}");
    }
    row["process"]["peak_rss_bytes"] = json!(1);
    row["peak_rss_mib"] = json!(mib(1));
    assert!(check(row.clone()).is_err());
    row["process"]["peak_rss_bytes"] = Value::Null;
    row["peak_rss_mib"] = Value::Null;
    check(row.clone())?;
    assert_eq!(
        super::report::peak([Some(10), None, Some(12)].into_iter()),
        None
    );
    row["report"]["unrecognized"] = json!(123);
    assert!(check(row).is_err());
    Ok(())
}
