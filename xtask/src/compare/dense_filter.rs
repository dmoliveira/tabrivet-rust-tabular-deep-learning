//! Full and eligible cosine rankings. Replay needs neither the worker nor
//! the purchase CSVs. Each window is independently bounded during decoding.
mod quality;
#[path = "../../../benchmarks/native/dense_filter/schema.rs"]
mod schema;

use super::{
    calls::{self, BoundLedger, Guard, builds, json_digest},
    digest,
    purchases::{DRAWS, SEED},
    read_json, requests,
    retail::{self, FLAGS, ISOLATION, RESULTS},
    valid_hash,
};
use crate::{artifact, install::sha256, output_dir};
use anyhow::{Context, Result, ensure};
use schema::{CUTOFFS, MODES, PRECISIONS, Window};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const WINDOWS: [&str; 2] = ["dense-filter-243.json.gz", "dense-filter-304.json.gz"];
const CLOCKS: &str = "dense-filter-clocks.json.gz";
const PROTOCOL: &str = "70026e089f799d02bdcd0ad52a6651d500f1a8af3e504b10b733204b5aa48122";
const REQUESTS: &str = "79bd27f5d712b4ca86dc0df184cef17e133589b55ca23f1097eff177528582f2";
const AGE: &str = "0b047bf82146bce9a6b60b6fd2ca8097c05b2c622669e21b125d4e4fa5ff69d5";
// Raw exhaustive worker exports, checked against a separate implementation
// of tokenization, profiles, row packing, cosines and both ranking policies.
const REFERENCES: [&str; 2] = [
    "ae1ff0f5de3be4d77b81a281111995b78b5faf40a59c3da8243359915afeabc9",
    "ca42fd299132ae763b2e9f7e20319eabc823ccb9f2639d20cca1bcfe5e8fc0b8",
];
const AUDITED: [&str; 3] = [
    "d0a2a333fd96f289fc30c8e4e77c980d2e72e99e5ad5e90c65fb15d0f22b0724",
    "1196bf6975f6c8396286652ac4df4c2934f4f74926ceb1d28d744076dc18474a",
    "77b97c332c3c9d0fb0432fbf10046956254617fd763ce4ab66cb79a5703e1417",
];

#[derive(clap::Args)]
#[group(id = "DenseFilter")]
pub(crate) struct Args {
    #[command(flatten)]
    study: retail::Args,
    /// Reproduce rankings, scores and buyer intervals only. No timing runs or clock files.
    #[arg(long)]
    quality_only: bool,
}

fn plan(root: &Path) -> Result<Value> {
    let dir = root.join(RESULTS);
    let age = dir.join("native-hybrid-age.json");
    ensure!(
        digest(&root.join("benchmarks/dense-filter-protocol.md"))? == PROTOCOL
            && digest(&root.join("benchmarks/story-filter-isolation.md"))? == ISOLATION
            && digest(&dir.join(requests::ARCHIVE))? == REQUESTS
            && digest(&age)? == AGE,
        "changed dense retrieval protocol or purchase archive"
    );
    let [_, full] = requests::archived(&dir)?;
    let age = read_json(&age)?;
    Ok(json!({
        "version":1, "protocol_sha256":PROTOCOL, "guard_sha256":ISOLATION,
        "catalog_sha256":full.catalog_sha256, "events_sha256":full.events_sha256,
        "window_sha256":[full.report["window_sha256"],age["cases"][2]["report"]["window_sha256"]],
        "reference_sha256":REFERENCES,"eligible_sha256":schema::ELIGIBLE,
        "items":schema::ITEMS,"width":schema::WIDTH,"top_k":schema::K,
        "cutoffs":CUTOFFS,"active_days":7,"future_days":61,"exclude_seen":true,
        "precisions":PRECISIONS,"sides":MODES,"draws":DRAWS,"seed":SEED,
        "primary":[304,"f32","recall_50"],"build":FLAGS,"threads":1,"timed_cutoff":304,
        "clocks":["throughput","latency"],"passes":1,"warmups":1,"pairs":6
    }))
}

fn check_csv(plan: &Value, data: &Path) -> Result<()> {
    for name in ["catalog", "events"] {
        ensure!(
            plan[format!("{name}_sha256")] == digest(&data.join(format!("{name}.csv")))?,
            "changed Retail {name}.csv"
        );
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    plan: Value,
    worker_sha256: String,
    runs: [BoundLedger; 2],
}

fn ledger(dir: &Path, p: usize) -> PathBuf {
    dir.join(format!("{}-builds.jsonl", PRECISIONS[p]))
}

fn collect(plan: &Value, data: &Path, quality_only: bool) -> Result<PathBuf> {
    ensure!(
        cfg!(target_pointer_width = "64") && (quality_only || cfg!(unix)),
        "use a 64-bit host for rankings and Unix with ps for timing"
    );
    check_csv(plan, data)?;
    let worker = artifact("dense_filter", &FLAGS)?;
    let worker_sha256 = digest(&worker)?;
    let dir = output_dir("dense-filter.")?;
    println!("Saving dense retrieval comparison in {}", dir.display());
    let command = |cutoff: u32| {
        let mut cmd = Command::new(&worker);
        cmd.env("RAYON_NUM_THREADS", "1")
            .arg(data)
            .arg(cutoff.to_string());
        cmd
    };
    let reference = |w: usize| -> Result<quality::Scores> {
        println!("Checking exhaustive rankings at day {}", CUTOFFS[w]);
        let result = command(CUTOFFS[w])
            .args(["reference", "1"])
            .stderr(Stdio::inherit())
            .output()?;
        ensure!(
            result.status.success() && sha256(result.stdout.as_slice())? == REFERENCES[w],
            "exhaustive verification failed or changed at day {}",
            CUTOFFS[w]
        );
        let window: Window = serde_json::from_slice(&result.stdout)?;
        drop(result);
        let scores = window.check(w, &plan["window_sha256"][w])?;
        builds::save(&dir.join(WINDOWS[w]), &window)?;
        check_csv(plan, data)?;
        Ok(scores)
    };
    reference(0)?;
    let scores = reference(1)?;
    if quality_only {
        ensure!(
            digest(&worker)? == worker_sha256,
            "worker changed during ranking"
        );
        return Ok(dir);
    }
    let measure = |p: usize| -> Result<BoundLedger> {
        let log = ledger(&dir, p);
        let outputs = &scores.outputs[p];
        println!("Day 304 · {} · throughput then latency", PRECISIONS[p]);
        let clocks = calls::measure_by_side(
            |_| {
                let mut cmd = command(CUTOFFS[1]);
                cmd.args(["--precision", PRECISIONS[p]]);
                cmd
            },
            &MODES,
            MODES,
            1,
            outputs.each_ref(),
            Some(Guard::new(&log)?),
        )?;
        check_csv(plan, data)?;
        ensure!(
            digest(&worker)? == worker_sha256,
            "worker changed during collection"
        );
        let run = BoundLedger::capture(plan, &worker_sha256, outputs, &log, &clocks)?;
        verify(&run)?;
        Ok(run)
    };
    let runs = [measure(0)?, measure(1)?];
    let study = Study {
        plan: plan.clone(),
        worker_sha256,
        runs,
    };
    builds::save(&dir.join(CLOCKS), &study)?;
    Ok(dir)
}

const ID_BYTES: [usize; 2] = [1551 * 8, 1551 * 8 * 2];

fn verify(run: &BoundLedger) -> Result<(calls::Summary, Value)> {
    run.attempts.verify(&MODES, 3602, ID_BYTES.map(Some))
}

fn read_scores(dir: &Path, plan: &Value) -> Result<[quality::Scores; 2]> {
    let read = |w: usize| -> Result<quality::Scores> {
        let reference: Window = builds::read(dir, WINDOWS[w], AUDITED[w])?;
        reference.check(w, &plan["window_sha256"][w])
    };
    Ok([read(0)?, read(1)?])
}

fn scores_report(plan: Value, [rehearsal, october]: [quality::Scores; 2]) -> Result<Value> {
    let low = october.summary["quality"][0]["recall_50"]["interval"][0]
        .as_f64()
        .context("missing primary lower endpoint")?;
    Ok(json!({
        "plan":plan,"cases":[rehearsal.summary,october.summary],"positive_recall_claim":low>0.
    }))
}

fn quality_report(dir: &Path, _: bool) -> Result<Value> {
    let plan = plan(Path::new("."))?;
    let scores = read_scores(dir, &plan)?;
    let mut report = scores_report(plan, scores)?;
    report["quality_only"] = true.into();
    Ok(report)
}

pub(super) fn replay(dir: &Path, details: bool) -> Result<Value> {
    let plan = plan(Path::new("."))?;
    let study: Study = builds::read(dir, CLOCKS, AUDITED[2])?;
    ensure!(
        study.plan == plan && valid_hash(&study.worker_sha256),
        "wrong design or binary digest"
    );
    let scores = read_scores(dir, &plan)?;
    let mut timings = Vec::new();
    for (p, run) in study.runs.iter().enumerate() {
        let local = (dir != Path::new(RESULTS)).then(|| ledger(dir, p));
        run.check_binding(&plan, &study.worker_sha256, &scores[1].outputs[p], local)?;
        let (stats, guard) = verify(run)?;
        let mut record = json!({
            "precision":PRECISIONS[p],"binding":run.binding,"guard":guard,
            "measurements":stats.shopper_costs(ID_BYTES)
        });
        if details {
            record["attempts"] = json!(run.attempts);
        }
        timings.push(record);
    }
    let mut report = scores_report(plan, scores)?;
    report["worker_sha256"] = study.worker_sha256.into();
    report["timings"] = timings.into();
    Ok(report)
}

pub fn run(args: Args) -> Result<()> {
    let quality_only = args.quality_only;
    let Some(report) = args.study.report(
        |full| collect(&plan(Path::new("."))?, full, quality_only),
        if quality_only { quality_report } else { replay },
    )?
    else {
        return Ok(());
    };
    if quality_only {
        println!("Quality only · both ranking windows · no timing or RAM measurements");
    }
    let n = |v: &Value| v.as_f64().context("missing metric");
    for w in 0..2 {
        let case = &report["cases"][w];
        println!(
            "Day {} · {} shoppers · {} buyers · {} of {} comparisons eligible",
            case["cutoff"],
            case["shoppers"],
            case["buyers"],
            case["eligible_pairs"],
            case["global_pairs"]
        );
        for (p, precision) in PRECISIONS.iter().enumerate() {
            let q = &case["quality"][p];
            for (key, label) in [("recall_50", "recall@50"), ("ndcg_10", "NDCG@10")] {
                let d = &q[key];
                println!(
                    "  {precision} · After → Within · {label} ↑ {:.6} → {:.6} · Δ {:+.6} (95% [{:+.6}, {:+.6}]) · W/T/L {}/{}/{}",
                    n(&q["after"][key])?,
                    n(&q["within"][key])?,
                    n(&d["delta"])?,
                    n(&d["interval"][0])?,
                    n(&d["interval"][1])?,
                    d["wins"],
                    d["ties"],
                    d["losses"]
                );
            }
            let a = &q["after"];
            let b = &q["within"];
            println!(
                "    Results {} → {} · short {} → {} · zero scores {} → {} · distinct products {} → {} · hits {} → {}",
                a["matches"],
                b["matches"],
                a["short"],
                b["short"],
                a["zero_scores"],
                b["zero_scores"],
                a["distinct"],
                b["distinct"],
                a["hits"],
                b["hits"]
            );
            println!(
                "    Recall@50 ↑ · positive scores {:.6} → {:.6} · eligible labels {:.6} → {:.6} ({} buyers)",
                n(&a["positive_recall"])?,
                n(&b["positive_recall"])?,
                n(&a["eligible_recall"])?,
                n(&b["eligible_recall"])?,
                case["eligible_buyers"]
            );
            println!(
                "    Descriptive precision@50 ↑ {:.6} → {:.6} · results for returning buyers {} → {}",
                n(&a["precision_50"])?,
                n(&b["precision_50"])?,
                a["buyer_results"],
                b["buyer_results"]
            );
            if w == 1 && !quality_only {
                let m = &report["timings"][p]["measurements"];
                println!(
                    "  {precision} · index {} bytes · ID buffers {} → {} bytes",
                    case["outputs"][p][0]["index_bytes"], ID_BYTES[0], ID_BYTES[1]
                );
                calls::print_shopper_costs(m)?;
            }
        }
        println!(
            "  Mean Float32/Int8 Within overlap: {:.3}%",
            n(&case["within_overlap"])? * 100.
        );
    }
    println!(
        "Positive Float32 October recall@50 claim: {}",
        report["positive_recall_claim"]
    );
    Ok(())
}

#[cfg(test)]
mod tests;
