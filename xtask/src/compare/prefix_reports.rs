//! A call is a complete evaluation. Both arms see the same resident
//! scores; preparation, first report and the two warm clocks are separate.
mod reference;

use super::{
    calls::{self, Probe},
    retail::{
        Args,
        paired::{self, Study, Workload},
        report_checks::matches_archive,
    },
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const NAME: &str = "prefix-reports";
const AUDITED: &str = "1183473ee18f76db56ae9b097bbc1303182afcf4cac5c80b22f392df1170b036";
const MODES: [&str; 2] = ["lists", "csr"];
const POOLS: [&str; 2] = ["ten", "full"];
const KINDS: [&str; 2] = ["ranking", "discovery"];
const CALLS: usize = 200;
const PRIMARY: usize = 7; // 2,877 products, Full, Discovery

fn workloads() -> [Workload; 8] {
    std::array::from_fn(|i| Workload {
        catalog: i / 4,
        args: vec![POOLS[i / 2 % 2], KINDS[i % 2]],
        passes: CALLS,
        calls: CALLS,
        buffers: [None; 2],
    })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    heap: Probe,
    audit: Value,
}

type Pair = [Record; 2];

fn check(expected: &Value, pair: &Pair) -> Result<()> {
    let mut target = expected["answers"].clone();
    let ranking = target["kind"] == "ranking";
    let [lists, csr] = pair;
    ensure!(
        lists.heap.answers["report"] == csr.heap.answers["report"],
        "different native reports"
    );
    for (side, Record { heap, audit }) in MODES.into_iter().zip(pair) {
        target["method"] = side.into();
        ensure!(
            heap.method == side
                && *audit == expected["audit"]
                && matches_archive(&heap.answers, &target),
            "changed {side} report, inputs, ranked IDs or visits"
        );
        ensure!(
            heap.balanced()
                && heap.drop.frees == if ranking { 1 } else { 3 }
                && heap.retained_bytes >= if ranking { 320 } else { 640 },
            "unbalanced or incomplete {side} report probe"
        );
    }
    Ok(())
}

fn outputs(pair: &Pair) -> [Value; 2] {
    pair.each_ref().map(|r| r.heap.answers.clone())
}

fn collect(full: &Path) -> Result<PathBuf> {
    let (plan, cases) = reference::design()?;
    paired::collect(
        NAME,
        plan,
        full,
        &MODES,
        &workloads(),
        |i, command| {
            let pair = paired::paired_probes(command, &MODES)?;
            check(&cases[i], &pair)?;
            Ok(pair)
        },
        |_, pair| outputs(pair),
    )
}

pub(super) fn replay(dir: &Path, details: bool) -> Result<Value> {
    let work = workloads();
    let (plan, cases) = reference::design()?;
    let study = Study::<Pair>::read(dir, NAME, AUDITED, plan, work.len())?;
    study.check_probes(|i, pair| check(&cases[i], pair))?;
    let mut rows = Vec::new();
    for (i, w) in work.iter().enumerate() {
        let pair = &study.probes[i];
        let answers = outputs(pair);
        let (stats, guard) = study.verify(i, dir, &MODES, w, &answers)?;
        let faster = calls::criteria(&stats.rounds, 10).met();
        let probes = pair.each_ref();
        let requests = probes.map(|r| r.heap.requests());
        let bytes = probes.map(|r| r.heap.build.allocated_bytes);
        let retained = probes.map(|r| r.heap.retained_bytes);
        let heap_ok = [bytes, requests, retained].iter().all(|[a, b]| b <= a);
        let a = &answers[0];
        let mut row = json!({
            "products":a["products"],"pool":a["pool"],"kind":a["kind"],"primary":i==PRIMARY,
            "scores":pair[0].audit["scores"],"score_bytes":a["score_bytes"],
            "allocated_bytes":bytes,"heap_requests":requests,"retained_bytes":retained,
            "guard":guard,"binding":study.runs[i].binding,
            "measurements":stats.request_costs("reports_per_second"),
            "decision":{"faster":faster,"heap_ok":heap_ok,"meets_all":faster && heap_ok}
        });
        if details {
            row["attempts"] = json!(study.runs[i].attempts);
        }
        rows.push(row);
    }
    Ok(study.report(rows, PRIMARY))
}

pub fn run(args: Args) -> Result<()> {
    let Some(report) = args.report(collect, replay)? else {
        return Ok(());
    };
    println!("Lists → CSR · whole reports at 1, 3, 5 and 10 · identical answers");
    println!("Six pairs · 200 warm reports per process · paired Δ = median of CSR minus Lists");
    for w in report["workloads"].as_array().context("missing reports")? {
        println!(
            "\n{} products · {} · {} · {} scores · faster: {}",
            w["products"],
            w["pool"].as_str().context("missing pool")?,
            w["kind"].as_str().context("missing report type")?,
            w["scores"],
            w["decision"]["faster"]
        );
        for (key, label) in [
            ("allocated_bytes", "Allocated bytes"),
            ("heap_requests", "Heap requests"),
            ("retained_bytes", "Retained bytes"),
        ] {
            println!("  {label} ↓ {} → {}", w[key][0], w[key][1]);
        }
        calls::print_report_costs(&w["measurements"])?;
    }
    println!(
        "Recommend CSR for Full Discovery at 2,877 products: {}",
        report["recommend_primary"]
    );
    Ok(())
}
