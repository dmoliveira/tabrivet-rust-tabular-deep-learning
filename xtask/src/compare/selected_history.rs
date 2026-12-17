//! Compare owned purchase counts from a resident log, one request list at a time.
use super::{
    calls::{self, BoundLedger, Events, Guard, builds, json_digest},
    digest, invoke, read_json,
    retail::{Args, FLAGS, ISOLATION, RESULTS, check_csv},
    valid_hash,
};
use crate::{artifact, output_dir};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const PROTOCOL: &str = "d2154fe08a7f592a5cb7460cc0e3edf3d378565735062d0c70656fe83e9dccb6";
pub(super) const ANCHORS: &str = "e175ab4dea7309ce15d847271b3686a6c2f5ab268b950d240864409002102fca";
const FILE: &str = "selected-history.json.gz";
const AUDITED: &str = "7b531872c8fcbdd92db7e4b270f252e4f9fc72f9cfb41533afeff4e0d53d52e0";
const SIDES: [&str; 2] = ["snapshot", "direct"];
const CALLS: usize = 256;
const CUTOFF: u32 = 304;
const RATE: &str = "requests_per_second";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    plan: Value,
    worker_sha256: String,
    probe_sha256: String,
    probes: Vec<[Probe; 2]>,
    probe_binding: String,
    runs: Vec<BoundLedger>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    output: Value,
    events: Events,
}

fn plan() -> Result<Value> {
    let reference = Path::new("benchmarks/selected-history-anchors.json");
    ensure!(
        digest(Path::new("benchmarks/selected-history-protocol.md"))? == PROTOCOL
            && digest(Path::new("benchmarks/story-filter-isolation.md"))? == ISOLATION
            && digest(reference)? == ANCHORS,
        "changed selected history protocol or reference"
    );
    Ok(json!({
        "version":1,"protocol_sha256":PROTOCOL,"guard_sha256":ISOLATION,
        "anchors_sha256":ANCHORS,"reference":read_json(reference)?,
        "sides":SIDES,"build":FLAGS,"threads":1,"timed_cutoff":CUTOFF,"calls":CALLS,
        "clocks":["throughput","latency"],"warmups":1,"pairs":6,"primary":[2877,"single"]
    }))
}

struct Case<'a> {
    catalog: usize,
    products: u64,
    cutoff: u32,
    query: &'a str,
    bytes: u64,
    outputs: [Value; 2],
}

impl<'a> Case<'a> {
    // The immutable reference is ordered by catalog, cutoff, then request size.
    fn new(plan: &'a Value, i: usize) -> Result<Self> {
        let catalog = i / 6;
        let data = &plan["reference"]["catalogs"][catalog];
        let products = data["products"].as_u64().context("missing catalog size")?;
        let case = &data["cases"][i % 6];
        Ok(Self {
            catalog,
            products,
            cutoff: serde_json::from_value(case["cutoff"].clone())?,
            query: case["query"].as_str().context("missing request list")?,
            bytes: case["logical_csr_bytes"].as_u64().context("missing size")?,
            outputs: SIDES.map(|mode| json!({"products":products, "mode":mode, "case":case})),
        })
    }

    fn log(&self, dir: &Path) -> PathBuf {
        dir.join(format!("{}-{}-builds.jsonl", self.products, self.query))
    }

    fn worker(&self, binary: &Path, dirs: &[&Path; 2]) -> Command {
        let mut command = Command::new(binary);
        command
            .env("RAYON_NUM_THREADS", "1")
            .arg(dirs[self.catalog])
            .arg(self.cutoff.to_string())
            .arg(self.query);
        command
    }

    fn check_probe(&self, i: usize, probe: &Probe) -> Result<()> {
        let e = probe.events;
        ensure!(
            probe.output == self.outputs[i]
                && e.allocations >= 2
                && e.allocations == e.frees
                && e.allocated_bytes >= self.bytes
                && e.allocated_bytes == e.freed_bytes
                && e.allocations.checked_add(e.reallocations).is_some(),
            "wrong answer or unbalanced allocation probe: {} products, day {}, {} {}",
            self.products,
            self.cutoff,
            self.query,
            SIDES[i]
        );
        Ok(())
    }
}

fn collect(full: &Path) -> Result<PathBuf> {
    ensure!(
        cfg!(all(unix, target_pointer_width = "64")),
        "collection requires 64-bit Unix with ps"
    );
    let plan = plan()?;
    let dirs = [Path::new("examples/retail"), full];
    let check_data = || -> Result<()> {
        for (i, dir) in dirs.iter().enumerate() {
            check_csv(dir, &plan["reference"]["catalogs"][i]["csv_sha256"])?;
        }
        Ok(())
    };
    check_data()?;
    let worker = artifact("selected_history", &FLAGS)?;
    let allocator = artifact("selected_history_alloc", &FLAGS)?;
    let worker_sha256 = digest(&worker)?;
    let probe_sha256 = digest(&allocator)?;
    ensure!(worker_sha256 != probe_sha256, "expected a separate probe");
    let out = output_dir("selected-history.")?;
    println!("Saving ordered history requests in {}", out.display());
    let mut probes = Vec::new();
    for i in 0..12 {
        let case = Case::new(&plan, i)?;
        let probe = |side: usize| -> Result<Probe> {
            let value = invoke(case.worker(&allocator, &dirs).arg(SIDES[side]))?;
            let probe = serde_json::from_value(value)?;
            case.check_probe(side, &probe)?;
            Ok(probe)
        };
        probes.push([probe(0)?, probe(1)?]);
    }
    ensure!(digest(&allocator)? == probe_sha256, "probe changed");
    check_data()?;
    let probe_binding = json_digest(&(&plan, &probe_sha256, &probes))?;
    let mut runs = Vec::new();
    for i in 0..12 {
        let case = Case::new(&plan, i)?;
        if case.cutoff != CUTOFF {
            continue;
        }
        println!(
            "{} products · {} · throughput then latency",
            case.products, case.query
        );
        let log = case.log(&out);
        let clocks = calls::measure_by_side(
            |_| case.worker(&worker, &dirs),
            &SIDES,
            SIDES,
            CALLS,
            case.outputs.each_ref(),
            Some(Guard::new(&log)?),
        )?;
        check_data()?;
        ensure!(digest(&worker)? == worker_sha256, "worker changed");
        let run = BoundLedger::capture(&plan, &worker_sha256, &case.outputs, &log, &clocks)?;
        run.attempts.verify(&SIDES, CALLS, [None; 2])?;
        runs.push(run);
    }
    let study = Study {
        plan,
        worker_sha256,
        probe_sha256,
        probes,
        probe_binding,
        runs,
    };
    builds::save(&out.join(FILE), &study)?;
    Ok(out)
}

fn decision(rounds: &[[calls::Reading; 2]; 6], [snapshot, direct]: [u64; 2]) -> Value {
    let faster = calls::criteria(rounds, 10).met();
    let less = direct <= snapshot / 10;
    json!({"faster":faster, "allocated_down_90_percent":less, "meets_all":faster && less})
}

pub(super) fn replay(dir: &Path, details: bool) -> Result<Value> {
    let study: Study = builds::read(dir, FILE, AUDITED)?;
    ensure!(
        study.plan == plan()?
            && valid_hash(&study.worker_sha256)
            && valid_hash(&study.probe_sha256)
            && !study
                .worker_sha256
                .eq_ignore_ascii_case(&study.probe_sha256)
            && study.probes.len() == 12
            && study.runs.len() == 6
            && study.probe_binding
                == json_digest(&(&study.plan, &study.probe_sha256, &study.probes))?,
        "changed history plan, binaries, probes or schedule"
    );
    let mut rows = Vec::new();
    let mut runs = study.runs.iter();
    let mut recommend = None;
    for (i, probes) in study.probes.iter().enumerate() {
        let case = Case::new(&study.plan, i)?;
        for (side, probe) in probes.iter().enumerate() {
            case.check_probe(side, probe)?;
        }
        if case.cutoff != CUTOFF {
            continue;
        }
        let run = runs.next().context("incomplete history collection")?;
        let local = (dir != Path::new(RESULTS)).then(|| case.log(dir));
        run.check_binding(&study.plan, &study.worker_sha256, &case.outputs, local)?;
        let (stats, guard) = run.attempts.verify(&SIDES, CALLS, [None; 2])?;
        let allocated = probes.each_ref().map(|p| p.events.allocated_bytes);
        let requests = probes
            .each_ref()
            .map(|p| p.events.allocations + p.events.reallocations);
        let decision = decision(&stats.rounds, allocated);
        let primary = case.products == 2877 && case.query == "single";
        if primary {
            recommend = decision["meets_all"].as_bool();
        }
        let mut row = json!({
            "products":case.products, "case":case.outputs[0]["case"], "primary":primary,
            "heap_requests":requests,"allocated_bytes":allocated,
            "measurements":stats.request_costs(RATE),"decision":decision,
            "binding":run.binding,"guard":guard
        });
        if details {
            row["attempts"] = json!(run.attempts);
        }
        rows.push(row);
    }
    ensure!(
        runs.next().is_none() && recommend.is_some(),
        "wrong timed cases"
    );
    Ok(json!({
        "plan":study.plan,"worker_sha256":study.worker_sha256,"probe_sha256":study.probe_sha256,
        "probes":study.probes,"probe_binding":study.probe_binding,
        "recommend_primary":recommend,"workloads":rows
    }))
}

pub fn run(args: Args) -> Result<()> {
    let Some(report) = args.report(collect, replay)? else {
        return Ok(());
    };
    println!("Snapshot → Direct · 12 identical histories · 24 independent allocation probes");
    for w in report["workloads"]
        .as_array()
        .context("missing workloads")?
    {
        let case = &w["case"];
        println!(
            "{} products · {} · {} rows · {} logical CSR bytes",
            w["products"], case["query"], case["rows"], case["logical_csr_bytes"]
        );
        println!(
            "  Heap requests ↓ {} → {} · allocated bytes ↓ {} → {} · faster: {}",
            w["heap_requests"][0],
            w["heap_requests"][1],
            w["allocated_bytes"][0],
            w["allocated_bytes"][1],
            w["decision"]["faster"]
        );
        calls::print_costs(&w["measurements"], "request", RATE)?;
    }
    println!(
        "Recommend direct lookup for 2,877 products, one shopper: {}",
        report["recommend_primary"]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommendation_needs_all_six_peaks_and_at_least_ninety_percent_less_heap() {
        let side = |elapsed_ns| calls::Reading {
            elapsed_ns,
            latency_ns: [0, 0, 100],
            peak_bytes: Some(1 << 20),
            ..Default::default()
        };
        let mut rounds = [[side(100), side(90)]; 6];
        rounds[0][1].elapsed_ns = 102;
        assert_eq!(decision(&rounds, [1000, 100])["meets_all"], true);
        assert_eq!(decision(&rounds, [999, 100])["meets_all"], false);
        rounds[0][0].peak_bytes = None;
        assert_eq!(decision(&rounds, [1000, 1])["faster"], false);
    }
}
