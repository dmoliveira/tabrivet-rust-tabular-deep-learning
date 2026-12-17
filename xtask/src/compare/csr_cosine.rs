//! Matched dense and CSR cosine searches. Replay needs no executable or CSV.
#[path = "../../../benchmarks/native/csr_cosine/design.rs"]
mod design;

use super::{
    calls::{self, BoundLedger, Events, Guard, builds, json_digest},
    digest, requests,
    retail::{Args, FLAGS, ISOLATION, RESULTS, check_csv},
    valid_hash,
};
use crate::{artifact, output_dir};
use anyhow::{Context, Result, ensure};
use design::{BUDGET, CASES, CUTOFF, Case, K, PRECISIONS};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const FILE: &str = "csr-cosine.json.gz";
const PROTOCOL: &str = "45282ee2e177943cbef11638174c44cab56eedbaffec34a4a494aa64726cbb8f";
const REQUESTS: &str = "79bd27f5d712b4ca86dc0df184cef17e133589b55ca23f1097eff177528582f2";
const AUDITED: &str = "55581b4355910776aeac553d687c7458c869c8630b50999d5dcc3856874ab224";
const MODES: [&str; 2] = ["dense", "csr"];
const PRIMARY: usize = 2;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    plan: Value,
    worker_sha256: String,
    probe_sha256: String,
    probes: [Probe; 4],
    probe_binding: String,
    runs: [BoundLedger; 4],
}

// Verify a second pass in a separate process, with the allocation counter
// installed only in that executable. This has no effect on either clock.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    output: Value,
    calls: usize,
    session_bytes: usize,
    events: Events,
}

fn plan() -> Result<Value> {
    let dir = Path::new(RESULTS);
    ensure!(
        digest(Path::new("benchmarks/csr-cosine-protocol.md"))? == PROTOCOL
            && digest(Path::new("benchmarks/story-filter-isolation.md"))? == ISOLATION
            && digest(&dir.join(requests::ARCHIVE))? == REQUESTS,
        "changed cosine protocol or source archive"
    );
    let csv = requests::archived(dir)?
        .map(|study| json!({"catalog":study.catalog_sha256,"events":study.events_sha256}));
    Ok(json!({
        "version":1, "protocol_sha256":PROTOCOL,"guard_sha256":ISOLATION,
        "csv_sha256":csv,"cases":CASES,"cutoff":CUTOFF,"active_days":7,"exclude_seen":true,
        "max_bytes":BUDGET,"k":K,"sides":MODES,"precisions":PRECISIONS,
        "build":FLAGS,"threads":1,"clocks":["throughput","latency"],"warmups":1,"pairs":6,
        "primary":[2877,"f32"]
    }))
}

// Derive the expected byte counts from the frozen dimensions, independently
// of the worker. Both catalogs retain all nonzero terms after Int8 rounding.
struct Workload {
    case: &'static Case,
    precision: &'static str,
    answers: &'static str,
    index: [usize; 2],
    profiles: [usize; 2],
    ids: usize,
    session: usize,
}

impl Workload {
    fn new(i: usize) -> Self {
        let case = &CASES[i / 2];
        let p = i % 2;
        let (n, d, q) = (case.items, case.width, case.shoppers);
        let bytes = [4, 1][p];
        Self {
            case,
            precision: PRECISIONS[p],
            answers: case.answers_sha256[p],
            index: [
                n * (d * bytes + 8),
                (n + 1) * 8 + n * 8 + case.product_nnz * [8, 4][p],
            ],
            profiles: [q * d * 4, (q + 1) * 8 + case.profile_nnz * 8],
            ids: case.active * 2 * 8,
            // One query row plus 24 bytes per heap slot and 16 per hit.
            session: d * bytes + K * 40,
        }
    }

    fn log(&self, dir: &Path) -> PathBuf {
        dir.join(format!(
            "{}-{}-builds.jsonl",
            self.case.items, self.precision
        ))
    }

    fn outputs(&self) -> [Value; 2] {
        [0, 1].map(|side| {
            json!({
                "items":self.case.items,"precision":self.precision,
                "answers_sha256":self.answers,"results":self.case.results,
                "index_bytes":self.index[side],"profile_bytes":self.profiles[side],
                "session_bytes":side*self.session,"id_bytes":self.ids
            })
        })
    }

    fn check_probe(&self, probe: &Probe) -> Result<()> {
        ensure!(
            probe.output
                == json!({
                    "items":self.case.items, "precision":self.precision,
                    "answers_sha256":self.answers, "results":self.case.results
                })
                && probe.calls == self.case.shoppers
                && probe.session_bytes == self.session
                && probe.events == Events::default(),
            "unexpected CSR allocation probe for {} products, {}",
            self.case.items,
            self.precision
        );
        Ok(())
    }

    fn verify(&self, run: &BoundLedger) -> Result<(calls::Summary, Value)> {
        run.attempts.verify(
            &MODES,
            self.case.passes * self.case.shoppers,
            [Some(self.ids), Some(self.ids + self.session)],
        )
    }

    fn resident(&self) -> [usize; 2] {
        [0, 1].map(|i| self.index[i] + self.profiles[i])
    }
}

fn collect(plan: &Value, full: &Path) -> Result<PathBuf> {
    ensure!(
        cfg!(all(unix, target_pointer_width = "64")),
        "collection requires 64-bit Unix with ps"
    );
    let dirs = [Path::new("examples/retail"), full];
    let check = || -> Result<()> {
        for (i, dir) in dirs.iter().enumerate() {
            check_csv(dir, &plan["csv_sha256"][i])?;
        }
        Ok(())
    };
    check()?;
    let worker = artifact("csr_cosine", &FLAGS)?;
    let allocator = artifact("csr_cosine_alloc", &FLAGS)?;
    let worker_sha256 = digest(&worker)?;
    let probe_sha256 = digest(&allocator)?;
    ensure!(
        worker_sha256 != probe_sha256,
        "expected a separate allocation probe"
    );
    let out = output_dir("csr-cosine.")?;
    println!(
        "Saving matched CSR and dense measurements in {}",
        out.display()
    );
    let probe = |i| -> Result<Probe> {
        let w = Workload::new(i);
        let result = Command::new(&allocator)
            .env("RAYON_NUM_THREADS", "1")
            .arg(dirs[i / 2])
            .arg(w.precision)
            .stderr(Stdio::inherit())
            .output()?;
        ensure!(result.status.success(), "CSR allocation probe failed");
        let probe = serde_json::from_slice(&result.stdout)?;
        w.check_probe(&probe)?;
        Ok(probe)
    };
    let probes = [probe(0)?, probe(1)?, probe(2)?, probe(3)?];
    let probe_binding = json_digest(&(plan, &probe_sha256, &probes))?;
    ensure!(
        digest(&allocator)? == probe_sha256,
        "allocation probe changed"
    );
    check()?;
    let measure = |i| -> Result<BoundLedger> {
        let w = Workload::new(i);
        let log = w.log(&out);
        let outputs = w.outputs();
        println!(
            "{} products · {} · throughput then latency",
            w.case.items, w.precision
        );
        let clocks = calls::measure_by_side(
            |_| {
                let mut cmd = Command::new(&worker);
                cmd.env("RAYON_NUM_THREADS", "1")
                    .arg(dirs[i / 2])
                    .arg(w.precision);
                cmd
            },
            &MODES,
            MODES,
            w.case.passes,
            outputs.each_ref(),
            Some(Guard::new(&log)?),
        )?;
        check()?;
        ensure!(
            digest(&worker)? == worker_sha256,
            "worker changed during collection"
        );
        let run = BoundLedger::capture(plan, &worker_sha256, &outputs, &log, &clocks)?;
        w.verify(&run)?;
        Ok(run)
    };
    let runs = [measure(0)?, measure(1)?, measure(2)?, measure(3)?];
    let study = Study {
        plan: plan.clone(),
        worker_sha256,
        probe_sha256,
        probes,
        probe_binding,
        runs,
    };
    builds::save(&out.join(FILE), &study)?;
    Ok(out)
}

fn decision(rounds: &[[calls::Reading; 2]; 6], [dense, csr]: [usize; 2]) -> Value {
    let faster = calls::criteria(rounds, 10).met();
    let half = csr <= dense / 2;
    let peak = calls::peak_delta_twice(rounds).map(|d| d <= -2 * (8 << 20));
    json!({
        "faster":faster,"storage_halved":half,"peak_down_8_mib":peak,
        "meets_all":faster && half && peak == Some(true)
    })
}

pub(super) fn replay(dir: &Path, details: bool) -> Result<Value> {
    let study: Study = builds::read(dir, FILE, AUDITED)?;
    ensure!(
        study.plan == plan()?
            && valid_hash(&study.worker_sha256)
            && valid_hash(&study.probe_sha256)
            && !study
                .worker_sha256
                .eq_ignore_ascii_case(&study.probe_sha256),
        "wrong design or binary digests"
    );
    for (i, probe) in study.probes.iter().enumerate() {
        Workload::new(i).check_probe(probe)?;
    }
    ensure!(
        study.probe_binding == json_digest(&(&study.plan, &study.probe_sha256, &study.probes))?,
        "changed CSR probe binding"
    );
    let mut rows = Vec::new();
    for (i, run) in study.runs.iter().enumerate() {
        let w = Workload::new(i);
        let outputs = w.outputs();
        let local = (dir != Path::new(RESULTS)).then(|| w.log(dir));
        run.check_binding(&study.plan, &study.worker_sha256, &outputs, local)?;
        let (stats, guard) = w.verify(run)?;
        let [dense, csr] = w.resident();
        let mut row = json!({
            "items":w.case.items,"precision":w.precision,"outputs":outputs,"guard":guard,
            "binding":run.binding,"primary":i==PRIMARY,
            "index_and_profiles_bytes":[dense,csr],
            "storage_saved_percent":100. * (dense as f64 - csr as f64) / dense as f64,
            "measurements":stats.shopper_costs([w.ids;2]),
            "decision":decision(&stats.rounds,[dense,csr])
        });
        if details {
            row["attempts"] = json!(run.attempts);
        }
        rows.push(row);
    }
    Ok(json!({
        "plan":study.plan,"worker_sha256":study.worker_sha256,
        "probe_sha256":study.probe_sha256,"probes":study.probes,"probe_binding":study.probe_binding,
        "recommend_primary":rows[PRIMARY]["decision"]["meets_all"],"workloads":rows
    }))
}

pub fn run(args: Args) -> Result<()> {
    let Some(report) = args.report(|full| collect(&plan()?, full), replay)? else {
        return Ok(());
    };
    for i in 0..4 {
        let w = Workload::new(i);
        let row = &report["workloads"][i];
        let m = &row["measurements"];
        println!(
            "{} products · {} · Dense → CSR · {} identical results per pass",
            w.case.items, w.precision, w.case.results
        );
        println!(
            "  Index bytes ↓ {} → {} · profiles ↓ {} → {} · retained caller ↓ {} → {}",
            w.index[0],
            w.index[1],
            w.profiles[0],
            w.profiles[1],
            w.ids,
            w.ids + w.session
        );
        println!(
            "  Separate CSR probe: zero heap events in {} calls",
            report["probes"][i]["calls"]
        );
        calls::print_shopper_costs(m)?;
        println!(
            "    Storage saved: {:.2}% · faster: {}",
            row["storage_saved_percent"]
                .as_f64()
                .context("missing storage comparison")?,
            row["decision"]["faster"]
        );
    }
    println!(
        "Recommend CSR for 2,877 products, Float32: {}",
        report["recommend_primary"]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_match_the_frozen_design_and_independent_storage_counts() {
        let protocol = include_str!("../../../benchmarks/csr-cosine-protocol.md");
        for case in &CASES {
            for hash in [
                case.products_sha256,
                case.profiles_sha256,
                case.eligible_sha256,
            ]
            .into_iter()
            .chain(case.answers_sha256)
            {
                assert_eq!(protocol.matches(hash).count(), 1);
            }
        }
        for (i, (bytes, profiles, scratch)) in [
            (6704, 916512, 2932),
            (4380, 916512, 2233),
            (148152, 2924640, 9232),
            (97096, 2924640, 3808),
        ]
        .into_iter()
        .enumerate()
        {
            let w = Workload::new(i);
            assert_eq!(
                (w.index[1], w.profiles[1], w.session),
                (bytes, profiles, scratch)
            );
            assert_eq!(
                w.outputs()[0]["answers_sha256"],
                w.outputs()[1]["answers_sha256"]
            );
        }
        let primary = Workload::new(PRIMARY);
        assert_eq!((primary.case.items, primary.precision), (2877, "f32"));
    }

    #[test]
    fn recommendation_needs_all_three_inclusive_gates() {
        let reading = |elapsed_ns, p99, mib: u64| calls::Reading {
            elapsed_ns,
            latency_ns: [0, 0, p99],
            peak_bytes: Some(mib << 20),
            ..Default::default()
        };
        let mut rounds = [[reading(100, 100, 24), reading(90, 105, 16)]; 6];
        rounds[0][1].elapsed_ns = 100;
        let accepted = decision(&rounds, [101, 50]);
        assert_eq!(accepted["meets_all"], true);
        assert_eq!(decision(&rounds, [101, 51])["meets_all"], false);
        for pair in &mut rounds[2..5] {
            *pair[1].peak_bytes.as_mut().unwrap() += 1;
        }
        let missed = decision(&rounds, [100, 50]);
        assert_eq!(missed["faster"], true);
        assert_eq!(missed["meets_all"], false);
        rounds[1][1].elapsed_ns = 100;
        assert_eq!(decision(&rounds, [100, 50])["faster"], false);
        rounds[1][1].elapsed_ns = 90;
        rounds[3][0].peak_bytes = None;
        let missing = decision(&rounds, [100, 50]);
        assert_eq!(missing["peak_down_8_mib"], Value::Null);
        assert_eq!(missing["faster"], false);
        assert_eq!(missing["meets_all"], false);
    }

    #[test]
    fn reject_partial_pass_changed_precision_or_one_heap_event() -> Result<()> {
        let w = Workload::new(PRIMARY);
        let mut probe = Probe {
            output: json!({"items":2877,"precision":"f32","answers_sha256":w.answers,"results":180100}),
            calls: 3602,
            session_bytes: 9232,
            events: Events::default(),
        };
        w.check_probe(&probe)?;
        assert!(Workload::new(PRIMARY + 1).check_probe(&probe).is_err());
        probe.calls -= 1;
        assert!(w.check_probe(&probe).is_err());
        probe.calls += 1;
        probe.events.reallocations = 1;
        assert!(w.check_probe(&probe).is_err());
        Ok(())
    }
}
