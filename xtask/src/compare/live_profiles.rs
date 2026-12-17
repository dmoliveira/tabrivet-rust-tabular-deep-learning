//! Borrowed intermediates versus owned one-row matrices, from ID to ranked list.
use super::{
    calls::{self, Events},
    csr_cosine, digest, invoke, read_json,
    retail::{
        Args, FLAGS, ISOLATION,
        search::{self, Job, PRIMARY, Study, design},
    },
    selected_history::ANCHORS,
};
use anyhow::{Context, Result, ensure};
use design::{BUDGET, CASES, CUTOFF, K, PRECISIONS};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const NAME: &str = "live-profiles";
const PROTOCOL: &str = "fb0264c098999e48911db3bf00189e6f46aa1294dfaf7422e4c17d0648461e4f";
const HOST: &str = "436049ccb2fd6ba54e0be3bb125d6938c529539ca28291b709ea2b09ba9cb117";
const AUDITED: &str = "16f1c097f07a717b30f81ea96d40f80e80fa6ec2dec330d529350424359e1ed0";
const MODES: [&str; 2] = ["owned", "borrowed"];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    output: Value,
    calls: usize,
    buffer_bytes: usize,
    events: Events,
}

fn plan() -> Result<Value> {
    let anchors = Path::new("benchmarks/selected-history-anchors.json");
    ensure!(
        digest(Path::new("benchmarks/live-profiles-protocol.md"))? == PROTOCOL
            && digest(Path::new("benchmarks/retail-collection.md"))? == HOST
            && digest(Path::new("benchmarks/story-filter-isolation.md"))? == ISOLATION
            && digest(Path::new("benchmarks/csr-cosine-protocol.md"))? == csr_cosine::PROTOCOL
            && digest(anchors)? == ANCHORS,
        "changed live profile protocol or reference"
    );
    let reference = read_json(anchors)?;
    let data = &reference["catalogs"];
    let history = [0, 1].map(|i| &data[i]["cases"][5]);
    for (i, row) in history.iter().enumerate() {
        ensure!(
            data[i]["products"] == CASES[i].items
                && row["cutoff"] == CUTOFF
                && row["query"] == "all"
                && row["rows"] == CASES[i].shoppers
                && row["empty_rows"] == 0,
            "unexpected history request"
        );
    }
    Ok(json!({
        "version":1,"protocol_sha256":PROTOCOL,"guard_sha256":ISOLATION,
        "collection_sha256":HOST,"anchors_sha256":ANCHORS,"cosine_sha256":csr_cosine::PROTOCOL,
        "csv_sha256":[&data[0]["csv_sha256"],&data[1]["csv_sha256"]],
        "history":history,"cases":CASES,"cutoff":CUTOFF,"active_days":7,"exclude_seen":true,
        "max_bytes":BUDGET,"k":K,"sides":MODES,"precisions":PRECISIONS,
        "build":FLAGS,"threads":1,"clocks":["throughput","latency"],"warmups":1,"pairs":6,
        "primary":[2877,"f32"]
    }))
}

fn job(i: usize, history: &Value) -> Job {
    let case = &CASES[i / 2];
    let p = i % 2;
    // The current list of eligible IDs is private. The active list is shared.
    let ids = 8 * case.active;
    let search = case.width * [4, 1][p] + 40 * K;
    let counts = 12 * case.items;
    let profile = 8 * case.width;
    Job {
        outputs: [0, 1].map(|side| {
            json!({
                "items":case.items,"precision":PRECISIONS[p],"mode":MODES[side],
                "history_sha256":history[i/2]["sha256"],"profiles_sha256":case.profiles_sha256,
                "eligible_sha256":case.eligible_sha256,"answers_sha256":case.answers_sha256[p],
                "results":case.results,"history_bytes":side*counts,"profile_bytes":side*profile,
                "id_bytes":ids,"session_bytes":search
            })
        }),
        buffers: [ids + search, ids + search + counts + profile],
    }
}

fn check_probes(i: usize, history: &Value, pair: &[Probe; 2]) -> Result<()> {
    let case = &CASES[i / 2];
    let w = job(i, history);
    for (side, probe) in pair.iter().enumerate() {
        ensure!(
            probe.output == w.outputs[side]
                && probe.buffer_bytes == w.buffers[side]
                && probe.calls == case.shoppers,
            "changed live probe answers, calls or workspace"
        );
    }
    // Two offsets per one-row matrix and at least the stored pairs.
    let counts = history[i / 2]["nonzeros"]
        .as_u64()
        .context("missing count")?;
    let minimum = 32 * case.shoppers as u64 + 8 * (counts + case.profile_nnz as u64);
    let owned = pair[0].events;
    ensure!(
        owned.allocations >= case.shoppers as u64
            && owned.allocations == owned.frees
            && owned.allocated_bytes >= minimum
            && owned.allocated_bytes == owned.freed_bytes
            && owned.allocations.checked_add(owned.reallocations).is_some(),
        "incomplete or unbalanced owned allocations"
    );
    ensure!(
        pair[1].events == Events::default(),
        "borrowed request allocated"
    );
    Ok(())
}

fn collect(full: &Path) -> Result<PathBuf> {
    let plan = plan()?;
    let history = plan["history"].clone();
    search::collect(
        NAME,
        plan,
        full,
        &MODES,
        |i| job(i, &history),
        |i, command| {
            let probe = |mode: &str| -> Result<Probe> {
                Ok(serde_json::from_value(invoke(command().arg(mode))?)?)
            };
            let pair = [probe(MODES[0])?, probe(MODES[1])?];
            check_probes(i, &history, &pair)?;
            Ok(pair)
        },
    )
}

fn decision(rounds: &[[calls::Reading; 2]; 6], [owned, borrowed]: [usize; 2]) -> Value {
    let faster = calls::criteria(rounds, 10).met();
    let fits = borrowed.saturating_sub(owned) <= 64 << 10;
    json!({"faster":faster,"extra_fits_64_kib":fits,"meets_all":faster && fits})
}

pub(super) fn replay(dir: &Path, details: bool) -> Result<Value> {
    let study = Study::<[Probe; 2]>::read(dir, NAME, AUDITED, plan()?)?;
    let history = &study.plan["history"];
    study.check_probes(|i, pair| check_probes(i, history, pair))?;
    let mut rows = Vec::new();
    for (i, run) in study.runs.iter().enumerate() {
        let w = job(i, history);
        let (stats, guard) = study.verify(i, dir, &MODES, &w)?;
        let probes = study.probes[i].each_ref();
        let requests = probes.map(|p| p.events.allocations + p.events.reallocations);
        let allocated = probes.map(|p| p.events.allocated_bytes);
        let mut row = json!({
            "items":CASES[i/2].items,"precision":PRECISIONS[i%2],"outputs":w.outputs,
            "primary":i==PRIMARY,"guard":guard,"binding":run.binding,
            "heap_requests":requests,"allocated_bytes":allocated,"caller_bytes":w.buffers,
            "measurements":stats.shopper_costs([CASES[i/2].active*8;2]),
            "decision":decision(&stats.rounds,w.buffers)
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
    let Some(report) = args.report(collect, replay)? else {
        return Ok(());
    };
    println!("Owned → Borrowed · one live request per shopper · identical ranked scores");
    for w in report["workloads"]
        .as_array()
        .context("missing workloads")?
    {
        println!(
            "{} products · {} · caller bytes {} → {} · faster: {}",
            w["items"],
            w["precision"],
            w["caller_bytes"][0],
            w["caller_bytes"][1],
            w["decision"]["faster"]
        );
        println!(
            "  One pass · heap requests ↓ {} → {} · allocated bytes ↓ {} → {}",
            w["heap_requests"][0],
            w["heap_requests"][1],
            w["allocated_bytes"][0],
            w["allocated_bytes"][1]
        );
        calls::print_shopper_costs(&w["measurements"])?;
    }
    println!(
        "Recommend for latency on 2,877 products, Float32: {}",
        report["recommend_primary"]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_changed_capacity_ranked_bits_or_balanced_heap_traffic() -> Result<()> {
        let data: Value = serde_json::from_str(include_str!(
            "../../../benchmarks/selected-history-anchors.json"
        ))?;
        let history = json!([
            data["catalogs"][0]["cases"][5],
            data["catalogs"][1]["cases"][5]
        ]);
        for (i, expected) in [[3940, 7340], [3241, 6641], [21640, 70628], [16216, 65204]]
            .into_iter()
            .enumerate()
        {
            let w = job(i, &history);
            assert_eq!(w.buffers, expected);
            let mut pair = [0, 1].map(|side| Probe {
                output: w.outputs[side].clone(),
                calls: CASES[i / 2].shoppers,
                buffer_bytes: expected[side],
                events: Events::default(),
            });
            let valid = Events {
                allocations: 30000,
                frees: 30000,
                allocated_bytes: 8000000,
                freed_bytes: 8000000,
                ..Default::default()
            };
            pair[0].events = valid;
            check_probes(i, &history, &pair)?;
            pair[1].events = valid;
            assert!(check_probes(i, &history, &pair).is_err());
            pair[1].events = Events::default();
            pair[0].buffer_bytes += 1;
            assert!(check_probes(i, &history, &pair).is_err());
            pair[0].buffer_bytes -= 1;
            pair[1].output["answers_sha256"] = json!(CASES[i / 2].answers_sha256[1 - i % 2]);
            assert!(check_probes(i, &history, &pair).is_err());
        }
        Ok(())
    }

    #[test]
    fn extra_workspace_limit_is_inclusive_and_peaks_are_required() {
        let r = |elapsed_ns| calls::Reading {
            elapsed_ns,
            peak_bytes: Some(1 << 20),
            ..Default::default()
        };
        let mut rounds = [[r(100), r(90)]; 6];
        assert_eq!(decision(&rounds, [100, 65636])["meets_all"], true);
        assert_eq!(decision(&rounds, [100, 65637])["meets_all"], false);
        rounds[2][0].peak_bytes = None;
        assert_eq!(decision(&rounds, [100, 65636])["meets_all"], false);
    }
}
