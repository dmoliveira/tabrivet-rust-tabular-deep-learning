//! Exact feature-first cosine against the same precomputed CSR queries.
use super::{
    calls::{self, Events},
    retail::{
        Args,
        search::{self, Job, PRIMARY, Study, design},
    },
};
use anyhow::{Context, Result, ensure};
use design::{CASES, K, PRECISIONS};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const NAME: &str = "inverted-cosine";
const PROTOCOL: &str = "cd0e56ca6533baabb84f851f615f01ff50324886646ed8e9fa32ffdb6ebdce57";
const AUDITED: &str = "d0759eb89e0ca47cbf1e4d1ac4acf4506fd8d720eb72f3ed04fd7d8fbe7b3331";
const MODES: [&str; 2] = ["rows", "postings"];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    output: Value,
    overlap: Value,
    calls: usize,
    index_bytes: usize,
    profile_bytes: usize,
    buffer_bytes: usize,
    events: Events,
}

// Independent CSV counts. The Int8 encoder drops 191 query coordinates on
// the large catalog. No product coordinates round to zero in either extract.
fn reference(i: usize) -> Value {
    let (features, visits, shared) = [
        (111_212, 472_171, 161_244),
        (111_212, 472_171, 161_244),
        (361_977, 11_087_929, 3_140_031),
        (361_786, 11_086_974, 3_140_011),
    ][i];
    let (zeros, enough) = [(33_975, 1_776), (838, 3_568)][i / 2];
    let sha256 = match i {
        0 | 1 => "09de813fb1bacaf82d6a6f5cf7fed5494cfd50abc2f95daf2abc69a6ce296f59",
        2 => "3932cb4fa9ea8cb21bf2f4abe9c74691766458a3f46e8a785c5d92f172912d56",
        _ => "b3a689ed62b15863519dccea1c44d2b70c4ba6b8d4e41d03e22146e10a8aad31",
    };
    json!({
        "shared":shared,"disjoint":CASES[i/2].eligible_pairs-shared,
        "zeros":zeros,"at_least_k":enough,"sha256":sha256,
        "work":{"query_nonzeros":features,"posting_visits":visits}
    })
}

fn plan() -> Result<Value> {
    let (mut plan, _) = search::profile_plan(NAME, PROTOCOL, &MODES)?;
    plan["overlap"] = json!([0, 1, 2, 3].map(reference));
    Ok(plan)
}

fn answers(i: usize) -> Value {
    let case = &CASES[i / 2];
    json!({
        "items":case.items,"precision":PRECISIONS[i%2],"results":case.results,
        "answers_sha256":case.answers_sha256[i%2]
    })
}

struct Layouts {
    index: [usize; 2],
    session: [usize; 2],
    profiles: usize,
    ids: usize,
}

impl Layouts {
    fn new(i: usize) -> Self {
        let case = &CASES[i / 2];
        let (n, d, z, p) = (case.items, case.width, case.product_nnz, i % 2);
        Self {
            index: [
                8 * (n + 1) + 8 * n + z * [8, 4][p],
                8 * (d + 1) + n * [12, 8][p] + z * [8, 5][p],
            ],
            session: [d * [4, 1][p] + K * 40, n * [8, 4][p] + K * 40],
            profiles: (case.shoppers + 1) * 8 + case.profile_nnz * 8,
            ids: case.active * 8,
        }
    }

    fn job(&self, i: usize) -> Job {
        Job {
            outputs: [0, 1].map(|side| {
                let mut output = answers(i);
                output["index_bytes"] = self.index[side].into();
                output["session_bytes"] = self.session[side].into();
                output["profile_bytes"] = self.profiles.into();
                output["id_bytes"] = self.ids.into();
                output
            }),
            buffers: self.session.map(|s| s + self.ids),
        }
    }
}

fn check_probes(i: usize, pair: &[Probe; 2]) -> Result<()> {
    let sizes = Layouts::new(i);
    for (side, probe) in pair.iter().enumerate() {
        let mut expected = reference(i);
        if side == 0 {
            expected["work"] = Value::Null;
        }
        ensure!(
            probe.calls == CASES[i / 2].shoppers
                && probe.output == answers(i)
                && probe.index_bytes == sizes.index[side]
                && probe.profile_bytes == sizes.profiles
                && probe.buffer_bytes == sizes.session[side] + sizes.ids,
            "changed inverted probe answers, calls or capacity"
        );
        ensure!(
            probe.overlap == expected,
            "changed overlap or posting visits"
        );
        ensure!(probe.events == Events::default(), "search allocated");
    }
    Ok(())
}

fn collect(full: &Path) -> Result<PathBuf> {
    search::collect(
        NAME,
        plan()?,
        full,
        &MODES,
        |i| Layouts::new(i).job(i),
        |i, command| {
            let pair = search::paired_probes(command, &MODES)?;
            check_probes(i, &pair)?;
            Ok(pair)
        },
    )
}

fn decision(
    rounds: &[[calls::Reading; 2]; 6],
    [old, new]: [usize; 2],
    [rows, postings]: [usize; 2],
) -> Value {
    let faster = calls::criteria(rounds, 10).met();
    let caller = new.saturating_sub(old) <= 16 << 10;
    let index = postings.saturating_sub(rows) <= rows / 10;
    json!({
        "faster":faster,"extra_fits_16_kib":caller,"index_within_10_percent":index,
        "meets_all":faster && caller && index
    })
}

pub(super) fn replay(dir: &Path, details: bool) -> Result<Value> {
    let study = Study::<[Probe; 2]>::read(dir, NAME, AUDITED, plan()?, 4)?;
    study.check_probes(check_probes)?;
    let mut rows = Vec::new();
    for (i, run) in study.runs.iter().enumerate() {
        let sizes = Layouts::new(i);
        let job = sizes.job(i);
        let (stats, guard) = study.verify(i, dir, &MODES, &job.workload(i), &job.outputs)?;
        let mut row = json!({
            "items":CASES[i/2].items,"precision":PRECISIONS[i%2],"outputs":job.outputs,
            "primary":i==PRIMARY,"guard":guard,"binding":run.binding,
            "index_bytes":sizes.index,"caller_bytes":job.buffers,"active_bytes":sizes.ids,
            "measurements":stats.shopper_costs([sizes.ids;2]),
            "decision":decision(&stats.rounds,job.buffers,sizes.index)
        });
        if details {
            row["attempts"] = json!(run.attempts);
        }
        rows.push(row);
    }
    Ok(study.report(rows, PRIMARY))
}

pub fn run(args: Args) -> Result<()> {
    let Some(report) = args.report(collect, replay)? else {
        return Ok(());
    };
    println!("Rows → Postings · identical ID and score bits · zero heap events after setup");
    for (i, w) in report["workloads"]
        .as_array()
        .context("missing workloads")?
        .iter()
        .enumerate()
    {
        let overlap = &report["plan"]["overlap"][i];
        println!(
            "{} products · {} · {} posting visits · {} disjoint eligible pairs · {} zero results",
            w["items"],
            w["precision"],
            overlap["work"]["posting_visits"],
            overlap["disjoint"],
            overlap["zeros"]
        );
        println!(
            "  Index bytes ↓ {} → {} · caller bytes ↓ {} → {} · faster: {}",
            w["index_bytes"][0],
            w["index_bytes"][1],
            w["caller_bytes"][0],
            w["caller_bytes"][1],
            w["decision"]["faster"]
        );
        calls::print_shopper_costs(&w["measurements"])?;
    }
    println!(
        "Recommend Postings on 2,877 products, Float32: {}",
        report["recommend_primary"]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_both_layouts_against_the_frozen_counts_and_limits() -> Result<()> {
        let protocol = include_str!("../../../benchmarks/inverted-cosine-protocol.md");
        for (i, (index, callers)) in [
            ([6704, 8056], [3940, 4032]),
            ([4380, 5801], [3241, 3520]),
            ([148152, 151108], [21640, 37424]),
            ([97096, 101308], [16216, 25916]),
        ]
        .into_iter()
        .enumerate()
        {
            let sizes = Layouts::new(i);
            assert_eq!(sizes.index, index);
            assert_eq!(sizes.job(i).buffers, callers);
            let overlap = reference(i);
            assert!(protocol.contains(overlap["sha256"].as_str().unwrap()));
            let mut pair = [0, 1].map(|side| Probe {
                output: answers(i),
                overlap: overlap.clone(),
                calls: CASES[i / 2].shoppers,
                index_bytes: index[side],
                profile_bytes: [916512, 2924640][i / 2],
                buffer_bytes: callers[side],
                events: Events::default(),
            });
            pair[0].overlap["work"] = Value::Null;
            check_probes(i, &pair)?;
            pair[1].overlap["work"]["posting_visits"] = 0.into();
            assert!(check_probes(i, &pair).is_err());
            pair[1].overlap = overlap;
            pair[0].events.frees = 1;
            assert!(check_probes(i, &pair).is_err());
        }
        Ok(())
    }

    #[test]
    fn resource_limits_are_inclusive_and_require_measured_peaks() {
        let row = |elapsed_ns| calls::Reading {
            elapsed_ns,
            peak_bytes: Some(1 << 20),
            ..Default::default()
        };
        let mut rounds = [[row(100), row(90)]; 6];
        let fits = [1, 16_385];
        assert_eq!(decision(&rounds, fits, [100, 110])["meets_all"], true);
        assert_eq!(decision(&rounds, fits, [99, 109])["meets_all"], false);
        assert_eq!(
            decision(&rounds, [1, 16_386], [100, 110])["meets_all"],
            false
        );
        rounds[0][1].peak_bytes = None;
        assert_eq!(decision(&rounds, fits, [100, 110])["meets_all"], false);
    }
}
