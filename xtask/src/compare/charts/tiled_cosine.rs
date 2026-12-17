//! Reconcile measured heap deltas with logical slot counts. Check work
//! against both the earlier whole-list pass and the independent CSV counts.
use super::{
    generated, grouped, panel,
    shopper::{CATALOGS, bars, change},
};
use crate::compare::{calls::Events, digest};
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{fmt::Write, fs, path::Path};

const AUDITED: &str = "25ebcbf355d3ececb0cc01dd4a104c88a7c5546b7da2a9e4eaa10afb04d316a4";
const LABELS: [&str; 2] = ["Whole", "Tiled"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    protocol_sha256: String,
    calls: u64,
    index_bytes: u64,
    answers: Value,
    csv: Value,
    whole: Side,
    tiled: Side,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Side {
    width: u64,
    caller_bytes: u64,
    setup: Events,
    search: Events,
    drop: Events,
    work: Work,
}

#[derive(Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Work {
    tiles: u64,
    sums: u64,
    lists: u64,
    visits: u64,
    eligible: u64,
}

impl Side {
    fn balanced(&self, bytes: u64) -> bool {
        let setup = Events {
            allocations: 4,
            allocated_bytes: bytes,
            ..Events::default()
        };
        let drop = Events {
            frees: 4,
            freed_bytes: bytes,
            ..Events::default()
        };
        self.caller_bytes == bytes
            && self.setup == setup
            && self.search == Events::default()
            && self.drop == drop
    }
}

pub(super) fn figures(
    dir: &Path,
    records: &[Value],
    report: &Value,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let path = dir.join("tiled-cosine.jsonl");
    ensure!(digest(&path)? == AUDITED, "changed tiled cosine records");
    let protocol = digest(Path::new("benchmarks/tiled-cosine-protocol.md"))?;
    let probes = fs::read_to_string(path)?
        .lines()
        .map(serde_json::from_str)
        .collect::<serde_json::Result<Vec<Probe>>>()?;
    ensure!(probes.len() == CATALOGS.len());
    let mut table = String::from(
        "| Products · precision | Caller bytes ↓ | Sums cleared ↓ | List lookups ↓ | Additions ↓ | At eligible IDs |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let (mut space, mut lookups) = (vec![], vec![]);
    for (i, (name, p)) in CATALOGS.into_iter().zip(probes).enumerate() {
        let baseline = &records[2 * i + 1];
        let case = &report["plan"]["cases"][i / 2];
        let work = &report["plan"]["overlap"][i]["work"];
        let (a, b) = (p.whole, p.tiled);
        ensure!(
            p.protocol_sha256 == protocol
                && p.calls == baseline["calls"]
                && p.index_bytes == baseline["index_bytes"]
                && p.answers == baseline["answers"]
                && p.csv == baseline["csv"]
                && a.width == case["items"]
                && a.caller_bytes == baseline["caller_bytes"]
                && a.work.tiles == p.calls
                && a.work.sums == a.width * p.calls
                && a.work.lists == work["query_nonzeros"]
                && a.work.visits == work["posting_visits"],
            "changed {name} whole-list reference or exports"
        );
        let [tiles, sums, lists, visits, eligible] = match i {
            0 | 1 => [13_403, 425_085, 444_631, 454_629, 302_533],
            2 => [21_612, 10_261_213, 2_171_862, 11_031_134, 5_870_910],
            _ => [21_612, 10_261_213, 2_170_716, 11_030_197, 5_870_550],
        };
        let expected = Work {
            tiles,
            sums,
            lists,
            visits,
            eligible,
        };
        ensure!(
            b.work == expected && a.work.eligible == eligible,
            "changed {name} posting work"
        );
        let shared = 50 * 40 + [126, 1551][i / 2] * 8;
        let slot = [8, 4][i % 2];
        ensure!(
            b.width == [32, 512][i / 2]
                && a.balanced(shared + a.width * slot)
                && b.balanced(shared + b.width * slot)
                && b.caller_bytes <= a.caller_bytes
                && (i != 2 || b.caller_bytes * 2 <= a.caller_bytes),
            "changed {name} caller bytes, heap events or decision"
        );
        let bytes = [a.caller_bytes, b.caller_bytes];
        let counts = [a.work.lists, lists];
        writeln!(
            table,
            "| {name} | {} | {} | {} | {} | {} |",
            change(bytes),
            change([a.work.sums, sums]),
            change(counts),
            change([a.work.visits, visits]),
            grouped(eligible)
        )?;
        space.push(bars(name, LABELS, bytes.map(|n| n as f64 / 1024.)));
        lookups.push(bars(name, LABELS, counts.map(|n| n as f64 / 1e6)));
    }
    generated("design/tiled-cosine.md", &table, write)?;
    Ok(vec![
        (
            "tiled-cosine-caller",
            panel(
                "Caller (KiB)",
                "Eligible IDs, sums and top 50",
                false,
                3,
                &space,
            )?,
        ),
        (
            "tiled-cosine-lookups",
            panel(
                "List lookups (millions)",
                "Including empty intersections",
                false,
                4,
                &lookups,
            )?,
        ),
    ])
}
