//! Match the two ID-bound sparse outputs to the frozen buyer cohorts.
#[path = "../../../../../benchmarks/native/event_history/reference.rs"]
mod reference;

use super::{Costs, Probe, digest, document, generated, grouped, panel};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const AUDITED: [&str; 2] = [
    "749b348f50652856fbe71ee1ad53b68b2b8b8b266eca03cd0d2243949f30d941",
    "946c617e17e3b49a9ccaaba62410173631b092c482d1eac190e40436f190cef9",
];
// Independent ID + count-row hashes. October already has frozen All requests.
const AUGUST: [&str; 2] = [
    "f068fa57714fc415e70e70317d2a07ebb0d48cc45a35e30903bc17ad48880977",
    "a29424fbda35d44409aa5befc409d5686f956f9043f578490870e66e547df622",
];
const METHODS: [&str; 2] = ["Snapshot", "Events"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    protocol_sha256: String,
    anchors_sha256: String,
    archives_sha256: [String; 2],
    products: usize,
    budget_bytes: u64,
    cases: [Case; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    days: [u32; 2],
    pairs: [Pair; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    kind: String,
    logical_bytes: u64,
    probes: [Probe; 2],
}

impl Pair {
    fn check(&self, kind: &str, report: &Value, bound: &str, primary: bool) -> Result<()> {
        let h = &report["history"];
        let count = |v: &Value| v.as_u64().context("missing purchase window size");
        let mut bytes = 8 * count(&h["rows"])? + count(&h["sparse_bytes"])?;
        let mut answers = json!({
            "history_sha256":report["history_sha256"], "ids_counts_sha256":bound,
        });
        let labeled = kind == "Window";
        if labeled {
            bytes += count(&report["labels"]["sparse_bytes"])?;
            answers["labels_sha256"] = report["labels_sha256"].clone();
            answers["window_sha256"] = report["window_sha256"].clone();
        }
        ensure!(self.kind == kind.to_ascii_lowercase() && self.logical_bytes == bytes);
        for (name, p) in METHODS.into_iter().zip(&self.probes) {
            ensure!(
                p.method == name.to_ascii_lowercase()
                    && p.answers == answers
                    && p.balanced()
                    && p.drop.frees == if labeled { 5 } else { 3 }
                    && p.retained_bytes >= bytes,
                "changed {name} {kind} answers or heap accounting"
            );
        }
        let [snapshot, events] = &self.probes;
        let limit = if primary { 80 } else { 100 };
        ensure!(
            events.build.allocated_bytes * 100 <= snapshot.build.allocated_bytes * limit
                && events.requests() <= snapshot.requests()
                && events.retained_bytes <= snapshot.retained_bytes
                && events.retained_bytes == bytes
                && events.build.reallocations == 0,
            "changed event-only window recommendation or exact reservations"
        );
        Ok(())
    }
}

pub(super) fn figures(
    dir: &Path,
    plan: &Value,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let protocol = digest(Path::new("benchmarks/purchase-window-protocol.md"))?;
    let mut table = String::from(
        "| Products · day | Output | Path | Heap requests ↓ | Allocated bytes ↓ | Retained bytes ↓ | Logical bytes |\n| --- | --- | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut costs = Costs::default();
    for (i, products) in [128, 2877].into_iter().enumerate() {
        let path = dir.join(format!("purchase-window-{products}.json"));
        ensure!(digest(&path)? == AUDITED[i], "changed window allocations");
        let study: Study = document(path)?;
        let anchor = &plan["reference"]["catalogs"][i];
        let all = &anchor["cases"][5];
        ensure!(
            study.protocol_sha256 == protocol
                && study.anchors_sha256 == plan["anchors_sha256"]
                && study.archives_sha256 == reference::ARCHIVES
                && study.budget_bytes == 64 << 20
                && study.products == products
                && anchor["products"] == products
                && all["cutoff"] == 304
                && all["query"] == "all"
        );
        let hashes = [AUGUST[i], all["sha256"].as_str().context("All digest")?];
        for (j, report) in reference::all(products)?.iter().enumerate() {
            let case = &study.cases[j];
            ensure!(json!(case.days) == report["days"]);
            for (kind, pair) in ["Counts", "Window"].into_iter().zip(&case.pairs) {
                pair.check(kind, report, hashes[j], (i, j, kind) == (1, 1, "Window"))?;
                for (name, p) in METHODS.into_iter().zip(&pair.probes) {
                    writeln!(
                        table,
                        "| {} · {} | {kind} | {name} | {} | {} | {} | {} |",
                        grouped(products as u64),
                        case.days[0],
                        p.requests(),
                        grouped(p.build.allocated_bytes),
                        grouped(p.retained_bytes),
                        grouped(pair.logical_bytes)
                    )?;
                }
            }
            let title = [
                ["128 products · August", "128 products · October"],
                ["2,877 products · August", "2,877 products · October"],
            ][i][j];
            costs.add(title, METHODS, &case.pairs[1].probes);
        }
    }
    generated("design/purchase-window.md", &table, write)?;
    let subtitle = "Window · IDs, counts and labels";
    Ok(vec![
        (
            "purchase-window-allocated",
            panel("Allocated (MiB)", subtitle, false, 3, &costs.allocated)?,
        ),
        (
            "purchase-window-retained",
            panel("Retained heap (KiB)", subtitle, false, 2, &costs.retained)?,
        ),
    ])
}
