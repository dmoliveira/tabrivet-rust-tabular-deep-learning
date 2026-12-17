//! Initialization costs, not the heap activity inside a request.
use super::{Group, document, generated, grouped, list, panel};
use crate::compare::{calls::Events, digest};
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const METHODS: [&str; 3] = ["Fit", "Clone", "Events"];
const AUDITED: [&str; 2] = [
    "d8d1aada98d438509dfe629d9fd41ea03d4b4d16d9f14bd1dc3a21484d0fcf45",
    "6c0357bc5eac1aded36b42b13803cc14045b70fbda2be178888198a3f59319ef",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    protocol_sha256: String,
    anchors_sha256: String,
    products: u64,
    product_bytes: u64,
    event_bytes: u64,
    probes: [Probe; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    method: String,
    build: Events,
    drop: Events,
    retained_bytes: u64,
    answers: Value,
}

impl Probe {
    fn requests(&self) -> u64 {
        self.build.allocations + self.build.reallocations
    }

    fn balanced(&self) -> bool {
        let build = self.build;
        let drop = self.drop;
        drop.allocations == 0
            && drop.reallocations == 0
            && drop.allocated_bytes == 0
            && build.allocations == build.frees + drop.frees
            && build.allocated_bytes == build.freed_bytes + drop.freed_bytes
            && drop.freed_bytes == self.retained_bytes
    }
}

pub(super) fn figures(
    dir: &Path,
    plan: &Value,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let protocol = digest(Path::new("benchmarks/event-history-protocol.md"))?;
    let mut table = String::from(
        "| Products | Build | Heap requests ↓ | Allocated bytes ↓ | Logical bytes ↓ | Retained bytes ↓ |\n| ---: | --- | ---: | ---: | ---: | ---: |\n",
    );
    let (mut retained, mut allocated) = (vec![], vec![]);
    for (i, expected) in AUDITED.iter().enumerate() {
        let (title, products, shoppers, visits, cells, active) = [
            ("128 products", 128, 3977, 79150, 581, [120, 126]),
            ("2,877 products", 2877, 4277, 302614, 12764, [1548, 1551]),
        ][i];
        let path = dir.join(format!("event-history-{products}.json"));
        ensure!(digest(&path)? == *expected, "changed event history record");
        let study: Study = document(path)?;
        let reference = &plan["reference"]["catalogs"][i];
        ensure!(
            study.protocol_sha256 == protocol
                && study.anchors_sha256 == plan["anchors_sha256"]
                && study.products == products
                && reference["products"] == products
                && study.product_bytes == 8 * (products + 1 + cells)
                && study.event_bytes == 16 * shoppers + 4 * visits,
            "changed event history design or logical storage"
        );
        let hashes = list(&reference["cases"])?
            .iter()
            .map(|c| &c["sha256"])
            .collect::<Vec<_>>();
        let answers = &study.probes[0].answers;
        ensure!(hashes.len() == 6 && answers["counts_sha256"] == json!(hashes));
        for (j, day) in [121, 304].into_iter().enumerate() {
            let window = &answers["windows"][j];
            ensure!(window["before"] == day && window["active"] == active[j]);
        }
        for (label, p) in METHODS.into_iter().zip(&study.probes) {
            let logical = study.event_bytes
                + if label == "Events" {
                    0
                } else {
                    study.product_bytes
                };
            ensure!(
                p.method == label.to_ascii_lowercase()
                    && p.answers == *answers
                    && p.balanced()
                    && p.retained_bytes >= logical,
                "changed {label} answers or heap accounting"
            );
            writeln!(
                table,
                "| {} | {label} | {} | {} | {} | {} |",
                grouped(products),
                grouped(p.requests()),
                grouped(p.build.allocated_bytes),
                grouped(logical),
                grouped(p.retained_bytes)
            )?;
        }
        let [_, clone, events] = &study.probes;
        ensure!(
            clone.retained_bytes >= events.retained_bytes + study.product_bytes
                && events.build.allocated_bytes <= clone.build.allocated_bytes
                && events.requests() <= clone.requests(),
            "event-only storage recommendation changed"
        );
        let group = |bytes: fn(&Probe) -> u64, unit: f64| Group {
            title,
            bars: METHODS
                .into_iter()
                .zip(&study.probes)
                .map(|(label, p)| (label, bytes(p) as f64 / unit))
                .collect(),
        };
        retained.push(group(|p| p.retained_bytes, 1024.));
        allocated.push(group(|p| p.build.allocated_bytes, 1_048_576.));
    }
    generated("design/event-history.md", &table, write)?;
    Ok(vec![
        (
            "event-history-retained",
            panel(
                "Retained heap (KiB)",
                "History index · after construction",
                false,
                2,
                &retained,
            )?,
        ),
        (
            "event-history-allocated",
            panel(
                "Allocated (MiB)",
                "History index · total during construction",
                false,
                3,
                &allocated,
            )?,
        ),
    ])
}
