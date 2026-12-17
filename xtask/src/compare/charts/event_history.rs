//! Initialization, extraction and evaluation costs for purchase histories.
#[path = "../../../../benchmarks/native/event_history/reference.rs"]
mod reference;
mod reports;
mod window;
use super::{Group, document, generated, grouped, list, panel};
use crate::compare::{calls::Events, digest};
use anyhow::{Result, ensure};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{fmt::Write, path::Path};

const METHODS: [&str; 3] = ["Fit", "Clone", "Events"];
const AUDITED: [&str; 2] = [
    "d8d1aada98d438509dfe629d9fd41ea03d4b4d16d9f14bd1dc3a21484d0fcf45",
    "6c0357bc5eac1aded36b42b13803cc14045b70fbda2be178888198a3f59319ef",
];
const IMPORTS: [&str; 2] = [
    "56e3eafe7dfdba67558ea62bb230539169cb34be5032f27c18909c6b09b01018",
    "1a32b63534f8d3cc4fbb05b379b537dc3e67f09846c330f7cd100d87224909ff",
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
struct Import {
    protocol_sha256: String,
    anchors_sha256: String,
    products: u64,
    events: u64,
    max_events: u64,
    file_bytes: u64,
    event_bytes: u64,
    probes: [Probe; 2],
}

// Window extraction and report evaluation share the same four frozen
// cohorts. Bind both records to the same catalog and buyer archives.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WindowStudy<T> {
    protocol_sha256: String,
    anchors_sha256: String,
    archives_sha256: [String; 2],
    products: usize,
    budget_bytes: u64,
    cases: [T; 2],
}

impl<T: DeserializeOwned> WindowStudy<T> {
    fn read(
        dir: &Path,
        plan: &Value,
        name: &str,
        i: usize,
        expected: &str,
    ) -> Result<[(T, Value); 2]> {
        let products = [128, 2877][i];
        let path = dir.join(format!("{name}-{products}.json"));
        ensure!(digest(&path)? == expected, "changed {name} allocations");
        let study: Self = document(path)?;
        let protocol = format!("benchmarks/{name}-protocol.md");
        ensure!(
            study.protocol_sha256 == digest(Path::new(&protocol))?
                && study.anchors_sha256 == plan["anchors_sha256"]
                && study.archives_sha256 == reference::ARCHIVES
                && study.budget_bytes == 64 << 20
                && study.products == products
                && plan["reference"]["catalogs"][i]["products"] == products,
            "changed {name} design or catalog"
        );
        let [august, october] = study.cases;
        let [early, late] = reference::all(products)?;
        Ok([(august, early), (october, late)])
    }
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

#[derive(Default)]
struct Costs {
    allocated: Vec<Group>,
    retained: Vec<Group>,
}

impl Costs {
    fn add<const N: usize>(
        &mut self,
        title: &'static str,
        labels: [&'static str; N],
        probes: &[Probe; N],
    ) {
        let group = |bytes: fn(&Probe) -> u64, unit: f64| Group {
            title,
            bars: labels
                .into_iter()
                .zip(probes)
                .map(|(label, p)| (label, bytes(p) as f64 / unit))
                .collect(),
        };
        self.retained.push(group(|p| p.retained_bytes, 1024.));
        self.allocated
            .push(group(|p| p.build.allocated_bytes, 1_048_576.));
    }
}

pub(super) fn figures(
    dir: &Path,
    plan: &Value,
    write: bool,
) -> Result<Vec<(&'static str, String)>> {
    let protocol = digest(Path::new("benchmarks/event-history-protocol.md"))?;
    let import_protocol = digest(Path::new("benchmarks/history-csv-protocol.md"))?;
    let mut table = String::from(
        "| Products | Build | Heap requests ↓ | Allocated bytes ↓ | Logical bytes ↓ | Retained bytes ↓ |\n| ---: | --- | ---: | ---: | ---: | ---: |\n",
    );
    let mut imports = String::from(
        "| Products | Import | Allocations ↓ | Reallocations ↓ | Heap requests ↓ | Allocated bytes ↓ | Retained bytes ↓ |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let (mut build_cost, mut file_cost) = (Costs::default(), Costs::default());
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
        build_cost.add(title, METHODS, &study.probes);

        let path = dir.join(format!("history-csv-{products}.json"));
        ensure!(digest(&path)? == IMPORTS[i], "changed purchase CSV record");
        let csv: Import = document(path)?;
        ensure!(
            csv.protocol_sha256 == import_protocol
                && csv.anchors_sha256 == study.anchors_sha256
                && csv.products == products
                && csv.max_events == 1_000_000
                && csv.events == visits
                && csv.file_bytes == [889_451, 3_857_600][i]
                && csv.event_bytes == study.event_bytes,
            "changed purchase CSV design or input"
        );
        let labels = ["Collect", "Stream"];
        for (label, p) in labels.into_iter().zip(&csv.probes) {
            ensure!(
                p.method == label.to_ascii_lowercase()
                    && p.answers == *answers
                    && p.balanced()
                    && p.drop.frees == 2
                    && p.retained_bytes >= csv.event_bytes,
                "changed {label} answers or heap accounting"
            );
            writeln!(
                imports,
                "| {} | {label} | {} | {} | {} | {} | {} |",
                grouped(products),
                p.build.allocations,
                p.build.reallocations,
                p.requests(),
                grouped(p.build.allocated_bytes),
                grouped(p.retained_bytes)
            )?;
        }
        let [collect, stream] = &csv.probes;
        let limit = if products == 2877 { 75 } else { 100 };
        ensure!(
            stream.build.allocated_bytes * 100 <= collect.build.allocated_bytes * limit
                && stream.retained_bytes <= collect.retained_bytes
                && stream.requests() * 4 <= collect.requests() * 5,
            "CSV recommendation or request flag changed"
        );
        file_cost.add(title, labels, &csv.probes);
    }
    generated("design/event-history.md", &table, write)?;
    generated("design/history-csv.md", &imports, write)?;
    let mut figures = vec![
        (
            "event-history-retained",
            panel(
                "Retained heap (KiB)",
                "History index · after construction",
                false,
                2,
                &build_cost.retained,
            )?,
        ),
        (
            "event-history-allocated",
            panel(
                "Allocated (MiB)",
                "History index · total during construction",
                false,
                3,
                &build_cost.allocated,
            )?,
        ),
        (
            "history-csv-allocated",
            panel(
                "Allocated (MiB)",
                "Purchase CSV · total during import",
                false,
                3,
                &file_cost.allocated,
            )?,
        ),
        (
            "history-csv-retained",
            panel(
                "Retained heap (KiB)",
                "Purchase CSV · after import",
                false,
                2,
                &file_cost.retained,
            )?,
        ),
    ];
    figures.extend(window::figures(dir, plan, write)?);
    figures.extend(reports::figures(dir, plan, write)?);
    Ok(figures)
}
