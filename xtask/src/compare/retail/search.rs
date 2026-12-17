//! Two catalogs × two precisions. Precomputed and live queries have the
//! same launch schedule but different workspaces, probes and decisions.
#[path = "../../../../benchmarks/native/csr_cosine/design.rs"]
pub mod design;

pub use super::paired::{Study, paired_probes};
use super::{
    FLAGS, HOST, ISOLATION, digest,
    paired::{self, Sides, Workload},
};
use crate::compare::{csr_cosine, read_json, selected_history::ANCHORS};
use anyhow::{Result, ensure};
use design::{BUDGET, CASES, CUTOFF, K, PRECISIONS};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

pub const PRIMARY: usize = 2; // 2,877 products, Float32

/// New studies using the same pre-April catalogs and exact day-304 answers.
/// Return the verified source records for study-specific checks.
pub fn profile_plan(name: &str, protocol: &str, modes: Sides) -> Result<(Value, Value)> {
    let anchors = Path::new("benchmarks/selected-history-anchors.json");
    ensure!(
        digest(&Path::new("benchmarks").join(format!("{name}-protocol.md")))? == protocol
            && digest(Path::new("benchmarks/retail-collection.md"))? == HOST
            && digest(Path::new("benchmarks/story-filter-isolation.md"))? == ISOLATION
            && digest(Path::new("benchmarks/csr-cosine-protocol.md"))? == csr_cosine::PROTOCOL
            && digest(anchors)? == ANCHORS,
        "changed {name} protocol or reference"
    );
    let mut reference = read_json(anchors)?;
    let data = reference["catalogs"].take();
    for (i, case) in CASES.iter().enumerate() {
        ensure!(data[i]["products"] == case.items, "wrong catalog order");
    }
    let plan = json!({
        "version":1,"protocol_sha256":protocol,"guard_sha256":ISOLATION,
        "collection_sha256":HOST,"anchors_sha256":ANCHORS,"cosine_sha256":csr_cosine::PROTOCOL,
        "csv_sha256":[&data[0]["csv_sha256"],&data[1]["csv_sha256"]],
        "cases":CASES,"cutoff":CUTOFF,"active_days":7,"exclude_seen":true,
        "max_bytes":BUDGET,"k":K,"sides":modes,"precisions":PRECISIONS,
        "build":FLAGS,"threads":1,"clocks":["throughput","latency"],"warmups":1,"pairs":6,
        "primary":[2877,"f32"]
    });
    Ok((plan, data))
}

pub struct Job {
    pub outputs: [Value; 2],
    pub buffers: [usize; 2],
}

impl Job {
    pub fn workload(&self, i: usize) -> Workload {
        let case = &CASES[i / 2];
        Workload {
            catalog: i / 2,
            args: vec![PRECISIONS[i % 2]],
            passes: case.passes,
            calls: case.passes * case.shoppers,
            buffers: self.buffers.map(Some),
        }
    }
}

pub fn collect<P: Serialize>(
    name: &str,
    plan: Value,
    full: &Path,
    modes: Sides,
    job: impl Fn(usize) -> Job,
    probe: impl Fn(usize, &dyn Fn() -> Command) -> Result<P>,
) -> Result<PathBuf> {
    let work = [0, 1, 2, 3].map(|i| job(i).workload(i));
    paired::collect(name, plan, full, modes, &work, probe, |i, _| job(i).outputs)
}
