//! Two catalogs × two precisions. Precomputed and live queries have the
//! same launch schedule but different workspaces, probes and decisions.
#[path = "../../../../benchmarks/native/csr_cosine/design.rs"]
pub mod design;

use super::{FLAGS, ISOLATION, RESULTS, check_csv, digest};
use crate::{
    artifact,
    compare::{
        calls::{self, BoundLedger, Guard, builds, json_digest},
        csr_cosine, invoke, read_json,
        selected_history::ANCHORS,
        valid_hash,
    },
    output_dir,
};
use anyhow::{Result, ensure};
use design::{BUDGET, CASES, CUTOFF, K, PRECISIONS};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

pub const PRIMARY: usize = 2; // 2,877 products, Float32
type Sides = &'static [&'static str; 2];
const HOST: &str = "436049ccb2fd6ba54e0be3bb125d6938c529539ca28291b709ea2b09ba9cb117";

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

pub fn paired_probes<P: DeserializeOwned>(
    command: &dyn Fn() -> Command,
    modes: Sides,
) -> Result<[P; 2]> {
    let probe =
        |mode: &str| -> Result<P> { Ok(serde_json::from_value(invoke(command().arg(mode))?)?) };
    Ok([probe(modes[0])?, probe(modes[1])?])
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Study<P> {
    pub plan: Value,
    pub worker_sha256: String,
    pub probe_sha256: String,
    pub probes: [P; 4],
    pub probe_binding: String,
    pub runs: [BoundLedger; 4],
}

pub struct Job {
    pub outputs: [Value; 2],
    pub buffers: [usize; 2],
}

fn log(dir: &Path, i: usize) -> PathBuf {
    dir.join(format!(
        "{}-{}-builds.jsonl",
        CASES[i / 2].items,
        PRECISIONS[i % 2]
    ))
}

impl Job {
    fn verify(&self, i: usize, modes: Sides, run: &BoundLedger) -> Result<(calls::Summary, Value)> {
        let case = &CASES[i / 2];
        run.attempts
            .verify(modes, case.passes * case.shoppers, self.buffers.map(Some))
    }
}

impl<P: Serialize + DeserializeOwned> Study<P> {
    pub fn read(dir: &Path, name: &str, audited: &str, plan: Value) -> Result<Self> {
        let study: Self = builds::read(dir, &format!("{name}.json.gz"), audited)?;
        ensure!(
            study.plan == plan
                && valid_hash(&study.worker_sha256)
                && valid_hash(&study.probe_sha256)
                && !study
                    .worker_sha256
                    .eq_ignore_ascii_case(&study.probe_sha256),
            "wrong design or binary digests"
        );
        Ok(study)
    }

    pub fn check_probes(&self, check: impl Fn(usize, &P) -> Result<()>) -> Result<()> {
        for (i, probe) in self.probes.iter().enumerate() {
            check(i, probe)?;
        }
        ensure!(
            self.probe_binding == json_digest(&(&self.plan, &self.probe_sha256, &self.probes))?,
            "changed CSR probe binding"
        );
        Ok(())
    }

    pub fn verify(
        &self,
        i: usize,
        dir: &Path,
        modes: Sides,
        job: &Job,
    ) -> Result<(calls::Summary, Value)> {
        let run = &self.runs[i];
        let local = (dir != Path::new(RESULTS)).then(|| log(dir, i));
        run.check_binding(&self.plan, &self.worker_sha256, &job.outputs, local)?;
        job.verify(i, modes, run)
    }

    pub fn report(&self, rows: Vec<Value>) -> Value {
        json!({
            "plan":self.plan,"worker_sha256":self.worker_sha256,
            "probe_sha256":self.probe_sha256,"probes":self.probes,"probe_binding":self.probe_binding,
            "recommend_primary":rows[PRIMARY]["decision"]["meets_all"],"workloads":rows
        })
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
    let example = name.replace('-', "_");
    let worker = artifact(&example, &FLAGS)?;
    let allocator = artifact(&format!("{example}_alloc"), &FLAGS)?;
    let worker_sha256 = digest(&worker)?;
    let probe_sha256 = digest(&allocator)?;
    ensure!(
        worker_sha256 != probe_sha256,
        "expected a separate allocation probe"
    );
    let out = output_dir(&format!("{name}."))?;
    println!("Saving {name} measurements in {}", out.display());
    let command = |i: usize, binary: &Path| {
        let mut cmd = Command::new(binary);
        cmd.env("RAYON_NUM_THREADS", "1")
            .arg(dirs[i / 2])
            .arg(PRECISIONS[i % 2]);
        cmd
    };
    let calibrate = |i| probe(i, &|| command(i, &allocator));
    let probes = [calibrate(0)?, calibrate(1)?, calibrate(2)?, calibrate(3)?];
    let probe_binding = json_digest(&(&plan, &probe_sha256, &probes))?;
    ensure!(
        digest(&allocator)? == probe_sha256,
        "allocation probe changed"
    );
    check()?;
    let measure = |i: usize| -> Result<BoundLedger> {
        let case = &CASES[i / 2];
        let path = log(&out, i);
        let job = job(i);
        println!(
            "{} products · {} · throughput then latency",
            case.items,
            PRECISIONS[i % 2]
        );
        let clocks = calls::measure_by_side(
            |_| command(i, &worker),
            modes,
            *modes,
            case.passes,
            job.outputs.each_ref(),
            Some(Guard::new(&path)?),
        )?;
        check()?;
        ensure!(
            digest(&worker)? == worker_sha256,
            "worker changed during collection"
        );
        let run = BoundLedger::capture(&plan, &worker_sha256, &job.outputs, &path, &clocks)?;
        job.verify(i, modes, &run)?;
        Ok(run)
    };
    let runs = [measure(0)?, measure(1)?, measure(2)?, measure(3)?];
    let study = Study {
        plan,
        worker_sha256,
        probe_sha256,
        probes,
        probe_binding,
        runs,
    };
    builds::save(&out.join(format!("{name}.json.gz")), &study)?;
    Ok(out)
}
