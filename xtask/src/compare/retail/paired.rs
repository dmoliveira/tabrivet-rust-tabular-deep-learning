//! Guarded two-clock comparisons over the pinned retail CSVs. One probe
//! record and one schedule per workload, verified in declaration order.
use super::{FLAGS, RESULTS, check_csv, digest};
use crate::{
    artifact,
    compare::{
        calls::{self, BoundLedger, Guard, builds, json_digest},
        invoke, valid_hash,
    },
    output_dir,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

pub type Sides = &'static [&'static str; 2];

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
    pub probes: Vec<P>,
    pub probe_binding: String,
    pub runs: Vec<BoundLedger>,
}

pub struct Workload {
    pub catalog: usize,
    pub args: Vec<&'static str>,
    pub passes: usize,
    pub calls: usize,
    pub buffers: [Option<usize>; 2],
}

impl Workload {
    fn log(&self, dir: &Path) -> PathBuf {
        let width = [128, 2877][self.catalog];
        dir.join(format!("{width}-{}-builds.jsonl", self.args.join("-")))
    }
}

impl<P: Serialize + DeserializeOwned> Study<P> {
    pub fn read(dir: &Path, name: &str, audited: &str, plan: Value, count: usize) -> Result<Self> {
        let study: Self = builds::read(dir, &format!("{name}.json.gz"), audited)?;
        ensure!(
            study.plan == plan
                && study.probes.len() == count
                && study.runs.len() == count
                && valid_hash(&study.worker_sha256)
                && valid_hash(&study.probe_sha256)
                && !study
                    .worker_sha256
                    .eq_ignore_ascii_case(&study.probe_sha256),
            "wrong design, workload count or binary digests"
        );
        Ok(study)
    }

    pub fn check_probes(&self, check: impl Fn(usize, &P) -> Result<()>) -> Result<()> {
        for (i, probe) in self.probes.iter().enumerate() {
            check(i, probe)?;
        }
        ensure!(
            self.probe_binding == json_digest(&(&self.plan, &self.probe_sha256, &self.probes))?,
            "changed probe binding"
        );
        Ok(())
    }

    pub fn verify(
        &self,
        i: usize,
        dir: &Path,
        modes: Sides,
        work: &Workload,
        outputs: &[Value; 2],
    ) -> Result<(calls::Summary, Value)> {
        let run = &self.runs[i];
        let local = (dir != Path::new(RESULTS)).then(|| work.log(dir));
        run.check_binding(&self.plan, &self.worker_sha256, outputs, local)?;
        run.attempts.verify(modes, work.calls, work.buffers)
    }

    pub fn report(&self, rows: Vec<Value>, primary: usize) -> Value {
        json!({
            "plan":self.plan,"worker_sha256":self.worker_sha256,
            "probe_sha256":self.probe_sha256,"probes":self.probes,"probe_binding":self.probe_binding,
            "recommend_primary":rows[primary]["decision"]["meets_all"],"workloads":rows
        })
    }
}

pub fn collect<P: Serialize>(
    name: &str,
    plan: Value,
    full: &Path,
    modes: Sides,
    work: &[Workload],
    probe: impl Fn(usize, &dyn Fn() -> Command) -> Result<P>,
    outputs: impl Fn(usize, &P) -> [Value; 2],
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
    let command = |w: &Workload, binary: &Path| {
        let mut cmd = Command::new(binary);
        cmd.env("RAYON_NUM_THREADS", "1")
            .arg(dirs[w.catalog])
            .args(&w.args);
        cmd
    };
    let probes = work
        .iter()
        .enumerate()
        .map(|(i, w)| probe(i, &|| command(w, &allocator)))
        .collect::<Result<Vec<_>>>()?;
    let probe_binding = json_digest(&(&plan, &probe_sha256, &probes))?;
    ensure!(
        digest(&allocator)? == probe_sha256,
        "allocation probe changed"
    );
    check()?;
    let mut runs = Vec::with_capacity(work.len());
    for (i, w) in work.iter().enumerate() {
        let path = w.log(&out);
        let answers = outputs(i, &probes[i]);
        println!(
            "{} products · {} · throughput then latency",
            [128, 2877][w.catalog],
            w.args.join(" · ")
        );
        let clocks = calls::measure_by_side(
            |_| command(w, &worker),
            modes,
            *modes,
            w.passes,
            answers.each_ref(),
            Some(Guard::new(&path)?),
        )?;
        check()?;
        ensure!(
            digest(&worker)? == worker_sha256,
            "worker changed during collection"
        );
        let run = BoundLedger::capture(&plan, &worker_sha256, &answers, &path, &clocks)?;
        run.attempts.verify(modes, w.calls, w.buffers)?;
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
    builds::save(&out.join(format!("{name}.json.gz")), &study)?;
    Ok(out)
}
