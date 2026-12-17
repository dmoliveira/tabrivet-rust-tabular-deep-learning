use super::*;
use crate::compare::{atlas::worker, calls::Guard, invoke, trials};
use std::process::Command;

pub(super) fn ledger(root: &Path, index: usize) -> PathBuf {
    root.join(format!("attempts-{index:02}.jsonl"))
}

pub(super) fn attempts(path: &Path) -> Result<Vec<Attempt>> {
    fs::read_to_string(path)?
        .lines()
        .map(|line| Ok(serde_json::from_str(line)?))
        .collect()
}

impl Reference {
    fn collect(
        &self,
        programs: &builds::Workers<PathBuf>,
        hashes: &builds::Workers<String>,
        models: &Path,
        log: &Path,
    ) -> Result<Workload> {
        let job = &self.job;
        let tmp = tempfile::tempdir_in(log.parent().context("missing run directory")?)?;
        let input = tmp.path().join("input.csv");
        let raw = fs::read(job.dataset.source().join("validation.csv"))?;
        fs::write(&input, service::repeat(&raw, job.copies)?)?;
        ensure!(digest(&input)? == job.input_sha256);
        let command = |bin: &Path, timed: bool| {
            let mut cmd = Command::new(bin);
            if timed {
                cmd.arg("ensemble");
            }
            cmd.arg(&input).args(["--batch-size", "512"]);
            for path in &self.models {
                cmd.arg("--model").arg(models.join(path));
            }
            if job.mode == "stream" {
                cmd.arg("--stream");
            }
            cmd
        };
        let [a, b] = programs.alloc.each_ref().map(|bin| -> Result<Probe> {
            let mut cmd = command(bin, false);
            if job.export {
                cmd.arg("--export");
            }
            Ok(serde_json::from_value(invoke(&mut cmd)?)?)
        });
        let probes = [a?, b?];
        self.check_probes(&probes)?;
        let mut guard = Guard::new(log)?;
        let mut serial = 0;
        let requests = self.requests(hashes)?;
        let schedule = trials::schedule(&SIDES).collect::<Vec<_>>();
        for pair in schedule.as_chunks::<2>().0 {
            guard.pair(false, pair[0].0, |i| {
                let (_, side) = pair[i];
                let arm = usize::from(side == SIDES[1]);
                let mut cmd = command(&programs.calls[arm], true);
                let name = format!("{serial}.csv");
                let output = tmp.path().join(&name);
                if job.export {
                    cmd.arg("-o").arg(&output);
                }
                let (process, mut report) = worker(&cmd)?;
                if job.export {
                    ensure!(
                        report["output"] == json!(output) && report.get("csv_sha256").is_none()
                    );
                    report["output"] = json!(name);
                    report["csv_sha256"] = json!(digest(&output)?);
                    fs::remove_file(&output)?;
                }
                let sample = Sample {
                    serial,
                    side: side.into(),
                    request_sha256: requests[arm].clone(),
                    process,
                    report,
                };
                self.check_sample(&sample, &probes[arm].result, serial, arm, &requests[arm])?;
                serial += 1;
                Ok(sample)
            })?;
        }
        drop(guard);
        ensure!(digest(&input)? == job.input_sha256);
        Ok(Workload {
            job: job.clone(),
            probes,
            attempts: attempts(log)?,
        })
    }
}

pub(super) fn collect(refs: &[Reference], models: &Path, dirs: [&Path; 2]) -> Result<PathBuf> {
    let paths = |name: &str| -> Result<_> {
        let [a, b] = dirs.map(|dir| {
            dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
                .canonicalize()
        });
        Ok([a?, b?])
    };
    let programs = builds::Workers {
        calls: paths("tabrivet")?,
        alloc: paths("ensemble_csv_alloc")?,
    };
    let workers = programs.hashes()?;
    workers.check()?;
    let root = crate::output_dir("ensemble-csv.")?;
    println!("Saving ensemble CSV comparison in {}", root.display());
    let mut workloads = Vec::with_capacity(refs.len());
    for (index, r) in refs.iter().enumerate() {
        let w = r
            .collect(&programs, &workers, models, &ledger(&root, index))
            .with_context(|| format!("workload {index}"))?;
        workloads.push(w);
    }
    ensure!(
        programs.hashes()? == workers,
        "program changed during collection"
    );
    let archive = Archive {
        protocol_sha256: PROTOCOL.into(),
        reference_sha256: super::super::AUDITED.into(),
        probe_sha256: PROBE.into(),
        workers,
        workloads,
    };
    builds::save(&root.join(FILE), &archive)?;
    Ok(root)
}
