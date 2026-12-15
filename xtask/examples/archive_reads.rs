//! Compare two release xtask binaries on one checkout. No input generation.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{env, fs, path::Path, process::Command, time::Instant};

const JOBS: [&[&str]; 3] = [
    &["charts"],
    &["history-speed", "--archive"],
    &["hash-buckets", "--archive"],
];

#[derive(Deserialize, Serialize)]
struct Sample {
    wall_ns: u64,
    peak_rss_bytes: Option<u64>,
    stdout_sha256: String,
}

// Each supervisor has exactly one child, so cumulative child RSS is its peak.
fn measure(exe: &Path, args: &[&str]) -> Result<()> {
    let mut command = Command::new(exe);
    command.args(args);
    let start = Instant::now();
    let output = command.output()?;
    let wall_ns = start.elapsed().as_nanos().try_into()?;
    ensure!(
        output.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    let peak_rss_bytes = {
        use nix::sys::resource::{UsageWho, getrusage};
        let peak = getrusage(UsageWho::RUSAGE_CHILDREN)?.max_rss();
        (peak > 0).then(|| peak as u64 * if cfg!(target_os = "linux") { 1024 } else { 1 })
    };
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let peak_rss_bytes = None;
    let sample = Sample {
        wall_ns,
        peak_rss_bytes,
        stdout_sha256: hex::encode(Sha256::digest(output.stdout)),
    };
    println!("{}", serde_json::to_string(&sample)?);
    Ok(())
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    if let [flag, job, exe] = &args[..]
        && flag == "--measure"
    {
        let i: usize = job.to_str().context("job index")?.parse()?;
        return measure(Path::new(exe), JOBS.get(i).context("unknown job")?);
    }
    let [old, new, output] = &args[..] else {
        anyhow::bail!("usage: archive_reads BEFORE AFTER NEW.csv")
    };
    let binaries = [old, new];
    let [a, b] = binaries.map(|exe| fs::read(exe).map(|b| hex::encode(Sha256::digest(b))));
    let ids = [a?, b?];
    ensure!(ids[0] != ids[1], "expected two different executables");
    let mut csv = csv::Writer::from_writer(fs::File::create_new(output)?);
    csv.write_record([
        "job",
        "round",
        "order",
        "version",
        "wall_ns",
        "peak_rss_bytes",
        "stdout_sha256",
        "exe_sha256",
    ])?;
    let supervisor = env::current_exe()?;
    for (i, job) in JOBS.iter().enumerate() {
        let mut expected = None;
        for round in 0..=6 {
            let first = usize::from(round > 0 && round % 2 == 0);
            for (order, index) in [first, 1 - first].into_iter().enumerate() {
                let out = Command::new(&supervisor)
                    .arg("--measure")
                    .arg(i.to_string())
                    .arg(binaries[index])
                    .output()?;
                ensure!(
                    out.status.success(),
                    "{}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let s: Sample = serde_json::from_slice(&out.stdout)?;
                ensure!(
                    expected.get_or_insert_with(|| s.stdout_sha256.clone()) == &s.stdout_sha256,
                    "output changed for {job:?}"
                );
                csv.serialize((
                    job[0],
                    round,
                    order + 1,
                    ["before", "after"][index],
                    s.wall_ns,
                    s.peak_rss_bytes,
                    s.stdout_sha256,
                    &ids[index],
                ))?;
            }
            csv.flush()?;
        }
        println!("{}: warm-ups and six pairs matched", job[0]);
    }
    Ok(())
}
