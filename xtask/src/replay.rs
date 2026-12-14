//! Replay training in independent CLI processes and check both verified bundles.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    env,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};

#[derive(clap::Args)]
pub struct Args {
    /// Training rows. The fixture uses a 2,048-row update.
    #[arg(long, default_value_t = 1_000_000, value_parser = clap::value_parser!(u64).range(2049..=1_000_000_000))]
    rows: u64,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=256))]
    threads: u32,
    #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u32).range(1..=1024))]
    width: u32,
    /// Linux: delegated cgroup v2 parent for one CPU, 256 MiB, no swap.
    #[arg(long)]
    cgroup: Option<PathBuf>,
}

// This supervisor has exactly one child so the peak cannot include Cargo,
// fixture generation or any other run. Nothing in this process is timed.
pub fn measure(command: &[OsString]) -> Result<()> {
    let mut cmd = Command::new(&command[0]);
    cmd.args(&command[1..]).stderr(Stdio::inherit());
    let start = Instant::now();
    let child = cmd.output()?;
    let seconds = start.elapsed().as_secs_f64();
    ensure!(child.status.success(), "worker failed: {}", child.status);
    let result: Value = serde_json::from_slice(&child.stdout)?;
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    let peak = {
        use nix::sys::resource::{UsageWho, getrusage};
        let bytes = getrusage(UsageWho::RUSAGE_CHILDREN)?.max_rss() as u64
            * if cfg!(target_os = "linux") { 1024 } else { 1 };
        (bytes > 0).then_some(bytes)
    };
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let peak = result["peak_rss_bytes"].as_u64().filter(|&n| n > 0);
    println!(
        "{}",
        json!({"wall_seconds": seconds, "peak_rss_bytes": peak, "result": result})
    );
    Ok(())
}

pub fn timed(cmd: &Command, cgroup: Option<&Path>, mib: u64) -> Result<Value> {
    let scope = cgroup
        .map(|path| crate::cgroup::Scope::create(path, mib))
        .transpose()?;
    let mut measure = Command::new(env::current_exe()?);
    measure.arg("measure");
    if let Some(scope) = &scope {
        measure.arg("--cgroup").arg(scope.path());
    }
    let output = measure
        .envs(cmd.get_envs().filter_map(|(k, v)| v.map(|s| (k, s))))
        .arg(cmd.get_program())
        .args(cmd.get_args())
        .stderr(Stdio::inherit())
        .output()?;
    ensure!(output.status.success(), "failed measuring {cmd:?}");
    let mut report: Value = serde_json::from_slice(&output.stdout)?;
    if let Some(scope) = scope {
        report["cgroup"] = scope.report()?;
    }
    Ok(report)
}

fn write(path: &Path, data: &Value) -> Result<()> {
    serde_json::to_writer_pretty(fs::File::create_new(path)?, data)?;
    Ok(())
}

pub fn run(args: Args) -> Result<()> {
    if let Some(dir) = &args.cgroup {
        ensure!(args.threads == 1, "the cgroup run uses one CPU thread");
        crate::cgroup::Scope::create(dir, 256)?;
    }
    let rows = args.rows;
    let pause = match rows {
        1_000_000 => 247,
        10_000_000 => 2403,
        100_000_000 => 24413,
        1_000_000_000 => 244141,
        _ => rows.div_ceil(2048) / 2,
    };
    let bin = super::build("tabrivet", true)?;
    let scale = super::build("scale", true)?;
    fs::create_dir_all("runs")?;
    ensure!(
        fs2::available_space("runs")? >= rows * 32 + (128 << 20),
        "insufficient space in runs/"
    );
    let out = super::output_dir("replay.")?;
    let table = out.join("table");
    super::run(
        Command::new(scale)
            .arg(&table)
            .arg("--rows")
            .arg(rows.to_string())
            .arg("--threads")
            .arg(args.threads.to_string())
            .arg("--width")
            .arg(args.width.to_string()),
    )?;
    execute(&bin, &table, &out, pause, args.cgroup.as_deref())
}

fn execute(bin: &Path, table: &Path, out: &Path, pause: u64, cgroup: Option<&Path>) -> Result<()> {
    let config = table.join("config.toml");
    let single = out.join("single");
    let resumed = out.join("resumed");
    let train = |name: &str, args: &mut Command| -> Result<Value> {
        let mut report = timed(args.arg("--quiet"), cgroup, 256)?;
        let result = report
            .as_object_mut()
            .context("missing timings")?
            .remove("result")
            .context("missing report")?;
        write(&out.join(format!("{name}.json")), &result)?;
        write(&out.join(format!("{name}.time.json")), &report)?;
        let ram = crate::ram_mib(&report["peak_rss_bytes"]);
        println!("{name}: {ram} peak RAM · {report}");
        Ok(result)
    };
    let read = |cmd: &mut Command, path: &Path| -> Result<Value> {
        let output = cmd.stderr(Stdio::inherit()).output()?;
        ensure!(output.status.success(), "{cmd:?} failed");
        let data = serde_json::from_slice(&output.stdout)?;
        write(path, &data)?;
        Ok(data)
    };
    let inspect = |dir: &Path, name: &str, path: &Path| {
        read(
            Command::new(bin)
                .arg("inspect")
                .arg(dir.join(format!("{name}.safetensors"))),
            path,
        )
    };
    let full = train(
        "continuous",
        Command::new(bin)
            .arg("train")
            .arg(&config)
            .arg("--run")
            .arg(&single),
    )?;
    let paused = train(
        "paused",
        Command::new(bin)
            .arg("train")
            .arg(&config)
            .arg("--run")
            .arg(&resumed)
            .arg("--max-steps")
            .arg(pause.to_string()),
    )?;
    ensure!(
        paused["status"] == "paused" && paused["updates"] == pause,
        "did not pause at update {pause}"
    );
    inspect(&resumed, "latest", &out.join("midpoint.json"))?;
    let completed = train("completed", Command::new(bin).arg("resume").arg(&resumed))?;
    ensure!(
        completed["status"] == "completed" && completed["updates"] == full["updates"],
        "inconsistent completion reports"
    );
    for kind in ["latest", "best"] {
        let original = inspect(&single, kind, &single.join(format!("{kind}.json")))?;
        let replay = inspect(&resumed, kind, &resumed.join(format!("{kind}.json")))?;
        ensure!(
            original == replay && original["content_sha256"].is_string(),
            "different {kind} state"
        );
        println!("Matched {kind}: {}", original["content_sha256"]);
    }
    let metrics = read(
        Command::new(bin)
            .arg("evaluate")
            .arg(resumed.join("best.safetensors"))
            .arg(table.join("validation.csv"))
            .args(["--batch-size", "2048"]),
        &out.join("evaluation.json"),
    )?;
    ensure!(
        metrics == completed["best"]["metrics"],
        "standalone evaluation differs from training"
    );
    println!("{metrics}\nReports, data and models: {}", out.display());
    Ok(())
}
