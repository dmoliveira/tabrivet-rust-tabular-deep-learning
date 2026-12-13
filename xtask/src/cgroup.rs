//! Optional cgroup v2 measurement. Use an already delegated directory:
//! only create transient children, never change the parent's limits.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process,
};

fn delegated(root: &Path) -> Result<PathBuf> {
    ensure!(
        cfg!(target_os = "linux"),
        "cgroup v2 measurements require Linux"
    );
    let root = root.canonicalize()?;
    ensure!(
        root.starts_with("/sys/fs/cgroup") && root.join("cgroup.controllers").is_file(),
        "expected a delegated cgroup v2 directory under /sys/fs/cgroup"
    );
    Ok(root)
}

pub fn join(path: &Path) -> Result<()> {
    let dir = delegated(path)?;
    ensure!(
        dir.file_name()
            .is_some_and(|s| s.to_string_lossy().starts_with("tabrivet-")),
        "unexpected scope"
    );
    fs::write(dir.join("cgroup.procs"), process::id().to_string())?;
    Ok(())
}

/// The parent stays outside the scope to collect `memory.peak` after exit.
pub struct Scope(PathBuf, u64);

impl Scope {
    pub fn create(root: &Path, mib: u64) -> Result<Self> {
        let path = delegated(root)?.join(format!("tabrivet-{}", process::id()));
        fs::create_dir(&path).context("cannot create a child in the delegated cgroup")?;
        let scope = Self(path, mib << 20);
        for (file, limit) in [
            ("cpu.max", "100000 100000".to_string()),
            ("memory.max", scope.1.to_string()),
            ("memory.swap.max", "0".to_string()),
        ] {
            let file = scope.0.join(file);
            ensure!(
                file.is_file(),
                "delegate the cpu and memory controllers first"
            );
            fs::write(&file, &limit)?;
            ensure!(
                fs::read_to_string(&file)?.trim() == limit,
                "kernel rejected {}",
                file.display()
            );
        }
        Ok(scope)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    pub fn report(&self) -> Result<Value> {
        let peak = fs::read_to_string(self.0.join("memory.peak"))?
            .trim()
            .parse::<u64>()?;
        let mut events = BTreeMap::new();
        let text = fs::read_to_string(self.0.join("memory.events"))?;
        for line in text.lines() {
            let (key, count) = line.split_once(' ').context("invalid memory.events")?;
            events.insert(key, count.parse::<u64>()?);
        }
        ensure!(
            peak > 0 && events.get("oom") == Some(&0) && events.get("oom_kill") == Some(&0),
            "invalid cgroup peak or out of memory: {peak} bytes, {events:?}"
        );
        Ok(
            json!({"peak_bytes":peak, "limit_bytes":self.1, "cpus":1, "swap_bytes":0, "events":events}),
        )
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Err(e) = fs::remove_dir(&self.0) {
            eprintln!("Could not remove empty scope {}: {e}", self.0.display());
        }
    }
}
