//! Optional build checks around a complete pair, outside the measured
//! supervisor. Never inspect a duration or score to decide whether to retry.
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::json;
use std::{
    fs::File,
    io::Write,
    path::Path,
    process::Command,
    time::{Duration, Instant},
};

pub(in crate::compare) struct Guard(File);

impl Guard {
    pub fn new(path: &Path) -> Result<Self> {
        Ok(Self(File::create_new(path)?))
    }

    pub(super) fn pair<T: Serialize>(
        &mut self,
        histogram: bool,
        round: usize,
        run: impl FnMut(usize) -> Result<T>,
    ) -> Result<[T; 2]> {
        self.first_clear(histogram, round, run, competing)
    }

    fn first_clear<T: Serialize>(
        &mut self,
        histogram: bool,
        round: usize,
        mut run: impl FnMut(usize) -> Result<T>,
        mut snapshot: impl FnMut() -> Result<Vec<String>>,
    ) -> Result<[T; 2]> {
        let start = Instant::now();
        let mut waits = 0;
        loop {
            ensure!(
                // A full workspace build can take more than ten minutes.
                // Bound the wait without loosening the overlap checks.
                start.elapsed() < Duration::from_secs(3600),
                "no clear measurement slot for round {round}"
            );
            if !snapshot()?.is_empty() {
                waits += 1;
                std::thread::sleep(Duration::from_secs(1));
                continue;
            }
            let first = run(0)?;
            let mut busy = snapshot()?;
            let second = if busy.is_empty() {
                let second = run(1)?;
                busy = snapshot()?;
                Some(second)
            } else {
                None
            };
            let accepted = busy.is_empty();
            writeln!(
                self.0,
                "{}",
                json!({"histogram":histogram,"round":round,
                "waits":waits,"busy":busy,"accepted":accepted,"samples":[first,second]})
            )?;
            if accepted {
                return Ok([first, second.context("missing second call")?]);
            }
            eprintln!("Build overlap: discarding round {round} and retrying both sides");
            waits = 0;
        }
    }
}

// Record only the tool names, never command lines or project paths.
fn competing() -> Result<Vec<String>> {
    let snapshot = Command::new("ps")
        .args(["-axo", "pid=,ppid=,comm="])
        .output()?;
    ensure!(
        snapshot.status.success(),
        "cannot check for competing builds"
    );
    tools(
        &String::from_utf8_lossy(&snapshot.stdout),
        std::process::id(),
    )
}

fn tools(text: &str, caller: u32) -> Result<Vec<String>> {
    let mut rows = Vec::new();
    for line in text.lines() {
        let field = |s: &str| s.find(char::is_whitespace).unwrap_or(s.len());
        let line = line.trim_start();
        let (pid, rest) = line.split_at(field(line));
        let rest = rest.trim_start();
        let (parent, path) = rest.split_at(field(rest));
        let (pid, parent) = (pid.parse::<u32>()?, parent.parse::<u32>()?);
        let name = path.trim().rsplit('/').next().unwrap_or_default();
        rows.push((pid, parent, name));
    }
    let mut pid = caller;
    let mut ancestors = vec![];
    while pid != 0 && !ancestors.contains(&pid) {
        ancestors.push(pid);
        let Some(&(_, parent, _)) = rows.iter().find(|r| r.0 == pid) else {
            break;
        };
        pid = parent;
    }
    ensure!(
        rows.iter().any(|r| r.0 == caller),
        "incomplete process snapshot"
    );
    Ok(rows
        .into_iter()
        .filter(|(pid, _, name)| {
            !ancestors.contains(pid)
                && matches!(
                    *name,
                    "cargo"
                        | "rustc"
                        | "rustdoc"
                        | "rustfmt"
                        | "clippy-driver"
                        | "clang"
                        | "clang++"
                        | "cc"
                        | "cc1plus"
                        | "ld"
                        | "ld64"
                        | "xtask"
                        | "tabrivet"
                        | "story_reference"
                        | "story_filters"
                        | "hybrid_stock"
                )
        })
        .map(|(_, _, name)| name.to_owned())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignore_only_own_ancestors_and_handle_spaces_in_paths() -> Result<()> {
        let ps = "   7  1 /bin/cargo\n 8  7 xtask\n9  7 /Other Project/target/xtask\n10 1 /Tool Chain/rustc\n11 1 code";
        assert_eq!(tools(ps, 8)?, ["xtask", "rustc"]);
        assert!(tools(ps, 12).is_err());
        Ok(())
    }

    #[test]
    fn discard_partial_and_complete_overlaps_and_keep_first_clear_pair() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let log = dir.path().join("attempts.jsonl");
        let mut guard = Guard::new(&log)?;
        let mut snapshots = [false, true, false, false, true, false, false, false].into_iter();
        let mut order = vec![];
        let accepted = guard.first_clear(
            true,
            2,
            |i| {
                order.push(i);
                Ok(order.len())
            },
            || {
                Ok(if snapshots.next().unwrap() {
                    vec!["cargo".into()]
                } else {
                    vec![]
                })
            },
        )?;
        assert_eq!(accepted, [4, 5]);
        assert_eq!(order, [0, 0, 1, 0, 1]);
        let attempts = std::fs::read_to_string(log)?
            .lines()
            .map(serde_json::from_str::<serde_json::Value>)
            .collect::<serde_json::Result<Vec<_>>>()?;
        assert_eq!(attempts.len(), 3);
        for (i, a) in attempts.iter().enumerate() {
            assert_eq!(a["accepted"], i == 2);
            assert_eq!(a["samples"], json!([[1, null], [2, 3], [4, 5]])[i]);
        }
        Ok(())
    }
}
