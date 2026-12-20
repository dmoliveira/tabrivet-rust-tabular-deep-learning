//! Build checks around a complete pair or triple, outside the measured
//! supervisor. Never inspect a duration or score to decide whether to retry.
use anyhow::{Result, ensure};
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
    pub(in crate::compare) const SLOT_SECONDS: usize = 3600;

    /// A rejected attempt must name a process the guard can detect.
    pub(in crate::compare) fn detects(name: &str) -> bool {
        matches!(
            name,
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
                | "story_alloc"
                | "buyer_bm25"
                | "graph_sweep"
                | "hybrid_age"
                | "hybrid_stock"
                | "prefix_reports"
                | "prefix_reports_alloc"
                | "shared_alloc"
                | "shared_calls"
                | "class_alloc"
                | "class_calls"
                | "row_groups_alloc"
                | "row_groups_allo"
                | "dense_filter"
                | "csr_cosine"
                | "csr_cosine_alloc"
                | "inverted_cosine"
                | "inverted_cosine_alloc"
                | "selected_history"
                | "selected_history_alloc"
                | "history_session"
                | "live_profiles"
                | "live_profiles_alloc"
                | "live_shoppers"
                // Linux ps can report only the first 15 bytes of comm.
                | "csr_cosine_allo"
                | "selected_histor"
                | "live_profiles_a"
                | "prefix_reports_"
                | "story-engines"
        )
    }

    pub fn new(path: &Path) -> Result<Self> {
        Ok(Self(File::create_new(path)?))
    }

    pub(in crate::compare) fn pair<T: Serialize>(
        &mut self,
        histogram: bool,
        round: usize,
        run: impl FnMut(usize) -> Result<T>,
    ) -> Result<[T; 2]> {
        self.first_clear(histogram, round, run, competing)
    }

    pub(in crate::compare) fn triple<T: Serialize>(
        &mut self,
        round: usize,
        run: impl FnMut(usize) -> Result<T>,
    ) -> Result<[T; 3]> {
        self.first_clear(false, round, run, competing)
    }

    /// A single indivisible schedule: a build after any command invalidates
    /// the entire prefix. Retain every attempt, including the first clear one.
    pub(in crate::compare) fn schedule<T: Serialize, const N: usize>(
        &mut self,
        round: usize,
        run: impl FnMut(usize) -> Result<T>,
    ) -> Result<[T; N]> {
        self.first_clear(false, round, run, competing)
    }

    fn first_clear<T: Serialize, const N: usize>(
        &mut self,
        histogram: bool,
        round: usize,
        mut run: impl FnMut(usize) -> Result<T>,
        mut snapshot: impl FnMut() -> Result<Vec<String>>,
    ) -> Result<[T; N]> {
        let start = Instant::now();
        let mut waits = 0;
        loop {
            ensure!(
                // A full workspace build can take more than ten minutes.
                // Bound the wait without loosening the overlap checks.
                start.elapsed() < Duration::from_secs(Self::SLOT_SECONDS as u64),
                "no clear measurement slot for round {round}"
            );
            if !snapshot()?.is_empty() {
                waits += 1;
                std::thread::sleep(Duration::from_secs(1));
                continue;
            }
            let mut samples: [Option<T>; N] = std::array::from_fn(|_| None);
            let mut busy = vec![];
            for (i, sample) in samples.iter_mut().enumerate() {
                *sample = Some(run(i)?);
                busy = snapshot()?;
                if !busy.is_empty() {
                    break;
                }
            }
            let accepted = busy.is_empty();
            writeln!(
                self.0,
                "{}",
                json!({"histogram":histogram,"round":round,
                "waits":waits,"busy":busy,"accepted":accepted,"samples":samples.as_slice()})
            )?;
            if accepted {
                // The only early exit records a nonempty busy list.
                return Ok(samples.map(|s| s.expect("completed all sides")));
            }
            eprintln!("Build overlap: discarding round {round} and retrying all {N} sides");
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
        .filter(|(pid, _, name)| !ancestors.contains(pid) && Guard::detects(name))
        .map(|(_, _, name)| name.to_owned())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignore_only_own_ancestors_and_handle_spaces_in_paths() -> Result<()> {
        let ps = "   7  1 /bin/cargo\n 8  7 xtask\n9  7 /Other Project/target/xtask\n10 1 /Tool Chain/rustc\n11 1 code\n12 1 class_calls\n13 1 class_alloc";
        assert_eq!(
            tools(ps, 8)?,
            ["xtask", "rustc", "class_calls", "class_alloc"]
        );
        assert!(tools(ps, 14).is_err());
        Ok(())
    }

    #[test]
    fn detect_truncated_worker_names_in_linux_snapshots() -> Result<()> {
        for worker in [
            "csr_cosine_alloc",
            "inverted_cosine_alloc",
            "selected_history",
            "selected_history_alloc",
            "live_profiles_alloc",
            "prefix_reports_alloc",
        ] {
            let comm = &worker[..15];
            let ps = format!("1 0 init\n2 1 xtask\n3 1 {comm}\n4 1 {worker}");
            assert_eq!(tools(&ps, 2)?, [comm, worker]);
        }
        Ok(())
    }

    #[test]
    fn discard_partial_and_complete_overlaps_and_keep_first_clear_pair() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let log = dir.path().join("attempts.jsonl");
        let mut guard = Guard::new(&log)?;
        let mut snapshots = [false, true, false, false, true, false, false, false].into_iter();
        let mut order = vec![];
        let accepted: [usize; 2] = guard.first_clear(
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

    #[test]
    fn interrupted_triples_restart_at_the_first_engine() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let log = dir.path().join("triples.jsonl");
        let mut guard = Guard::new(&log)?;
        let mut checks = 0;
        let mut order = vec![];
        let accepted: [usize; 3] = guard.first_clear(
            false,
            0,
            |i| {
                order.push(i);
                Ok(order.len())
            },
            || {
                checks += 1;
                // Stop after the second engine, then after the third.
                Ok(if matches!(checks, 3 | 7) {
                    vec!["rustc".into()]
                } else {
                    vec![]
                })
            },
        )?;
        assert_eq!(order, [0, 1, 0, 1, 2, 0, 1, 2]);
        assert_eq!(accepted, [6, 7, 8]);
        let attempts = std::fs::read_to_string(log)?
            .lines()
            .map(serde_json::from_str::<serde_json::Value>)
            .collect::<serde_json::Result<Vec<_>>>()?;
        assert_eq!(attempts[0]["samples"], json!([1, 2, null]));
        assert_eq!(attempts[1]["accepted"], false);
        assert_eq!(attempts[2]["samples"], json!(accepted));
        Ok(())
    }
}
