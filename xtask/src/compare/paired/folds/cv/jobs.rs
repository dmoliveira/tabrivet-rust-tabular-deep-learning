//! Shared AB/BA protocol for matched five-fold commands.
//! Run one warm-up per arm, then each seed once in each order.
use super::{
    K, SEED, SEEDS, SELECTION, SOURCES, Worker, atlas, digest, read_json, recipe, relative_paths,
    replay, sha256,
};
use crate::compare::trials;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs, path::Path};

pub(super) const CSV: &str = "out-of-fold.csv";

pub(super) fn without_cost(mut report: Value) -> Result<Value> {
    let fields = report.as_object_mut().context("missing report")?;
    for name in ["elapsed_seconds", "peak_rss_bytes", "peak_rss_mib"] {
        fields.remove(name).context("missing CLI cost")?;
    }
    Ok(report)
}

pub(super) fn print_costs(cost: &Value) {
    for name in ["wall_ms", "operation_ms", "peak_bytes", "peak_mib"] {
        let v = &cost[name];
        if v.is_null() {
            println!("{name} ↓ unavailable");
        } else {
            println!(
                "{name} ↓ {:.3} → {:.3} · paired Δ {:+.3} · {}/6 lower",
                v["previous"].as_f64().unwrap(),
                v["current"].as_f64().unwrap(),
                v["paired_delta"].as_f64().unwrap(),
                v["wins"]
            );
        }
    }
}

pub(super) struct Pair<'a> {
    pub dataset: usize,
    pub modes: &'static [&'static str; 2],
    pub margins: [f64; 2],
    /// Include the dataset in multi-dataset protocols.
    pub context: &'a str,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Observation {
    pub round: usize,
    pub mode: String,
    pub seed: u64,
    recipe_sha256: String,
    process: atlas::Timing,
    pub report: Value,
    binding_sha256: String,
}

impl Observation {
    fn binding(&self, context: &str, worker: &str) -> Result<String> {
        let data = serde_json::to_vec(&(
            context,
            worker,
            self.round,
            &self.mode,
            self.seed,
            &self.recipe_sha256,
            &self.process,
            &self.report,
        ))?;
        sha256(data.as_slice())
    }

    /// Outside the timing boundary, check the physical inputs and outputs.
    pub fn files(
        &self,
        dir: &Path,
        worker: &Worker,
        name: &str,
        margin: f64,
    ) -> Result<Vec<Vec<f64>>> {
        let base = dir.join(&self.mode);
        ensure!(digest(&base.join("train.csv"))? == self.report["source"]["sha256"]);
        ensure!(digest(&base.join(format!("{}.yaml", self.seed)))? == self.recipe_sha256);
        let run = base.join(format!("round-{}", self.round));
        super::check_files(worker, &run, name, &self.report, margin)?;
        let mut histories = Vec::with_capacity(K);
        for id in 0..K {
            let path = run.join(format!("fold-{id:03}"));
            histories.push(super::history(
                &path,
                name,
                self.seed,
                margin,
                &self.report["folds"][id],
            )?);
        }
        let path = run.join(CSV);
        if let Some(file) = self.report.get("out_of_fold") {
            ensure!(
                digest(&path)? == file["sha256"] && path.metadata()?.len() == file["bytes"],
                "changed predictions {}",
                path.display()
            );
        } else {
            ensure!(!path.try_exists()?, "unexpected predictions");
        }
        Ok(histories)
    }
}

impl Pair<'_> {
    fn recipe(&self, seed: u64, arm: usize) -> Result<String> {
        let source = SOURCES[self.dataset];
        let mut text = recipe(source, seed)?;
        let margin = self.margins[arm];
        if margin != 0. {
            if source.name == "cars" {
                text.push_str(&format!("  min_delta: {margin}\n"));
            } else {
                text = text.replace("training: {", &format!("training: {{min_delta: {margin}, "));
            }
            ensure!(text.matches("min_delta:").count() == 1);
        }
        Ok(text)
    }

    fn schedule(&self) -> impl Iterator<Item = (usize, usize, usize)> {
        trials::schedule(self.modes).map(|(round, mode)| {
            let arm = usize::from(mode == self.modes[1]);
            (round, arm, round.saturating_sub(1) % SEEDS.len())
        })
    }

    pub fn measure(
        &self,
        dir: &Path,
        worker: &Worker,
        cli: &str,
        inputs: [&[u8]; 2],
        flags: [&[&str]; 2],
    ) -> Result<Vec<Observation>> {
        let source = SOURCES[self.dataset];
        let validation = Path::new("examples")
            .join(source.name)
            .join("validation.csv");
        for (arm, (mode, input)) in self.modes.iter().zip(inputs).enumerate() {
            let base = dir.join(mode);
            fs::create_dir(&base)?;
            fs::write(base.join("train.csv"), input)?;
            fs::copy(&validation, base.join("validation.csv"))?;
            ensure!(digest(&base.join("validation.csv"))? == SELECTION[self.dataset]);
            for seed in SEEDS {
                fs::write(base.join(format!("{seed}.yaml")), self.recipe(seed, arm)?)?;
            }
        }
        let mut processes = Vec::new();
        for (round, arm, index) in self.schedule() {
            let mode = self.modes[arm];
            let seed = SEEDS[index];
            let base = dir.join(mode);
            let path = base.join(format!("{seed}.yaml"));
            let run = base.join(format!("round-{round}"));
            let recipe_sha256 = digest(&path)?;
            let mut cmd = worker.command();
            cmd.arg("cross-validate")
                .arg(path)
                .args([
                    "--group",
                    source.id,
                    "--folds",
                    &K.to_string(),
                    "--split-seed",
                    &SEED.to_string(),
                    "--run",
                ])
                .arg(&run)
                .args(flags[arm]);
            println!("{} · round {round} · {mode} · seed {seed}", source.name);
            let (mut process, mut report) = atlas::worker(&cmd)?;
            if !cfg!(any(target_os = "linux", target_os = "macos")) {
                process.peak_rss_bytes = None;
            }
            ensure!(
                report == read_json(&run.join("report.json"))?,
                "CLI and saved report differ"
            );
            relative_paths(&run, &mut report)?;
            let mut row = Observation {
                round,
                mode: mode.into(),
                seed,
                recipe_sha256,
                process,
                report,
                binding_sha256: String::new(),
            };
            row.binding_sha256 = row.binding(self.context, cli)?;
            processes.push(row);
        }
        Ok(processes)
    }

    pub fn verify(
        &self,
        rows: &[Observation],
        cli: &str,
        cv: &Value,
        mut check: impl FnMut(&Observation, usize, usize, &Value) -> Result<()>,
    ) -> Result<Value> {
        ensure!(
            rows.len() == self.schedule().count(),
            "incomplete paired study"
        );
        let mut wall = [[0.; 2]; 6];
        let mut op = wall;
        let mut peak = wall;
        let mut complete = true;
        for (row, (round, arm, index)) in rows.iter().zip(self.schedule()) {
            // The seed-specific recipe was verified against the example
            // when replaying the original five-fold study.
            let original = &cv["archive"]["processes"][self.dataset * SEEDS.len() + index];
            let expected = if self.margins[arm] == 0. {
                original["recipe_sha256"]
                    .as_str()
                    .context("missing reference recipe")?
                    .to_owned()
            } else {
                sha256(self.recipe(SEEDS[index], arm)?.as_bytes())?
            };
            ensure!(
                row.round == round
                    && row.mode == self.modes[arm]
                    && row.seed == SEEDS[index]
                    && row.recipe_sha256 == expected
                    && row.binding(self.context, cli)? == row.binding_sha256,
                "changed order, worker, timing or report in round {round} {}",
                self.modes[arm]
            );
            let (seconds, _) = replay::check_cost(&row.process, &row.report)?;
            check(row, arm, index, &original["report"])?;
            if round == 0 {
                continue;
            }
            wall[round - 1][arm] = row.process.wall_seconds * 1e3;
            op[round - 1][arm] = seconds * 1e3;
            if let Some(bytes) = row.process.peak_rss_bytes {
                peak[round - 1][arm] = bytes as f64;
            } else {
                complete = false;
            }
        }
        Ok(json!({"modes":self.modes,
            "wall_ms":trials::metric(wall,false),"operation_ms":trials::metric(op,false),
            "peak_bytes":complete.then(|| trials::metric(peak,false)),
            "peak_mib":complete.then(|| trials::metric(peak.map(|p|p.map(|v|v/1_048_576.)),false))}))
    }
}

#[test]
fn reject_transposed_observations_and_suppress_incomplete_peaks() -> Result<()> {
    let pair = Pair {
        dataset: 0,
        modes: &["column", "automatic"],
        margins: [0.; 2],
        context: "fixture",
    };
    let cv =
        json!({"archive":{"processes":SEEDS.map(|seed|json!({"recipe_sha256":seed.to_string()}))}});
    let mut rows = Vec::new();
    for (round, arm, index) in pair.schedule() {
        let seed = SEEDS[index];
        let mut row = Observation {
            round,
            seed,
            mode: pair.modes[arm].into(),
            recipe_sha256: seed.to_string(),
            process: atlas::Timing {
                wall_seconds: 2. + round as f64,
                peak_rss_bytes: (round != 0).then_some(2_097_152),
            },
            report: json!({"elapsed_seconds":1.,"peak_rss_bytes":1048576,"peak_rss_mib":1.}),
            binding_sha256: String::new(),
        };
        row.binding_sha256 = row.binding(pair.context, "cli")?;
        rows.push(row);
    }
    let verify = |rows: &[Observation], cli| pair.verify(rows, cli, &cv, |_, _, _, _| Ok(()));
    let complete = verify(&rows, "cli")?;
    assert_eq!(complete["peak_mib"]["previous"], 2.);
    assert!(verify(&rows, "different").is_err());
    rows.swap(2, 6);
    assert!(verify(&rows, "cli").is_err());
    rows.swap(2, 6);
    rows[2].process.peak_rss_bytes = None;
    assert!(verify(&rows, "cli").is_err());
    rows[2].binding_sha256 = rows[2].binding(pair.context, "cli")?;
    let partial = verify(&rows, "cli")?;
    assert!(partial["peak_bytes"].is_null() && partial["peak_mib"].is_null());
    assert_eq!(partial["wall_ms"], complete["wall_ms"]);
    assert_eq!(partial["operation_ms"], complete["operation_ms"]);
    Ok(())
}
