//! Compare starting over and continuing after exactly six fits. Retain
//! all three clocks in each round: setup, fresh process, resumed process.
mod collect;

use super::{AUDITED, RESULTS, SEEDS, hash, numbers, replay};
use crate::compare::{
    atlas::Timing,
    digest, document,
    report::median,
    trials::costs::{Costs, print_costs},
    valid_hash,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

const FILE: &str = "native-search-recovery.json";
const PUBLISHED: &str = "8afd5143e2bcb79233ab769ecfd13564a7eff16061b133911f00a423ebd26741";
const PROTOCOL: &str = "278d1a133d0e2070fe9237bff911b1dadba3a8688430db932099d377d5958c6e";
const SEARCH: Option<u64> = Some(2026);
const MODES: [&str; 2] = ["fresh", "resume"];
type Files = BTreeMap<String, String>;

#[derive(clap::Args)]
pub struct Args {
    /// Verify the retained runs against the original restaurant leaderboard.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include the per-round measurements and all three timing boundaries.
    #[arg(long, requires = "archive")]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    version: u8,
    protocol_sha256: String,
    reference_sha256: String,
    cli_sha256: String,
    rounds: Vec<Round>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Round {
    round: usize,
    setup: Timing,
    pause: Value,
    before: Files,
    arms: [Arm; 2],
    after_sha256: String,
    binding_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Arm {
    mode: String,
    process: Timing,
    memory: Value,
    board_sha256: String,
    /// Trial then seed order, including the original six times on resume.
    fit_seconds: [f64; 12],
}

impl Round {
    fn binding(&self, cli: &str) -> Result<String> {
        let mut record = serde_json::to_value(self)?;
        record.as_object_mut().unwrap().remove("binding_sha256");
        hash(&(PROTOCOL, AUDITED, cli, record))
    }
}

fn order(round: usize) -> [&'static str; 2] {
    if round > 0 && round.is_multiple_of(2) {
        ["resume", "fresh"]
    } else {
        MODES
    }
}

fn paused() -> Value {
    json!({"status":"paused","fits":12,"completed_fits":6,"next_trial":6,"next_seed":42})
}

fn files() -> impl Iterator<Item = String> {
    [1, 3].into_iter().flat_map(|id| {
        SEEDS.into_iter().flat_map(move |seed| {
            [
                "best.safetensors",
                "latest.safetensors",
                "previous.safetensors",
                "metrics.jsonl",
                "config.toml",
                "tuning.json",
                "result.json",
            ]
            .into_iter()
            .map(move |file| format!("trial-{id:03}/seed-{seed}/{file}"))
        })
    })
}

fn reference() -> Result<Value> {
    ensure!(digest(Path::new("benchmarks/search-recovery-protocol.md"))? == PROTOCOL);
    // Reuse the independently checked curves, stopping decisions, scores,
    // trial settings and model identities instead of archiving new copies.
    let original = super::verify(Path::new(RESULTS))?;
    let study = serde_json::from_value(original["archive"].clone())?;
    let board = replay::board(&study, SEARCH);
    ensure!(numbers(SEARCH) == [1, 3, 6, 8] && board["leaderboard"][0]["number"] == 6);
    Ok(board)
}

fn resumed(mut board: Value) -> Value {
    for trial in board["leaderboard"].as_array_mut().unwrap() {
        if matches!(trial["number"].as_u64(), Some(1 | 3)) {
            for fit in trial["runs"].as_array_mut().unwrap() {
                fit["recovery"] = "reused".into();
            }
        }
    }
    board
}

fn summarize(study: Study, board: &Value) -> Result<Value> {
    ensure!(
        study.version == 1
            && study.protocol_sha256 == PROTOCOL
            && study.reference_sha256 == AUDITED
            && valid_hash(&study.cli_sha256)
            && study.rounds.len() == 7,
        "changed search recovery study"
    );
    let boards = [hash(board)?, hash(&resumed(board.clone()))?];
    let mut second = Costs::default();
    let mut staged = Costs::default();
    let mut sunk = Costs::default();
    let mut setup_wall = Vec::new();
    let mut setup_peak = Vec::new();
    for (i, r) in study.rounds.iter().enumerate() {
        ensure!(
            i == r.round
                && r.pause == paused()
                && r.binding_sha256 == r.binding(&study.cli_sha256)?
                && r.before.len() == files().count()
                && files().all(|key| r.before.get(&key).is_some_and(|d| valid_hash(d)))
                && hash(&r.before)? == r.after_sha256,
            "changed setup or recovered files in round {i}"
        );
        if i != 0 {
            setup_wall.push(r.setup.wall_seconds * 1e3);
            if let Some(bytes) = r.setup.peak_rss_bytes {
                setup_peak.push(bytes as f64);
            }
        }
        for (arm, mode) in r.arms.iter().zip(order(i)) {
            let index = usize::from(mode == "resume");
            ensure!(
                arm.mode == mode
                    && arm.board_sha256 == boards[index]
                    && arm.memory.as_object().is_some_and(|m| m.len() == 2)
                    && arm.fit_seconds.iter().all(|&x| x > 0.),
                "changed {mode} result in round {i}"
            );
            let mut memory = arm.memory.clone();
            memory["elapsed_seconds"] = arm.fit_seconds[index * 6..].iter().sum::<f64>().into();
            second.add(i, index, &arm.process, &memory)?;
            staged.add(i, index, &arm.process, &memory)?;
            sunk.add(i, index, &arm.process, &memory)?;
            if index == 1 {
                // The pause report has no internal memory sample. Only the
                // process supervisor records the peak for the setup command.
                let setup = json!({"elapsed_seconds":arm.fit_seconds[..6].iter().sum::<f64>(),
                    "peak_rss_bytes":null,"peak_rss_mib":null});
                staged.add(i, 1, &r.setup, &setup)?;
                for side in [0, 1] {
                    sunk.add(i, side, &r.setup, &setup)?;
                }
            }
        }
    }
    let mut epochs = [0u64; 2];
    let mut selected = [0u64; 2];
    for trial in board["leaderboard"].as_array().unwrap() {
        let part = usize::from(trial["number"].as_u64().unwrap() > 3);
        for fit in trial["runs"].as_array().unwrap() {
            epochs[part] += fit["completed_epochs"].as_u64().unwrap();
            selected[part] += fit["best_epoch"].as_u64().unwrap();
        }
    }
    let top = &board["leaderboard"][0];
    Ok(
        json!({"archive":study, "epochs":epochs,"selected_epochs":selected,
        "winner":top["number"],"model":top["runs"][0]["content_sha256"],
        "ndcg":1.-top["mean_score"].as_f64().context("missing winner score")?,
        "setup":{"wall_ms":median(&mut setup_wall),
            "peak_bytes":(setup_peak.len()==6).then(||median(&mut setup_peak))},
        "second_session":second.summary(&MODES),
        "from_start":staged.summary(&["uninterrupted","setup + resume"]),
        "including_sunk":sunk.summary(&["setup + restart","setup + resume"])}),
    )
}

pub(in crate::compare) fn verify(dir: &Path) -> Result<Value> {
    let path = dir.join(FILE);
    if dir == Path::new(RESULTS) {
        ensure!(
            digest(&path)? == PUBLISHED,
            "changed published recovery study"
        );
    }
    summarize(document(&path)?, &reference()?)
}

pub fn run(args: Args) -> Result<()> {
    let root = match args.archive {
        Some(dir) => dir,
        None => collect::measure()?,
    };
    let report = verify(&root)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Trial {}, validation NDCG@10 ↑ {:.6} · setup {} epochs, {} remaining",
            report["winner"],
            report["ndcg"].as_f64().unwrap(),
            report["epochs"][0],
            report["epochs"][1]
        );
        for key in ["second_session", "from_start", "including_sunk"] {
            println!(
                "{key} · {} · operation_ms sums the fits actually executed",
                report[key]["modes"]
            );
            print_costs(&report[key]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observed() -> Study {
        serde_json::from_str(include_str!(
            "../../../../benchmarks/results/native-search-recovery.json"
        ))
        .unwrap()
    }

    fn board() -> Value {
        let study = serde_json::from_str(include_str!(
            "../../../../benchmarks/results/native-search-budget.json"
        ))
        .unwrap();
        replay::board(&study, SEARCH)
    }

    #[test]
    fn earlier_work_counts_once_on_each_side_and_peak_is_not_additive() -> Result<()> {
        let mut data = observed();
        let first = &mut data.rounds[1];
        let peak = 64 * 1_048_576;
        first.setup.peak_rss_bytes = Some(peak);
        first.binding_sha256 = first.binding(&data.cli_sha256)?;
        let setup = first.setup.wall_seconds * 1000.;
        let result = summarize(data, &board())?;
        assert_eq!(result["epochs"], json!([30, 58]));
        assert_eq!(result["selected_epochs"], json!([18, 28]));
        let second = &result["second_session"];
        for (name, staged) in [
            ("from_start", [false, true]),
            ("including_sunk", [true, true]),
        ] {
            for (side, include) in staged.into_iter().enumerate() {
                let cost = &result[name];
                let wall = second["wall_ms"]["pairs"][0][side].as_f64().unwrap();
                let rss = &second["peak_bytes"]["pairs"][0][side];
                assert_eq!(
                    cost["wall_ms"]["pairs"][0][side],
                    wall + if include { setup } else { 0. }
                );
                assert_eq!(
                    cost["peak_bytes"]["pairs"][0][side],
                    if include {
                        json!(peak as f64)
                    } else {
                        rss.clone()
                    }
                );
            }
        }
        Ok(())
    }

    #[test]
    fn missing_setup_counter_only_affects_windows_that_include_setup() -> Result<()> {
        let mut data = observed();
        data.rounds[1].setup.peak_rss_bytes = None;
        data.rounds[1].binding_sha256 = data.rounds[1].binding(&data.cli_sha256)?;
        let result = summarize(data, &board())?;
        assert!(result["setup"]["peak_bytes"].is_null());
        assert!(result["second_session"]["peak_bytes"].is_object());
        for scope in ["from_start", "including_sunk"] {
            assert!(result[scope]["peak_mib"].is_null());
            assert!(result[scope]["peak_bytes"].is_null());
            assert!(result[scope]["wall_ms"].is_object());
        }
        Ok(())
    }

    #[test]
    fn reject_false_reuse_even_if_an_observation_is_rehashed() -> Result<()> {
        for change in 0..5 {
            let mut data = observed();
            let row = &mut data.rounds[1];
            match change {
                0 => row.pause["completed_fits"] = 5.into(),
                1 => row.arms.swap(0, 1),
                2 => row.arms[1].board_sha256 = row.arms[0].board_sha256.clone(),
                3 => row.after_sha256 = row.binding_sha256.clone(),
                _ => row.arms[1].fit_seconds[0] = row.setup.wall_seconds,
            }
            row.binding_sha256 = row.binding(&data.cli_sha256)?;
            assert!(
                summarize(data, &board()).is_err(),
                "accepted modification {change}"
            );
        }
        Ok(())
    }

    #[test]
    fn bind_costs_and_prefix_to_the_exact_search_and_models() {
        let mut study = observed();
        let mut original = board();
        original["leaderboard"][0]["runs"][0]["content_sha256"] =
            original["leaderboard"][0]["runs"][1]["content_sha256"].clone();
        assert!(summarize(observed(), &original).is_err());
        study.rounds[2].arms[0].fit_seconds.swap(0, 1);
        assert!(summarize(study, &board()).is_err());
        let mut study = observed();
        study.rounds[0].before = study.rounds[1].before.clone();
        study.rounds[0].after_sha256 = study.rounds[1].after_sha256.clone();
        assert!(summarize(study, &board()).is_err());
    }
}
