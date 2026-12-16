//! A published four-trial winner is the starting point for two additional
//! trials. Compare the incremental cost and the cost of the whole workflow.
mod collect;

use super::{AUDITED, Archive, RESULTS, SEEDS, draw_order, hash, replay};
use crate::compare::{
    atlas::Timing,
    digest, document,
    trials::{
        costs::{Costs, print_costs},
        metric,
    },
    valid_hash,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const FILE: &str = "native-search-extension.json";
const PUBLISHED: &str = "3c18ad9fdc854d9a185449b667fd9b4326d4cce8bcd633c6a005e12b3502ad95";
const PROTOCOL: &str = "4371b600d31b66342485da6044e99eb1ca27d6909c8f9def79fab57d100a0b70";
const SEARCH: u64 = 2026;
const OLD: [usize; 4] = [1, 3, 6, 8];
const ALL: [usize; 6] = [1, 3, 4, 6, 8, 10];
const MODES: [&str; 3] = ["setup", "fresh", "extend"];

#[derive(clap::Args)]
pub struct Args {
    /// Replay the measured costs and decisions without training.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Show the per-round evidence and both cost comparisons.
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
    before_sha256: String,
    // Setup then both arms in wall-clock order, including warm-up.
    commands: [Command; 3],
    binding_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Command {
    mode: String,
    process: Timing,
    memory: Value,
    tree: Tree,
    board_sha256: String,
    // Trial number then model seed, including imported times.
    fit_seconds: Vec<f64>,
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Tree {
    files: usize,
    bytes: u64,
    sha256: String,
}

impl Round {
    fn binding(&self, cli: &str) -> Result<String> {
        hash(&json!([
            PROTOCOL,
            AUDITED,
            cli,
            self.round,
            self.before_sha256,
            self.commands
        ]))
    }
}

fn order(i: usize) -> [usize; 3] {
    if i > 0 && i.is_multiple_of(2) {
        [0, 2, 1]
    } else {
        [0, 1, 2]
    }
}

fn numbers(mode: usize) -> &'static [usize] {
    if mode == 0 { &OLD } else { &ALL }
}

fn boards() -> Result<[Value; 3]> {
    ensure!(digest(Path::new("benchmarks/search-extension-protocol.md"))? == PROTOCOL);
    let original = super::verify(Path::new(RESULTS))?;
    reference(&serde_json::from_value(original["archive"].clone())?)
}

fn reference(study: &Archive) -> Result<[Value; 3]> {
    let draw = draw_order(SEARCH);
    for ids in [&OLD[..], &ALL] {
        let mut sample = draw[..ids.len()].to_vec();
        sample.sort_unstable();
        ensure!(ids == sample);
    }
    let small = replay::board(study, Some(SEARCH));
    let fresh = replay::ranked(study, Some(SEARCH), ALL.to_vec());
    let mut extended = fresh.clone();
    for trial in extended["leaderboard"].as_array_mut().unwrap() {
        if OLD.contains(&(trial["number"].as_u64().unwrap() as usize)) {
            for fit in trial["runs"].as_array_mut().unwrap() {
                // A transferred fit has no new log. Its validation curve
                // is checked on the original, physically trained model.
                fit.as_object_mut().unwrap().remove("curve");
                fit["recovery"] = "reused".into();
            }
        }
    }
    Ok([small, fresh, extended])
}

fn summarize(data: Study, expected: &[Value; 3]) -> Result<Value> {
    ensure!(
        data.version == 1
            && data.protocol_sha256 == PROTOCOL
            && data.reference_sha256 == AUDITED
            && valid_hash(&data.cli_sha256)
            && data.rounds.len() == 7,
        "changed extension study"
    );
    let hashes = expected.iter().map(hash).collect::<Result<Vec<_>>>()?;
    let mut next = Costs::default();
    let mut total = Costs::default();
    let mut files = [[0.; 2]; 6];
    let mut both = [[0.; 2]; 6];
    for (i, row) in data.rounds.iter().enumerate() {
        let setup = &row.commands[0];
        ensure!(
            row.round == i
                && row.before_sha256 == setup.tree.sha256
                && row.binding_sha256 == row.binding(&data.cli_sha256)?,
            "changed source or binding in round {i}"
        );
        for (cmd, mode) in row.commands.iter().zip(order(i)) {
            ensure!(
                cmd.mode == MODES[mode]
                    && cmd.board_sha256 == hashes[mode]
                    && cmd.fit_seconds.len() == numbers(mode).len() * SEEDS.len()
                    && cmd.memory.as_object().is_some_and(|m| m.len() == 2)
                    && cmd.tree.files == [100, 148, 100][mode]
                    && (1..1 << 40).contains(&cmd.tree.bytes)
                    && valid_hash(&cmd.tree.sha256),
                "invalid command in round {i}"
            );
            let mut elapsed = 0.;
            let (groups, _) = cmd.fit_seconds.as_chunks::<{ SEEDS.len() }>();
            for (&id, group) in numbers(mode).iter().zip(groups) {
                ensure!(group.iter().all(|&s| s > 0.));
                if mode == 2
                    && let Some(pos) = OLD.iter().position(|&n| n == id)
                {
                    ensure!(
                        *group == setup.fit_seconds.as_chunks::<{ SEEDS.len() }>().0[pos],
                        "changed imported duration"
                    );
                } else {
                    elapsed += group.iter().sum::<f64>();
                }
            }
            let mut report = cmd.memory.clone();
            report["elapsed_seconds"] = elapsed.into();
            let side = usize::from(mode != 1);
            total.add(i, side, &cmd.process, &report)?;
            if mode != 0 {
                next.add(i, side, &cmd.process, &report)?;
                if i > 0 {
                    files[i - 1][side] = cmd.tree.bytes as f64;
                    both[i - 1][side] =
                        (cmd.tree.bytes + if mode == 2 { setup.tree.bytes } else { 0 }) as f64;
                }
            }
        }
    }
    let mut epochs = [[0u64; 2]; 2];
    for trial in expected[1]["leaderboard"].as_array().unwrap() {
        let pos = usize::from(!OLD.contains(&(trial["number"].as_u64().unwrap() as usize)));
        for f in trial["runs"].as_array().unwrap() {
            epochs[pos][0] += f["best_epoch"].as_u64().unwrap();
            epochs[pos][1] += f["completed_epochs"].as_u64().unwrap();
        }
    }
    let mut incremental = next.summary(&["fresh", "extend"]);
    let mut staged = total.summary(&["fresh", "setup + extend"]);
    incremental["output_bytes"] = json!(metric(files, false));
    staged["output_bytes"] = json!(metric(both, false));
    let mut winners = vec![];
    for b in &expected[..2] {
        let top = &b["leaderboard"][0];
        winners.push(
            json!({"trial":top["number"],"model":top["runs"][0]["content_sha256"],
            "ndcg":1.-top["mean_score"].as_f64().context("winner score")?,
            "first_ndcg":top["runs"][0]["metrics"]["ndcg_at_10"]}),
        );
    }
    Ok(
        json!({"archive":data,"epochs":epochs,"winners":winners,"incremental":incremental,"from_start":staged}),
    )
}

pub(in crate::compare) fn verify(dir: &Path) -> Result<Value> {
    let file = dir.join(FILE);
    if dir == Path::new(RESULTS) {
        ensure!(
            digest(&file)? == PUBLISHED,
            "changed published extension study"
        );
    }
    summarize(document(&file)?, &boards()?)
}

pub fn run(args: Args) -> Result<()> {
    let root = match args.archive {
        Some(path) => path,
        None => collect::measure()?,
    };
    let result = verify(&root)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&result)?);
    } else {
        for (i, what) in ["Four trials", "Six trials"].iter().enumerate() {
            let best = &result["winners"][i];
            println!(
                "{what} · winner {} · validation NDCG@10 ↑ {:.6} · {} new epochs",
                best["trial"],
                best["ndcg"].as_f64().unwrap(),
                result["epochs"][i][1]
            );
        }
        for key in ["incremental", "from_start"] {
            println!("{key} · {}", result[key]["modes"]);
            print_costs(&result[key]);
            let output = &result[key]["output_bytes"];
            println!(
                "output bytes ↓ {} → {} · paired Δ {} · {}/6 lower",
                output["previous"], output["current"], output["paired_delta"], output["wins"]
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observed() -> Study {
        serde_json::from_str(include_str!(
            "../../../../benchmarks/results/native-search-extension.json"
        ))
        .unwrap()
    }

    fn expected() -> Result<[Value; 3]> {
        reference(&serde_json::from_str(include_str!(
            "../../../../benchmarks/results/native-search-budget.json"
        ))?)
    }

    #[test]
    fn charge_only_the_new_fits_then_include_the_earlier_folder_once() -> Result<()> {
        let mut data = observed();
        // BA round: the copies are interleaved with new trials in the
        // archived grid order. They must not be charged a second time.
        let round = &mut data.rounds[2];
        let [setup, extend, _] = &mut round.commands;
        let reused = setup.fit_seconds.iter().sum::<f64>();
        let new = extend.fit_seconds.iter().sum::<f64>() - reused;
        let bytes = extend.tree.bytes;
        let both = bytes + setup.tree.bytes;
        setup.process.peak_rss_bytes = None;
        round.binding_sha256 = round.binding(&data.cli_sha256)?;
        let summary = summarize(data, &expected()?)?;
        let next = &summary["incremental"];
        let total = &summary["from_start"];
        assert_eq!(summary["epochs"], json!([[46, 88], [20, 50]]));
        assert!(next["peak_bytes"].is_object());
        assert!(total["peak_bytes"].is_null() && total["peak_mib"].is_null());
        for (cost, amount, fit) in [(next, bytes, new), (total, both, new + reused)] {
            assert_eq!(cost["output_bytes"]["pairs"][1][1], amount as f64);
            let ms = cost["operation_ms"]["pairs"][1][1].as_f64().unwrap();
            assert!((ms - fit * 1e3).abs() < 1e-8);
        }
        Ok(())
    }

    #[test]
    fn reject_changed_source_order_board_or_reused_cost_even_after_rebinding() -> Result<()> {
        let boards = expected()?;
        for change in 0..5 {
            let mut study = observed();
            let row = &mut study.rounds[1];
            match change {
                0 => row.before_sha256 = row.commands[1].tree.sha256.clone(),
                1 => row.commands.swap(1, 2),
                2 => row.commands[2].board_sha256 = row.commands[1].board_sha256.clone(),
                3 => row.commands[2].fit_seconds[14] += 0.01,
                _ => row.commands[2].tree.files = row.commands[1].tree.files,
            }
            row.binding_sha256 = row.binding(&study.cli_sha256)?;
            assert!(summarize(study, &boards).is_err(), "change {change}");
        }
        let mut study = observed();
        study.rounds[0].commands[1].tree.bytes += 1;
        assert!(summarize(study, &boards).is_err());
        Ok(())
    }
}
