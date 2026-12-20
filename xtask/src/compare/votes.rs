//! Use the same expanded rows for both Web rankers. The retail control
//! changes only the item graph, with identical history weights and pool size.
use super::{
    digest, invoke, read_json, save,
    trials::{self, Trial},
};
use crate::replay::timed;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(clap::Args)]
pub struct Args {
    /// Validation run directory from `cargo playbook --peer-votes`.
    #[arg(required_unless_present = "archive", conflicts_with = "archive")]
    playbook: Option<PathBuf>,
    /// Also check the frozen model on a `cargo playbook --peer-votes --test` run.
    #[arg(long, requires = "playbook")]
    test: Option<PathBuf>,
    /// Additional Online Retail catalog, e.g. data/shopping/retail-full.
    #[arg(long, requires = "playbook", value_parser = crate::datasets::input_path())]
    expanded: Option<PathBuf>,
    /// Replay the recorded visitor comparisons and timings offline.
    #[arg(long)]
    archive: bool,
    /// Count matches within the first 1–10 slots of each Web list.
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u8).range(1..=10))]
    slots: u8,
}

const FILE: &str = "native-peer-votes.json";
pub(super) const WEB: &[&str] = &["original", "votes"];
const RETAIL: &[&str] = &["sparse", "votes"];
type Grid = [[u32; 11]; 11];
pub(super) type Ranks = [Grid; 3];
const SOURCE: &str = "examples/msweb";

#[derive(Default)]
pub(super) struct Summary {
    pub visitors: u64,
    pub hits: [u64; 2],
    pub ndcg: [f64; 2],
    pub mrr: [f64; 2],
    pub both: u64,
}

// Rank zero is a miss, even at the widest cutoff. Keep the joint counts:
// two sets of marginal scores alone cannot tell us how many people lost a hit.
pub(super) fn summarize(grids: &[Grid], k: usize) -> Result<Summary> {
    let mut s = Summary::default();
    for grid in grids {
        for (i, row) in grid.iter().enumerate() {
            for (j, &count) in row.iter().enumerate() {
                let n = u64::from(count);
                s.visitors += n;
                if (1..=k).contains(&i) && (1..=k).contains(&j) {
                    s.both += n;
                }
                for (model, rank) in [i, j].into_iter().enumerate() {
                    if (1..=k).contains(&rank) {
                        s.hits[model] += n;
                        s.ndcg[model] += n as f64 / ((rank + 1) as f64).log2();
                        s.mrr[model] += n as f64 / rank as f64;
                    }
                }
            }
        }
    }
    ensure!(s.visitors > 0, "empty visitor cohort");
    for value in s.ndcg.iter_mut().chain(&mut s.mrr) {
        *value /= s.visitors as f64;
    }
    Ok(s)
}

fn show(split: &str, case: &Value, k: u8) -> Result<()> {
    let ranks: Ranks = serde_json::from_value(case["ranks"].clone())?;
    println!("\nWeb · {split} · base → votes · top {k}");
    println!("Areas seen  Visitors   Hits ↑         Gained   Lost   NDCG ↑");
    for (label, group) in [
        ("1", &ranks[..1]),
        ("2–3", &ranks[1..2]),
        ("4+", &ranks[2..]),
        ("All", &ranks[..]),
    ] {
        let s = summarize(group, k.into())?;
        let [a, b] = s.hits;
        println!(
            "{label:<10}  {:>8}   {a:>4} → {b:>4}   {:>6}   {:>4}   {:.5} → {:.5}",
            s.visitors,
            b - s.both,
            a - s.both,
            s.ndcg[0],
            s.ndcg[1]
        );
    }
    Ok(())
}

pub(super) fn archived(dir: &Path) -> Result<(Value, String)> {
    let data = read_json(&dir.join(FILE))?;
    // Digests of the independent CSV replay, including cells off the diagonal.
    for (split, hash) in [
        (
            "validation",
            "294df1ef337255b5ad56ba4cf8164c299d57094db9d813d468aa8d5673a6627d",
        ),
        (
            "test",
            "fa4e68302df943fbe353fdefdd928c451de214413161574e06b92a401e0765a6",
        ),
    ] {
        let bytes = serde_json::to_vec(&data[split]["ranks"])?;
        ensure!(
            crate::install::sha256(&bytes[..])? == hash,
            "changed {split} rank pairs"
        );
    }
    let mut table = String::from(
        "| Workload | Wall ms ↓ | Peak MiB ↓ | Paired Δ ms | Votes faster |\n| --- | ---: | ---: | ---: | ---: |\n",
    );
    for (name, case, modes) in [
        ("Web · validation", &data["validation"], WEB),
        ("Web · test", &data["test"], WEB),
        ("Retail · 128 products", &data["retail"][0], RETAIL),
        ("Retail · 2,877 products", &data["retail"][1], RETAIL),
    ] {
        let runs: Vec<Trial> = serde_json::from_value(case["trials"].clone())?;
        trials::check(&runs, trials::schedule(modes))?;
        let (a, ram_a) = trials::medians(&runs, modes[0]).context("missing baseline")?;
        let (b, ram_b) = trials::medians(&runs, modes[1]).context("missing vote timings")?;
        let (change, faster) = trials::paired_ms(&runs, modes[0], modes[1])?;
        writeln!(
            table,
            "| {name} | {a:.2} → {b:.2} | {ram_a} → {ram_b} | {change:+.2} | {faster}/6 |"
        )?;
    }
    Ok((data, table))
}

// Both methods have to reproduce their own scores and IDs on every call.
fn paired(
    label: &str,
    modes: &'static [&'static str],
    mut run: impl FnMut(usize, &str) -> Result<(Value, Value)>,
) -> Result<Value> {
    let mut outputs = BTreeMap::new();
    let mut trials = Vec::new();
    for (round, mode) in trials::schedule(modes) {
        let (job, result) = run(round, mode)?;
        if round == 0 {
            outputs.insert(mode, result);
        } else {
            ensure!(
                outputs[mode] == result,
                "{label} {mode} changed in round {round}"
            );
            trials.push(Trial::new(round, mode, &job)?);
        }
    }
    for &mode in modes {
        let (ms, ram) = trials::medians(&trials, mode).context("missing timing")?;
        println!("{label} · {mode} · wall {ms:.3} ms · peak {ram} MiB");
    }
    Ok(json!({"outputs":outputs,"trials":trials}))
}

fn retail(bin: &Path, data: &Path) -> Result<Value> {
    let inputs = || -> Result<_> {
        Ok((
            digest(&data.join("catalog.csv"))?,
            digest(&data.join("events.csv"))?,
        ))
    };
    let identity = inputs()?;
    let mut result = paired("Retail", RETAIL, |_, mode| {
        let mut cmd = Command::new(bin);
        cmd.arg("--data")
            .arg(data)
            .args(["--method", mode, "--neighbors", "50", "--item", "82"]);
        let mut job = timed(&cmd, None, 0)?;
        let mut report = job["result"].take();
        ensure!(report["method"] == mode && report["neighbors"] == 50 && report["pool"] == 50);
        for field in [
            "graph_seconds",
            "total_seconds",
            "peak_rss_bytes",
            "peak_rss_mib",
        ] {
            report
                .as_object_mut()
                .context("missing retail report")?
                .remove(field);
        }
        Ok((job, report))
    })?;
    let outputs = &result["outputs"];
    ensure!(
        inputs()? == identity
            && outputs["sparse"]["history"] == outputs["votes"]["history"]
            && outputs["sparse"]["graph"] == outputs["votes"]["graph"],
        "different purchase windows or graph sizes"
    );
    result["catalog_sha256"] = identity.0.into();
    result["events_sha256"] = identity.1.into();
    Ok(result)
}

fn inspect(bin: &Path, model: &Path) -> Result<Value> {
    invoke(Command::new(bin).arg("inspect").arg(model))
}

// Record the identities of all fits instead of machine-local output paths.
fn search(bin: &Path, config: &Path, grid: &Path, dir: &Path) -> Result<Value> {
    let mut cmd = Command::new(bin);
    cmd.arg("tune")
        .arg(config)
        .arg("--grid")
        .arg(grid)
        .arg("--run")
        .arg(dir);
    let mut job = timed(&cmd, None, 0)?;
    let result = job["result"]
        .as_object_mut()
        .context("missing grid results")?;
    result.remove("selected_config");
    result.remove("selected_model");
    for trial in result["leaderboard"]
        .as_array_mut()
        .context("missing trials")?
    {
        let mut inputs = None;
        for fit in trial["runs"].as_array_mut().context("missing fits")? {
            let file = fit
                .as_object_mut()
                .context("missing fit")?
                .remove("model")
                .context("missing model")?;
            let model = inspect(bin, Path::new(file.as_str().context("missing model path")?))?;
            let features = &model["profile"]["schema"]["features"];
            ensure!(inputs.get_or_insert_with(|| features.clone()) == features);
            fit["content_sha256"] = model["content_sha256"].clone();
        }
        trial["features"] = inputs.context("empty trial")?;
    }
    Ok(job)
}

// One hidden area per visitor: the two ranks contain all the information
// needed to recover hit, MRR and NDCG at every cutoff through ten.
fn ranks(split: &str, first: &Path, second: &Path) -> Result<Ranks> {
    let mut counts = [[[0; 11]; 11]; 3];
    let mut a = csv::Reader::from_path(first)?;
    let mut b = csv::Reader::from_path(second)?;
    let mut lists = [a.deserialize(), b.deserialize()];
    let file = Path::new(SOURCE).join(format!("{split}.csv"));
    for row in csv::Reader::from_path(file)?.deserialize() {
        let (key, seen, hidden): (String, String, usize) = row?;
        let seen = seen
            .split_ascii_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        let cohort = match seen.len() {
            1 => 0,
            2..=3 => 1,
            _ => 2,
        };
        let mut pair = [0; 2];
        for (hit, list) in pair.iter_mut().zip(&mut lists) {
            let mut items = Vec::with_capacity(10);
            let mut last = f64::INFINITY;
            for i in 1..=10 {
                let (id, rank, area, score): (String, usize, usize, f64) =
                    list.next().context("missing suggestion")??;
                ensure!(
                    id == key
                        && rank == i
                        && area < 294
                        && !seen.contains(&area)
                        && !items.contains(&area)
                        && score.is_finite()
                        && (score < last || (score == last && items.last() < Some(&area))),
                    "invalid {split} suggestion at {key} rank {i}"
                );
                items.push(area);
                last = score;
                if area == hidden {
                    *hit = rank;
                }
            }
        }
        counts[cohort][pair[0]][pair[1]] += 1;
    }
    ensure!(
        lists.iter_mut().all(|l| l.next().is_none()),
        "extra suggestions"
    );
    Ok(counts)
}

fn web(bin: &Path, out: &Path, root: &Path, split: &str, search: &Value) -> Result<Value> {
    let dir = root.join("msweb");
    let play = dir.join("votes");
    let runtime = read_json(&play.join("runtime.json"))?;
    ensure!(
        runtime["split"] == format!("{split}.csv")
            && runtime["recipe"] == "msweb/votes.yaml"
            && runtime["process_scope"] == "msweb",
        "expected --peer-votes {split} run"
    );
    let board = &search["result"]["leaderboard"];
    let best = inspect(bin, &play.join("best.safetensors"))?;
    ensure!(
        best["content_sha256"] == board[0]["runs"][0]["content_sha256"]
            && board[0]["number"] == 3
            && board[2]["number"] == 1,
        "the validation winner or deployed seed changed"
    );
    for key in ["train", "validation"] {
        ensure!(
            digest(&dir.join(format!("{key}.csv")))? == search["result"]["inputs"][key]["sha256"],
            "playbook and study use different {key} files"
        );
    }
    let input = dir.join(format!("{split}.csv"));
    let hash = digest(&input)?;
    let output = |round, mode: &str| out.join(format!("{split}-{round}-{mode}.csv"));
    let mut case = paired(split, WEB, |round, mode| {
        let number = if mode == "votes" { 3 } else { 1 };
        let model = out.join(format!("search/trial-{number:03}/seed-42/best.safetensors"));
        let csv = output(round, mode);
        let mut cmd = Command::new(bin);
        cmd.arg("recommend")
            .arg(model)
            .arg(&input)
            .args([
                "--threads",
                "1",
                "--batch-size",
                "256",
                "--top-k",
                "10",
                "--item",
                "area",
                "--output",
            ])
            .arg(&csv);
        let job = timed(&cmd, None, 0)?;
        let report = json!({"rows":job["result"]["rows"],"ranked_sha256":digest(&csv)?});
        Ok((job, report))
    })?;
    let new = output(0, "votes");
    ensure!(
        digest(&input)? == hash && digest(&new)? == digest(&play.join("ranked.csv"))?,
        "changed {split} input or playbook export"
    );
    let reports = read_json(&play.join("comparison.json"))?;
    case["sha256"] = hash.into();
    case["runtime"] = runtime;
    case["peer_vote"] = reports["peer_vote"].clone();
    case["ranknet"] = reports["ranknet"].clone();
    case["ranks"] = json!(ranks(split, &output(0, "original"), &new)?);
    Ok(case)
}

pub fn run(args: Args) -> Result<()> {
    if args.archive {
        let (data, table) = archived(Path::new("benchmarks/results"))?;
        for split in ["validation", "test"] {
            show(split, &data[split], args.slots)?;
        }
        println!("\nMedians · baseline → votes · six pairs · Web exports ten per visitor\n{table}");
        return Ok(());
    }
    let playbook = args.playbook.context("missing validation playbook")?;
    let dir = playbook.join("msweb");
    let grid = Path::new(SOURCE).join("vote-grid.yaml");
    ensure!(
        dir.join("votes/shuffles.json").is_file(),
        "pass a validation run from cargo playbook --peer-votes"
    );
    let bin = crate::build("tabrivet", true)?;
    let related = crate::artifact("related", &["--release", "--no-default-features"])?;
    let hashes = [digest(&bin)?, digest(&related)?];
    let out = crate::output_dir("votes.")?;
    println!("Peer vote study: {}", out.display());
    let selection = search(&bin, &dir.join("study.yaml"), &grid, &out.join("search"))?;
    let seeds = out.join("seeds.yaml");
    fs::write(&seeds, "seeds: [42, 7, 123]\n")?;
    let control = search(
        &bin,
        &dir.join("position-control.yaml"),
        &seeds,
        &out.join("control"),
    )?;
    ensure!(
        selection["result"]["inputs"] == control["result"]["inputs"],
        "changed control inputs"
    );
    let validation = web(&bin, &out, &playbook, "validation", &selection)?;
    show("validation", &validation, args.slots)?;
    let test = args
        .test
        .map(|root| web(&bin, &out, &root, "test", &selection))
        .transpose()?;
    if let Some(case) = &test {
        show("test", case, args.slots)?;
    }
    let mut stores = vec![retail(&related, Path::new("examples/retail"))?];
    if let Some(data) = args.expanded {
        stores.push(retail(&related, &data)?);
    }
    ensure!(
        hashes == [digest(&bin)?, digest(&related)?],
        "workers changed"
    );
    let record = json!({
        "cli_sha256":hashes[0], "related_sha256":hashes[1],
        "recipe_sha256":digest(&dir.join("votes.yaml"))?, "grid_sha256":digest(&grid)?,
        "threads":1, "batch_size":256, "selection":selection, "position_control":control,
        "validation":validation, "test":test, "retail":stores,
        "shuffles":read_json(&dir.join("votes/shuffles.json"))?,
    });
    save(&out.join(FILE), &record)?;
    println!(
        "Verified 12 fits and repeated recommendations. Results: {}",
        out.join(FILE).display()
    );
    Ok(())
}
