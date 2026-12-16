//! Four sampled settings versus all twelve. The measurement records a single
//! copy of each verified trial and binds each invocation to its entire board.
mod collect;
pub(crate) mod extension;
pub(crate) mod recovery;
mod replay;

use super::{atlas, digest, document, trials};
use crate::install::sha256;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const AUDITED: &str = "44c759a586a1344d086badf7515ce97fcc5040db516cc2c6da484557acf8905f";
const PLAN: &str = "40e7bdc2c0f2ae0fda964281dbac13fd358645003e2c7c44c72b7a6f9b57b2c8";
const RECIPE: &str = "d3a25186dcb58be0383ddf00988914a14b827aa365705a55cda0e54840b8c018";
const GRID: &str = "ce69386024164e28b6b96e30b1a300ad21af172e10318145c48dfa18015faeb7";
const ROOT: &str = "examples/restaurants";
const BASE: &str = "examples/restaurants/ranking.yaml";
const FILE: &str = "native-search-budget.json";
const RESULTS: &str = "benchmarks/results";
const MODES: [&str; 2] = ["full", "sample"];
const SEEDS: [u64; 3] = [42, 7, 123];
const SEARCH: [u64; 3] = [2026, 7, 123];
const METRIC: &str = "1 - ndcg_at_10";

#[derive(clap::Args)]
pub struct Args {
    /// Verify the retained decisions, models and costs without training.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include the complete evidence and paired observations.
    #[arg(long, requires = "archive")]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    protocol_sha256: String,
    cli_sha256: String,
    recipe_sha256: String,
    inputs: Value,
    /// Exhaustive reference, in grid order. Each fit includes its validation
    /// curve and model content hash. Times vary by process and live below.
    trials: Vec<Value>,
    processes: Vec<Observation>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    round: usize,
    mode: String,
    #[serde(deserialize_with = "Option::deserialize")]
    search_seed: Option<u64>,
    grid_sha256: String,
    plan_sha256: String,
    process: atlas::Timing,
    /// Whole-search CLI peak and per-fit seconds in leaderboard/seed order.
    memory: Value,
    fit_seconds: Vec<f64>,
    board_sha256: String,
    binding_sha256: String,
}

fn hash(v: &impl Serialize) -> Result<String> {
    sha256(serde_json::to_vec(v)?.as_slice())
}

impl Observation {
    fn binding(&self, cli: &str) -> Result<String> {
        let mut record = serde_json::to_value(self)?;
        record.as_object_mut().unwrap().remove("binding_sha256");
        hash(&(PLAN, RECIPE, cli, record))
    }
}

fn inputs() -> Result<Value> {
    let root = Path::new(ROOT);
    ensure!(
        digest(Path::new("benchmarks/search-budget-protocol.md"))? == PLAN
            && digest(Path::new(BASE))? == RECIPE
            && digest(&root.join("search.yaml"))? == GRID,
        "changed restaurant search protocol or recipe"
    );
    let data = json!({
        "train":{"rows":610,"groups":72,"sha256":digest(&root.join("train.csv"))?},
        "validation":{"rows":238,"groups":28,"sha256":digest(&root.join("validation.csv"))?}
    });
    ensure!(
        data["train"]["sha256"]
            == "cfe5361658b94db05b2c8e711ace4384562420a873d76ec5e758114eaaf42d60"
            && data["validation"]["sha256"]
                == "93ae136f0bebf6e448dcb86e9a7f4443c29a175f524df0d7f4750f9484a418e5",
        "changed restaurant split"
    );
    Ok(data)
}

fn grid(seed: Option<u64>) -> Result<String> {
    let text = include_str!("../../../examples/restaurants/search.yaml");
    Ok(match seed {
        None => text
            .split_once("sample:")
            .context("missing sample")?
            .0
            .to_owned(),
        Some(seed) => text.replace("seed: 2026", &format!("seed: {seed}")),
    })
}

fn schedule() -> impl Iterator<Item = (usize, &'static str, Option<u64>)> {
    trials::schedule(&MODES).map(|(round, mode)| {
        let seed = SEARCH[round.saturating_sub(1) % 3];
        (round, mode, (mode == MODES[1]).then_some(seed))
    })
}

// Reproduce the shuffle on an explicit array, independently of the SDK.
// Only the first four draws are in the timed sample. The remaining draws
// let readers replay larger budgets using the twelve exhaustive trials.
pub(super) fn draw_order(seed: u64) -> [usize; 12] {
    use rand::{
        SeedableRng,
        distr::{Distribution, Uniform},
    };
    let mut ids = std::array::from_fn(|i| i + 1);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    for i in 0..11u32 {
        let j = Uniform::new(i, 12).unwrap().sample(&mut rng);
        ids.swap(i as usize, j as usize);
    }
    ids
}

fn numbers(seed: Option<u64>) -> Vec<usize> {
    let Some(seed) = seed else {
        return (1..=12).collect();
    };
    let mut ids = draw_order(seed)[..4].to_vec();
    ids.sort_unstable();
    ids
}

fn settings(id: usize) -> Value {
    let i = id - 1;
    json!({"number":id,"model":{"width":([8,16][i/6]),"blocks":1},"drop_features":[],
        "training":{"epochs":25,"batch_size":64,"shuffle_batches":16,
        "learning_rate":([0.001,0.003,0.01][(i/2)%3]),"weight_decay":0.01,
        "seed":42,"patience":([2,5][i%2]),"checkpoint_steps":1000,"device":"cpu","threads":1}})
}

fn plan(seed: Option<u64>) -> Value {
    let trials = numbers(seed).into_iter().map(settings).collect::<Vec<_>>();
    let mut v = json!({"metric":METRIC,"seeds":SEEDS,"total_trials":12,
        "fits":3*trials.len(),"trials":trials});
    if let Some(seed) = seed {
        v["sample"] = json!({"trials":4,"seed":seed});
    }
    v
}

fn model(id: usize, seed: u64) -> String {
    format!("trial-{id:03}/seed-{seed}/best.safetensors")
}

pub(super) fn verify(dir: &Path) -> Result<Value> {
    let file = dir.join(FILE);
    if dir == Path::new(RESULTS) {
        ensure!(digest(&file)? == AUDITED, "changed published search study");
    }
    let study: Archive = document(&file)?;
    ensure!(study.inputs == inputs()?, "changed search inputs");
    replay::summarize(study)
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
        for row in report["summaries"].as_array().unwrap() {
            println!(
                "{} · {} fits · {} selected / {} completed epochs · winner {} · mean validation NDCG@10 ↑ {:.6} · gap ↓ {:.6}",
                row["search_seed"]
                    .as_u64()
                    .map_or_else(|| "Full".into(), |s| format!("Sample {s}")),
                row["fits"],
                row["selected_epochs"],
                row["epochs"],
                row["winner"],
                row["ndcg"].as_f64().unwrap(),
                row["gap"].as_f64().unwrap()
            );
        }
        println!("Full → sampled · six measured pairs · operation_ms sums individual fit times");
        trials::costs::print_costs(&report["cost"]);
    }
    Ok(())
}
