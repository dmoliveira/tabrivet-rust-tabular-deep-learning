//! Cost of constructing identical lexical indexes in two inference builds.
//! Timings come from the ordinary CLI, counts from a separate allocator probe.
mod collect;
#[cfg(test)]
mod tests;

use super::{METHODS, RESULTS, atlas, builds, costs, digest, index, sha256, trials, valid_hash};
use crate::compare::{calls::Events, report::median, trials::SIDES};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const FILE: &str = "native-story-build.json.gz";
const AUDITED: &str = "89c3c73c9a542baa55de7833c638094c5d62ff06023a84e95d21fe7c66215adb";
const PLAN: &str = "6fedd94340d822ac3d85af737eeec98a29a632acf344ec1de3b96699cde96780";
const ISOLATION: &str = "2b0fea4a093d012e741542c11f587d25f94279d9dd9cef3169f81ccaba9a847d";
const PROBE: &str = "3bf731e72a23e20106492c709946fbd8e6c72663833a4f77c948c6b47ed21ffa";
const SPLITS: [&str; 4] = ["validation", "test", "shared", "unique"];
const PROBES: [usize; 4] = [0, 1, 1, 0];
const CONTROL_ROWS: usize = 32768;

#[derive(clap::Args)]
pub struct Args {
    /// Prepared News directory. Fresh schedules require Unix ps and a 64-bit target.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive", value_parser = crate::datasets::input_path())]
    news: Option<PathBuf>,
    /// Directory with the previous tabrivet and story_alloc release executables.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive")]
    previous: Option<PathBuf>,
    /// Replay a complete schedule offline, without titles, binaries or index files.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include observations, exact sizes, allocation events and paired differences.
    #[arg(long, requires = "archive", conflicts_with_all = ["news", "previous"])]
    json: bool,
}

fn plan() -> Value {
    json!({"version":1,"protocol_sha256":PLAN,"guard_sha256":ISOLATION,
        "probe_sha256":PROBE,"story_search_sha256":super::AUDITED,"story_index_sha256":index::AUDITED,
        "splits":SPLITS,"methods":METHODS,"sides":SIDES,"probe_order":PROBES.map(|i|SIDES[i]),
        "rounds":6,"text":"title","k1":1.2,"b":0.75,"max_index_mib":64,"top_k":10,
        "workers":1,"build":["--release","--no-default-features"],"primary":["test","bm25","requests"]})
}

struct Expected {
    split: &'static str,
    method: &'static str,
    index: Value,
    full: Option<Value>,
}

// Derive all news identities, including the complete CSV digests, from the
// verified saved-index study. Controls were pinned with the original builder.
fn expected() -> Result<Vec<Expected>> {
    ensure!(
        digest(Path::new("benchmarks/story-build-protocol.md"))? == PLAN
            && digest(Path::new("benchmarks/story-filter-isolation.md"))? == ISOLATION
            && digest(Path::new("benchmarks/native/story_alloc.rs"))? == PROBE,
        "changed index build protocol or probe"
    );
    let saved = index::replay(Path::new(RESULTS))?;
    let mut cases = Vec::new();
    for split in SPLITS {
        for (i, method) in METHODS.into_iter().enumerate() {
            let (index, full) = if matches!(split, "validation" | "test") {
                let c = &saved["cases"][cases.len()];
                ensure!(c["split"] == split && c["method"] == method);
                let mut info = costs::without_cost(c["observations"][0]["report"].clone())?;
                info.as_object_mut().context("index info")?.remove("output");
                (info, Some(c["full"].clone()))
            } else {
                (control(split, i), None)
            };
            cases.push(Expected {
                split,
                method,
                index,
                full,
            });
        }
    }
    Ok(cases)
}

fn control(split: &str, method: usize) -> Value {
    let (csv, terms, postings, logical, file, contents) = if split == "shared" {
        (
            "f2dae6c48af20b9612d18a4a57324d6ca365ea1b59a3373fb6957417182e6626",
            76,
            196608,
            [1576346, 1575738],
            [1575102, 1574454],
            [
                "4dd26210e11bed11a3baf9c695a4101a05cc0a3f62bb0514037584bed6fbe0c7",
                "e9ec8bae0fac54523c4fa2c4c95cfc580a00bacd72f6ecff1fe9755f3956c81c",
            ],
        )
    } else {
        (
            "581f5e69c0476b661416578f277238a3801f89291762afa5fed0b59007601760",
            49409,
            131072,
            [3446779, 3051507],
            [2162909, 1767589],
            [
                "2bce786bbb581cfee7549c02f9125cac89486793597bc7959887b8d1caf1c86e",
                "f0ae4911e10885a7dcd01b8546649fba7e23b2e8ba871d18ba6cf617d1d30ebe",
            ],
        )
    };
    let settings = [json!("tfidf"), json!({"bm25":{"k1":1.2,"b":0.75}})];
    json!({"version":1,"catalog":{"rows":CONTROL_ROWS,"sha256":csv},"text":"title",
        "documents":CONTROL_ROWS,"method":settings[method],"terms":terms,"postings":postings,
        "index_bytes":logical[method],"artifact_bytes":file[method],"content_sha256":contents[method]})
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    plan: Value,
    workers: builds::Workers<String>,
    cases: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    split: String,
    method: String,
    probes: Vec<Probe>,
    observations: Vec<Observation>,
    exports: Vec<Export>,
    sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    side: String,
    index: Value,
    events: Events,
    artifact_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    round: usize,
    side: String,
    serial: usize,
    process: atlas::Timing,
    report: Value,
    artifact_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Export {
    side: String,
    input_sha256: String,
    csv_sha256: String,
    report: Value,
}

impl Study {
    fn binding(&self, c: &Case) -> Result<String> {
        let key = (
            &self.plan,
            &self.workers,
            &c.split,
            &c.method,
            &c.probes,
            &c.observations,
            &c.exports,
        );
        sha256(serde_json::to_vec(&key)?.as_slice())
    }
}

impl Expected {
    fn check_probe(&self, p: &Probe, side: usize) -> Result<u64> {
        let e = p.events;
        let bytes = self.index["index_bytes"]
            .as_u64()
            .context("logical bytes")?;
        ensure!(
            p.side == SIDES[side]
                && p.index == self.index
                && valid_hash(&p.artifact_sha256)
                && e.allocations > e.frees
                && e.frees > 0
                && e.reallocations > 0
                && e.allocated_bytes
                    .checked_sub(e.freed_bytes)
                    .is_some_and(|n| n >= bytes),
            "invalid allocator probe"
        );
        e.allocations
            .checked_add(e.reallocations)
            .context("request count overflow")
    }

    fn check_save(&self, o: &Observation) -> Result<()> {
        let mut info = self.index.clone();
        info["output"] = json!(format!("build-{}.safetensors", o.serial));
        ensure!(
            costs::without_cost(o.report.clone())? == info && valid_hash(&o.artifact_sha256),
            "changed saved index"
        );
        Ok(())
    }

    fn check_export(&self, export: &Export, warm: &Observation) -> Result<()> {
        let full = self.full.as_ref().context("unexpected queries")?;
        let mut expected = self.index.clone();
        expected["k"] = json!(10);
        expected["query_text"] = json!("title");
        expected["output"] = json!(format!("{}.csv", warm.side));
        for key in ["queries", "output_rows", "empty_lists"] {
            expected[key] = full[key].clone();
        }
        ensure!(
            export.side == warm.side
                && export.input_sha256 == warm.artifact_sha256
                && full["csv_sha256"] == export.csv_sha256
                && export.report == expected,
            "changed full export or warm-up input"
        );
        Ok(())
    }
}

// Each clock has six complete pairs. Never substitute the ratio of medians.
fn clock(metric: &mut Value) -> Result<()> {
    let pairs: [[f64; 2]; 6] = serde_json::from_value(metric["pairs"].clone())?;
    let mut changes = pairs.map(|[a, b]| 100. * (b - a) / a);
    let slower = changes.iter().filter(|&&x| x > 0.).count();
    let change = median(&mut changes);
    ensure!(change.is_finite(), "invalid paired change");
    metric["paired_percent"] = json!(change);
    metric["slower"] = json!(slower);
    metric["regression"] = json!(change > 5. && slower >= 5);
    Ok(())
}

impl Case {
    fn report(&self, expected: &Expected) -> Result<Value> {
        ensure!(
            self.split == expected.split
                && self.method == expected.method
                && self.probes.len() == PROBES.len(),
            "wrong build case or probe count"
        );
        let mut requests = [0; 2];
        for (p, side) in self.probes.iter().zip(PROBES) {
            requests[side] = expected.check_probe(p, side)?;
            ensure!(
                p.events == self.probes[side].events,
                "non-repeatable allocation counts"
            );
        }
        let mut schedule = trials::schedule(&SIDES);
        let mut costs = costs::Costs::default();
        let mut last = None;
        for o in &self.observations {
            ensure!(
                schedule.next() == Some((o.round, o.side.as_str()))
                    && last.is_none_or(|serial| o.serial > serial),
                "invalid build order"
            );
            last = Some(o.serial);
            expected.check_save(o)?;
            costs.add(
                o.round,
                usize::from(o.side == SIDES[1]),
                &o.process,
                &o.report,
            )?;
        }
        ensure!(schedule.next().is_none(), "incomplete build schedule");
        ensure!(
            self.exports.len() == if expected.full.is_some() { 2 } else { 0 },
            "wrong full export count"
        );
        for (export, warm) in self.exports.iter().zip(&self.observations) {
            expected.check_export(export, warm)?;
        }
        let mut cost = costs.summary(&SIDES);
        for key in ["operation_ms", "wall_ms"] {
            clock(&mut cost[key])?;
        }
        let op = &cost["operation_ms"];
        let faster = op["paired_percent"].as_f64().context("operation")? <= -5.
            && op["wins"].as_u64().context("wins")? >= 5;
        let time_ok = op["regression"] == false && cost["wall_ms"]["regression"] == false;
        let peak_ok = cost["peak_bytes"]["paired_delta"]
            .as_f64()
            .is_some_and(|v| v <= 1048576.);
        let [a, b] = requests;
        let primary = self.split == "test" && self.method == "bm25";
        let heap_ok = if primary {
            10 * u128::from(b) <= 9 * u128::from(a)
        } else if self.split == "shared" {
            b <= a
        } else {
            b < a
        };
        Ok(
            json!({"split":self.split,"method":self.method,"sha256":self.sha256,
            "index":expected.index,"full":expected.full,"probes":self.probes,
            "requests":requests,"request_percent":100.*(b as f64-a as f64)/a as f64,
            "costs":cost,"observations":self.observations,"exports":self.exports,
            "primary":primary,"faster":faster,"heap_ok":heap_ok,"time_ok":time_ok,
            "peak_ok":peak_ok,"passed":heap_ok && time_ok && peak_ok}),
        )
    }
}

pub(in crate::compare) fn replay(dir: &Path) -> Result<Value> {
    let expected = expected()?;
    let study: Study = builds::read(dir, FILE, AUDITED)?;
    study.workers.check()?;
    ensure!(
        study.plan == plan() && study.cases.len() == expected.len(),
        "invalid build study"
    );
    let mut cases = Vec::new();
    for (case, reference) in study.cases.iter().zip(&expected) {
        ensure!(case.sha256 == study.binding(case)?, "changed build binding");
        cases.push(case.report(reference)?);
    }
    let adopt = cases.iter().all(|c| c["passed"] == true);
    Ok(json!({"plan":study.plan,"workers":study.workers,"cases":cases,"adopt":adopt}))
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect::run(
            &args.news.context("--news is required")?,
            &args.previous.context("--previous is required")?,
        )?,
    };
    let report = replay(&dir)?;
    if args.json {
        println!("{report:#}");
        return Ok(());
    }
    for c in report["cases"].as_array().context("cases")? {
        println!(
            "{} · {} · heap requests ↓ {} → {} ({:+.2}%) · passed: {}",
            c["split"].as_str().context("split")?,
            c["method"].as_str().context("method")?,
            c["requests"][0],
            c["requests"][1],
            c["request_percent"].as_f64().context("change")?,
            c["passed"]
        );
        costs::print_costs(&c["costs"]);
    }
    println!("Adopt inline first counts: {}", report["adopt"]);
    Ok(())
}
