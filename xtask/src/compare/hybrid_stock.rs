//! Restrict hybrid recommendations after fusion or within both sources.
mod quality;

use super::{
    calls::{self, Sample, builds},
    digest, invoke,
    purchases::{BUDGET, DRAWS, INPUTS, POOL, SEED, WIDTHS},
    read_json, requests,
    trials::metric,
    valid_hash,
};
use crate::{artifact, install::sha256, output_dir};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const RESULTS: &str = "benchmarks/results";
const FILE: &str = "native-hybrid-stock.json.gz";
const AUDITED: &str = "2dc7154f16eca0d16c80753002ce28e2d68c1293a90d58c4c6552538e46d3d9d";
const PLAN: &str = "5814823dcfb153021e2ad0e11659f3e454371dfe077c92add38d522619726e0f";
const ISOLATION: &str = "2b0fea4a093d012e741542c11f587d25f94279d9dd9cef3169f81ccaba9a847d";
const REQUESTS: &str = "79bd27f5d712b4ca86dc0df184cef17e133589b55ca23f1097eff177528582f2";
const AGE: &str = "0b047bf82146bce9a6b60b6fd2ca8097c05b2c622669e21b125d4e4fa5ff69d5";
// Untimed exhaustive exports in window order. These also bind the original
// histories and future labels, which cannot be derived from ranked IDs.
const REFERENCES: [&str; 4] = [
    "c96bb7bce858e7f847ecb4408b3633c276ca4ef7e17f99a746e80285567a71ce",
    "0988ffc759417b5cbeee775d7d5d50906f9a5b1af00887a6f48e2306cab8f97e",
    "89b0e8be88328fd3add8085b9ecba4a2db7b92463e0b567f8dc27cad6537271f",
    "f66c36f54e512b513bfce9fe0e947aa738321f679bed93f4273fa5ce6f0d2278",
];
const FLAGS: [&str; 2] = ["--release", "--no-default-features"];
const MODES: [&str; 2] = ["after", "within"];
const PASSES: usize = 10;
const HOLDOUT: u32 = 304;
const STRIDE: usize = 4;

#[derive(clap::Args)]
pub struct Args {
    /// Prepared 2,877-product directory. Also run the bundled 128 products.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive", value_parser = crate::datasets::input_path())]
    full: Option<PathBuf>,
    /// Replay a saved study without the purchase CSVs or worker.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include raw clocks, paired measurements and output fingerprints.
    #[arg(long, requires = "archive", conflicts_with = "full")]
    json: bool,
    /// On Unix, retry pairs that overlap competing builds.
    #[arg(long, requires = "full", conflicts_with = "archive")]
    guard_builds: bool,
}

struct Sources {
    requests: [requests::Study; 2],
    age: Value,
}

impl Sources {
    fn read(root: &Path) -> Result<Self> {
        let dir = root.join(RESULTS);
        let age = dir.join("native-hybrid-age.json");
        ensure!(
            digest(&root.join("benchmarks/hybrid-stock-protocol.md"))? == PLAN
                && digest(&root.join("benchmarks/story-filter-isolation.md"))? == ISOLATION
                && digest(&dir.join(requests::ARCHIVE))? == REQUESTS
                && digest(&age)? == AGE,
            "changed hybrid stock protocol or source archive"
        );
        Ok(Self {
            requests: requests::archived(&dir)?,
            age: read_json(&age)?,
        })
    }

    fn plan(&self, guarded: bool) -> Value {
        // The pinned requests archive supplies the four original CSV digests.
        let inputs = self.requests.each_ref().map(|r| {
            json!({
                "catalog_sha256":r.catalog_sha256,"events_sha256":r.events_sha256
            })
        });
        let mut plan = json!({
            "version":1,"protocol_sha256":PLAN,"requests_sha256":REQUESTS,
            "hybrid_age_sha256":AGE,"inputs":inputs,"items":WIDTHS,
            "cutoffs":[243,HOLDOUT],"days":61,"cohort":"incoming","stride":STRIDE,
            "content":"count","behavior":"count","exclude_seen":true,"links":10,
            "min_support":1,"max_terms":16384,"budget":BUDGET,"pool":POOL,"constant":60,
            "build":FLAGS,"workers":1,"modes":MODES,"timed_cutoff":HOLDOUT,
            "clocks":["throughput","latency"],"warmups":1,"rounds":6,"passes":PASSES,
            "draws":DRAWS,"seed":SEED,"primary":[HOLDOUT,WIDTHS[1],"ndcg_10"]
        });
        if guarded {
            plan["build_guard_sha256"] = ISOLATION.into();
        }
        plan
    }

    fn check_csv(&self, catalog: usize, dir: &Path) -> Result<()> {
        let r = &self.requests[catalog];
        ensure!(
            digest(&dir.join("catalog.csv"))? == r.catalog_sha256
                && digest(&dir.join("events.csv"))? == r.events_sha256,
            "changed purchase inputs in {}",
            dir.display()
        );
        Ok(())
    }

    fn windows(&self) -> [Window<'_>; 4] {
        // Hybrid-age stores All then Incoming for each catalog. The query
        // matrix digest lives in report; the outer hash covers a trace file.
        std::array::from_fn(|i| {
            let catalog = i % 2;
            let (cutoff, report) = if i < 2 {
                (243, &self.requests[catalog].report)
            } else {
                (HOLDOUT, &self.age["cases"][2 * catalog + 1]["report"])
            };
            Window {
                catalog,
                cutoff,
                report,
                reference_sha256: REFERENCES[i],
            }
        })
    }
}

struct Window<'a> {
    catalog: usize,
    cutoff: u32,
    report: &'a Value,
    reference_sha256: &'static str,
}

type Row = (u64, Vec<u32>, Vec<u32>, Vec<(u32, u32)>, Vec<(u32, u32)>);

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    window_sha256: String,
    queries_sha256: String,
    outputs: [Value; 2],
    rows: Vec<Row>,
}

impl Reference {
    fn check(&self, window: &Window<'_>) -> Result<Summary> {
        let cutoff = window.cutoff;
        let items = WIDTHS[window.catalog];
        let shoppers = self.rows.len();
        let source = window.report;
        let index_bytes: usize = serde_json::from_value(self.outputs[0]["index_bytes"].clone())?;
        ensure!(
            source["window_sha256"] == self.window_sha256
                && source["queries_sha256"] == self.queries_sha256
                && source["labels"]["columns"] == items
                && source["labels"]["rows"] == shoppers
                && (1..=BUDGET).contains(&index_bytes)
                && (cutoff != HOLDOUT || source["index_bytes"] == index_bytes),
            "different purchase window, incoming shoppers or index at {cutoff}/{items}"
        );
        let mut bytes = Vec::new();
        for (side, output) in self.outputs.iter().enumerate() {
            bytes.clear();
            for (_, _, _, after, within) in &self.rows {
                let hits = if side == 0 { after } else { within };
                bytes.push(u8::try_from(hits.len())?);
                for &(id, bits) in hits {
                    bytes.extend_from_slice(&id.to_le_bytes());
                    bytes.extend_from_slice(&bits.to_le_bytes());
                }
            }
            let expected = json!({
                "cutoff":cutoff,"items":items,"shoppers":shoppers,"index_bytes":index_bytes,
                "graph_sha256":source["graph_sha256"],"answers_sha256":sha256(bytes.as_slice())?
            });
            ensure!(
                *output == expected,
                "different {} graph, dimensions or ranked scores at {cutoff}/{items}",
                MODES[side]
            );
        }
        ensure!(
            sha256(serde_json::to_vec(self)?.as_slice())? == window.reference_sha256,
            "different shopper histories, labels or lists at {cutoff}/{items}"
        );
        let quality = quality::score(items, &self.rows)?;
        Ok(Summary {
            cutoff,
            items,
            index_bytes,
            examples: quality::examples(&self.rows, &quality)?,
            quality,
            stats: None,
            buffers: None,
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    plan: Value,
    worker_sha256: String,
    cases: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    reference: Reference,
    throughput: Vec<Sample>,
    latency: Vec<Sample>,
    sha256: String,
}

impl Study {
    fn binding(&self, case: &Case) -> Result<String> {
        let key = (
            &self.plan,
            &self.worker_sha256,
            &case.reference,
            &case.throughput,
            &case.latency,
        );
        sha256(serde_json::to_vec(&key)?.as_slice())
    }
}

pub(in crate::compare) struct Summary {
    pub cutoff: u32,
    pub items: usize,
    pub quality: Value,
    pub examples: Value,
    pub stats: Option<calls::Summary>,
    pub buffers: Option<[usize; 2]>,
    pub index_bytes: usize,
}

impl Summary {
    fn analyze(mut self, case: &Case) -> Result<Self> {
        if self.cutoff != HOLDOUT {
            ensure!(
                case.throughput.is_empty() && case.latency.is_empty(),
                "unexpected validation clocks"
            );
            return Ok(self);
        }
        // The warm-up pair is always After then Within. Check these same
        // capacities across both clocks, including all subsequent pairs.
        let capacity = |side: usize| {
            case.throughput
                .get(side)
                .and_then(|s| s.timing.buffer_bytes)
                .filter(|&n| n >= POOL * 8)
                .context("missing session and output capacity")
        };
        let buffers = [capacity(0)?, capacity(1)?];
        self.stats = Some(calls::analyze(
            &case.throughput,
            &case.latency,
            &MODES,
            case.reference.rows.len() * PASSES,
            buffers.map(Some),
        )?);
        self.buffers = Some(buffers);
        Ok(self)
    }

    pub(super) fn id_bytes(&self) -> usize {
        self.items.div_ceil(STRIDE) * size_of::<u32>()
    }

    pub(super) fn measurements(&self) -> Option<Value> {
        self.stats.as_ref().map(|stats| {
            let mut m = stats.measurements("shoppers_per_second");
            m["peak_bytes"] = json!(stats.rounds.map(|pair| pair.map(|r| r.peak_bytes)));
            m["zero_ticks"] = json!(stats.zero_ticks);
            m["setup_ns"] = json!(metric(
                stats.rounds.map(|p| p.map(|r| r.setup_ns as f64)),
                false
            ));
            m
        })
    }
}

fn checked(dir: &Path) -> Result<(Study, Vec<Summary>)> {
    let sources = Sources::read(Path::new("."))?;
    let study: Study = builds::read(dir, FILE, AUDITED)?;
    let windows = sources.windows();
    ensure!(
        study.plan == sources.plan(study.plan.get("build_guard_sha256").is_some())
            && valid_hash(&study.worker_sha256)
            && study.cases.len() == windows.len(),
        "invalid hybrid stock study"
    );
    let mut rows = Vec::new();
    for (window, case) in windows.iter().zip(&study.cases) {
        ensure!(
            case.sha256 == study.binding(case)?,
            "changed hybrid stock case binding"
        );
        rows.push(case.reference.check(window)?.analyze(case)?);
    }
    Ok((study, rows))
}

pub(in crate::compare) fn summaries(dir: &Path) -> Result<Vec<Summary>> {
    Ok(checked(dir)?.1)
}

fn collect(full: &Path, guard_builds: bool) -> Result<PathBuf> {
    ensure!(
        !guard_builds || cfg!(unix),
        "--guard-builds requires Unix ps"
    );
    let sources = Sources::read(Path::new("."))?;
    let dirs = [Path::new(INPUTS[0]), full];
    for (i, dir) in dirs.iter().enumerate() {
        sources.check_csv(i, dir)?;
    }
    let worker = artifact("hybrid_stock", &FLAGS)?;
    let mut study = Study {
        plan: sources.plan(guard_builds),
        worker_sha256: digest(&worker)?,
        cases: Vec::new(),
    };
    let out = output_dir("hybrid-stock.")?;
    println!("Saving hybrid stock comparison in {}", out.display());
    for window in sources.windows() {
        let dir = dirs[window.catalog];
        let cutoff = window.cutoff;
        let items = WIDTHS[window.catalog];
        println!("Day {cutoff} · {items} products");
        let command = |_: usize| {
            let mut cmd = Command::new(&worker);
            cmd.env("RAYON_NUM_THREADS", "1")
                .arg(dir)
                .arg(cutoff.to_string());
            cmd
        };
        let mut case = Case {
            reference: serde_json::from_value(invoke(command(0).args(["reference", "1"]))?)?,
            throughput: Vec::new(),
            latency: Vec::new(),
            sha256: String::new(),
        };
        let summary = case.reference.check(&window)?;
        if cutoff == HOLDOUT {
            let guard = guard_builds
                .then(|| calls::Guard::new(&out.join(format!("{items}-builds.jsonl"))))
                .transpose()?;
            [case.throughput, case.latency] = calls::measure_by_side(
                command,
                &MODES,
                MODES,
                PASSES,
                case.reference.outputs.each_ref(),
                guard,
            )?;
        }
        summary.analyze(&case)?;
        sources.check_csv(window.catalog, dir)?;
        case.sha256 = study.binding(&case)?;
        study.cases.push(case);
    }
    ensure!(
        digest(&worker)? == study.worker_sha256,
        "changed hybrid stock worker"
    );
    builds::save(&out.join(FILE), &study)?;
    Ok(out)
}

fn report(study: &Study, rows: &[Summary], claim: bool) -> Value {
    let cases: Vec<_> = study.cases.iter().zip(rows).map(|(case, row)| {
        let r = &case.reference;
        json!({
            "cutoff":row.cutoff,"items":row.items,"eligible":row.items.div_ceil(STRIDE),
            "window_sha256":r.window_sha256,"queries_sha256":r.queries_sha256,
            "outputs":r.outputs,"sha256":case.sha256,"quality":row.quality,"examples":row.examples,
            "id_bytes":row.id_bytes(),"buffer_bytes":row.buffers,"measurements":row.measurements(),
            "throughput":case.throughput,"latency":case.latency
        })
    }).collect();
    json!({"plan":study.plan,"worker_sha256":study.worker_sha256,"cases":cases,"quality_claim":claim})
}

fn print(row: &Summary) -> Result<()> {
    let q = &row.quality;
    println!(
        "Day {} · {} of {} available · {} shoppers · {} buyers · {} of {} positives available and unseen",
        row.cutoff,
        row.items.div_ceil(STRIDE),
        row.items,
        q["shoppers"],
        q["buyers"],
        q["available_unseen"],
        q["positives"]
    );
    for (key, name) in [
        ("ndcg_10", "NDCG@10"),
        ("recall_50", "recall@50"),
        ("matched_recall", "equal-length recall (post hoc)"),
    ] {
        let d = &q[key];
        let number = |v: &Value| v.as_f64().context("missing quality metric");
        println!(
            "  After → Within · {name} ↑ {:.6} → {:.6} · Δ {:+.6} (95% [{:+.6}, {:+.6}]) · W/T/L {}/{}/{}",
            number(&q["after"][key])?,
            number(&q["within"][key])?,
            number(&d["delta"])?,
            number(&d["interval"][0])?,
            number(&d["interval"][1])?,
            d["wins"],
            d["ties"],
            d["losses"]
        );
    }
    for mode in MODES {
        let side = &q[mode];
        println!(
            "  {mode}: {} matches · {} empty · {} short · {} distinct products",
            side["matches"], side["empty"], side["short"], side["distinct"]
        );
    }
    if let (Some(stats), Some([after, within])) = (&row.stats, row.buffers) {
        println!(
            "  index {} bytes · IDs {} bytes · caller buffers {after} → {within} bytes",
            row.index_bytes,
            row.id_bytes()
        );
        stats.print(MODES, "shopper", "shoppers");
        stats.print_resolution();
    }
    Ok(())
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect(&args.full.context("--full is required")?, args.guard_builds)?,
    };
    let (study, rows) = checked(&dir)?;
    let primary = rows.last().context("missing full holdout")?;
    let claim = primary.quality["ndcg_10"]["interval"][0]
        .as_f64()
        .context("missing primary NDCG lower bound")?
        > 0.;
    if args.json {
        println!("{}", report(&study, &rows, claim));
    } else {
        for row in &rows {
            print(row)?;
        }
        println!("Positive Within NDCG@10 claim (full holdout): {claim}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_checks_inputs_answers_and_clocks_even_without_the_file_pin() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let sources = Sources::read(&root)?;
        let windows = sources.windows();
        let mut study: Study = builds::read(&root.join(RESULTS), FILE, AUDITED)?;
        let case = &mut study.cases[2];
        let r = &mut case.reference;
        assert!(r.check(&windows[0]).is_err());
        r.outputs.swap(0, 1);
        assert!(r.check(&windows[2]).is_err());
        r.outputs.swap(0, 1);
        let i = r
            .rows
            .iter()
            .position(|row| !row.4.is_empty() && !row.2.is_empty())
            .unwrap();
        r.rows[i].4[0].1 ^= 1;
        assert!(r.check(&windows[2]).is_err());
        r.rows[i].4[0].1 ^= 1;
        let ok = r.check(&windows[2])?;
        case.latency[0].timing.calls -= 1;
        assert!(ok.analyze(case).is_err());
        case.latency[0].timing.calls += 1;
        assert_eq!(study.binding(&study.cases[2])?, study.cases[2].sha256);
        study.cases[2].reference.rows[i].2.clear();
        assert_ne!(study.binding(&study.cases[2])?, study.cases[2].sha256);
        assert!(study.cases[2].reference.check(&windows[2]).is_err());
        Ok(())
    }
}
