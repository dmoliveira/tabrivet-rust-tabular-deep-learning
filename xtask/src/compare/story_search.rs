//! Same-story recommendations. Keep exact scores and story ordinals so an
//! offline replay can reconstruct every ranking metric and every export.
pub(crate) mod build;
mod collect;
pub(crate) mod engines;
pub(crate) mod filter;
pub(crate) mod index;
mod quality;

use super::{atlas, calls::builds, digest, topics, trials, trials::costs, valid_hash};
use crate::{datasets::news, install::sha256};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const FILE: &str = "native-story-search.json.gz";
const RESULTS: &str = "benchmarks/results";
const PLAN: &str = "7e44dcf7821aef15b110ff4bf2dcae2f08ef72c0158b060d6e7e4d72e433703b";
const AUDITED: &str = "31e16968931beea9c01a514ab150281e4e992b437be56eb927798fcd7ef9de65";
const METHODS: [&str; 2] = ["tfidf", "bm25"];

#[derive(clap::Args)]
pub struct Args {
    /// Folder with validation.csv and test.csv from `cargo xtask news --include-test`.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive", value_parser = crate::datasets::input_path())]
    news: Option<PathBuf>,
    /// Rebuild rankings and timings without titles or model files.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Print all cutoffs, paired costs, digests and selected example queries.
    #[arg(long, requires = "archive", conflicts_with = "news")]
    json: bool,
}

fn plan() -> Value {
    json!({"version":1, "protocol_sha256":PLAN, "archive_sha256":news::SHA256,
        "methods":METHODS, "k1":1.2, "b":0.75, "top_k":10, "max_index_mib":64,
        "query_every":5, "text":"title", "selection":"validation_ndcg_at_10",
        "workers":1, "build":["--release","--no-default-features"]})
}

fn is_query(i: usize) -> bool {
    i % 5 == 4
}

// Independent title-only split and full scan of the catalog. For each
// query: list length (u8), then (ID, score bits) as little-endian u32s.
struct Pins {
    catalog: &'static str,
    queries: &'static str,
    counts: [usize; 3],
    answers: [&'static str; 2],
}

const PINS: [Pins; 2] = [
    Pins {
        catalog: "6c59b31fd707e238e063cb226cd56d9a8f5f70da596c6eeee4ba02215435ec8d",
        queries: "ef01a2bee0de78b3481fdf7c65029ae3d9ffb66712b6d1af2e7684c2d9dbdbab",
        counts: [20732, 141126, 506176],
        answers: [
            "cd535f08d8933f6dadf1b8f6b8fafc6758173677cf60f96221943a230733be06",
            "86bb7366d5a999216aeb40441a9139cd974e1cc88ec13b19c352b6c2f6740a0e",
        ],
    },
    Pins {
        catalog: "ed6e351e8dcb25fb3cd0d0765d41b35f87dc650b56543e153aa70184feb44f4b",
        queries: "be6d548afa83a6fec32fcb49dc12f4b1c7917ff38892b059406b0ba9dfc21515",
        counts: [23411, 159916, 605863],
        answers: [
            "3462806f18330f04beb6e8dc48d59b987d8f933d730bc8d27abe75d8c675aeef",
            "aa0aaf57d855715f0ea33ad6c15b4cc60f2d7f3fe355f35fd10c0cced7319d05",
        ],
    },
];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    build: Build,
    records: Vec<Record>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Build {
    plan: Value,
    cli_sha256: String,
    reference_sha256: String,
}

impl Build {
    fn binding(&self, window: &Window) -> Result<String> {
        sha256(serde_json::to_vec(&(self, window))?.as_slice())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    sha256: String,
    window: Window,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    terms: usize,
    term_bytes: usize,
    postings: usize,
    word_bytes: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    round: usize,
    method: String,
    csv_sha256: String,
    process: atlas::Timing,
    report: Value,
}

type Answers = Vec<Vec<(u32, u32)>>;

struct Fingerprint {
    csv_sha256: String,
    answers_sha256: String,
    matches: usize,
}

// The CSV carries ranks, while the binary fingerprint also distinguishes
// empty lists. Validate each list before using any IDs to look up labels.
fn fingerprint<'a>(
    lists: impl Iterator<Item = &'a Vec<(u32, u32)>>,
    catalog: usize,
) -> Result<Fingerprint> {
    let mut csv = csv::Writer::from_writer(Vec::new());
    csv.write_record(["query_index", "rank", "index", "score"])?;
    let mut bytes = Vec::new();
    let mut matches = 0;
    for (q, list) in lists.enumerate() {
        ensure!(list.len() <= 10, "overlong shortlist");
        bytes.push(list.len() as u8);
        matches += list.len();
        for (j, &(id, bits)) in list.iter().enumerate() {
            let score = f32::from_bits(bits);
            ensure!(
                score.is_finite()
                    && score > 0.
                    && (id as usize) < catalog
                    && !list[..j].iter().any(|e| e.0 == id)
                    && (j == 0 || (bits, !id) < (list[j - 1].1, !list[j - 1].0)),
                "invalid result at query {q}, position {j}"
            );
            csv.serialize((q, j + 1, id, score))?;
            bytes.extend_from_slice(&id.to_le_bytes());
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
    }
    Ok(Fingerprint {
        csv_sha256: sha256(csv.into_inner()?.as_slice())?,
        answers_sha256: sha256(bytes.as_slice())?,
        matches,
    })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Window {
    split: String,
    source_sha256: String,
    catalog_sha256: String,
    queries_sha256: String,
    stories: Vec<u16>,
    layout: Layout,
    reference_csv_sha256: String,
    answers: [Answers; 2],
    observations: Vec<Observation>,
}

impl Window {
    fn check_source(&self, i: usize, source: &topics::Input) -> Result<()> {
        let pins = &PINS[i - 1];
        let l = &self.layout;
        ensure!(
            self.split == news::NAMES[i]
                && self.source_sha256 == source.hashes["csv"]
                && self.catalog_sha256 == pins.catalog
                && self.queries_sha256 == pins.queries
                && self.stories.len() == news::KEPT[i]
                && [l.terms, l.term_bytes, l.postings] == pins.counts
                && matches!(l.word_bytes, 4 | 8),
            "changed title split or vocabulary"
        );
        let bytes: Vec<_> = self
            .stories
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        ensure!(
            sha256(bytes.as_slice())? == source.hashes["groups"],
            "different story ordinals"
        );
        Ok(())
    }

    fn export(&self, i: usize, arm: usize) -> Result<(String, Value)> {
        let answers = &self.answers[arm];
        let queries = news::KEPT[i] / 5;
        let catalog = news::KEPT[i] - queries;
        ensure!(answers.len() == queries, "missing search lists");
        let export = fingerprint(answers.iter(), catalog)?;
        ensure!(
            export.answers_sha256 == PINS[i - 1].answers[arm],
            "different ID or score bits"
        );
        let hash = export.csv_sha256;
        ensure!(
            arm != 0 || hash == self.reference_csv_sha256,
            "changed TF-IDF reference"
        );
        let l = &self.layout;
        let index_bytes = l.postings * 8
            + (4 * l.terms + 1) * l.word_bytes
            + l.term_bytes
            + if arm == 0 { l.terms * 8 } else { 0 };
        let method = if arm == 0 {
            json!("tfidf")
        } else {
            json!({"bm25":{"k1":1.2,"b":0.75}})
        };
        Ok((
            hash,
            json!({
                "catalog":{"rows":catalog,"sha256":self.catalog_sha256},
                "queries":{"rows":queries,"sha256":self.queries_sha256},
                "options":{"method":method,"k":10,"max_index_bytes":64 << 20},
                "exclude_self":false,"terms":l.terms,"postings":l.postings,"index_bytes":index_bytes,
                "output_rows":export.matches, "empty_lists":answers.iter().filter(|l|l.is_empty()).count()
            }),
        ))
    }
}

impl Record {
    fn verify(&self, build: &Build, i: usize, source: &topics::Input) -> Result<Value> {
        let w = &self.window;
        ensure!(self.sha256 == build.binding(w)?, "changed study binding");
        w.check_source(i, source)?;
        let expected = [w.export(i, 0)?, w.export(i, 1)?];
        let mut cost = costs::Costs::default();
        let mut schedule = trials::schedule(&METHODS);
        for o in &w.observations {
            ensure!(
                schedule.next() == Some((o.round, o.method.as_str())),
                "wrong process order"
            );
            let arm = usize::from(o.method == "bm25");
            cost.add(o.round, arm, &o.process, &o.report)?;
            ensure!(
                o.csv_sha256 == expected[arm].0
                    && costs::without_cost(o.report.clone())? == expected[arm].1,
                "changed search output or options"
            );
        }
        ensure!(schedule.next().is_none(), "missing timing process");
        let mut report = quality::score(&w.stories, &w.answers)?;
        report["split"] = json!(w.split);
        report["layout"] = json!(w.layout);
        report["costs"] = cost.summary(&METHODS);
        report["observations"] = json!(w.observations);
        report["sha256"] = json!(self.sha256);
        report["source_sha256"] = json!(w.source_sha256);
        for (arm, name) in METHODS.into_iter().enumerate() {
            let point = &mut report["quality"][name];
            point["csv_sha256"] = json!(expected[arm].0);
            point["answers_sha256"] = json!(PINS[i - 1].answers[arm]);
            point["index_bytes"] = expected[arm].1["index_bytes"].clone();
            point["matches"] = expected[arm].1["output_rows"].clone();
            point["empty_lists"] = expected[arm].1["empty_lists"].clone();
        }
        if i == 1 {
            let delta = report["ndcg_at_10_delta"]
                .as_f64()
                .context("no comparison")?;
            report["selected"] = json!(METHODS[usize::from(delta > 0.)]);
        }
        Ok(report)
    }
}

fn inputs() -> Result<topics::Study> {
    ensure!(
        digest(Path::new("benchmarks/story-search-protocol.md"))? == PLAN,
        "changed search plan"
    );
    topics::manifest(Path::new(RESULTS))
}

pub(super) fn replay(dir: &Path) -> Result<Value> {
    let prior = inputs()?;
    let Study { build, records } = builds::read(dir, FILE, AUDITED)?;
    ensure!(
        build.plan == plan()
            && valid_hash(&build.cli_sha256)
            && valid_hash(&build.reference_sha256)
            && build.cli_sha256 != build.reference_sha256
            && records.len() == 2,
        "invalid search study"
    );
    let validation = records[0].verify(&build, 1, &prior.inputs["validation"])?;
    let test = records[1].verify(&build, 2, &prior.inputs["test"])?;
    Ok(json!({"build":build,"selected":validation["selected"], "windows":[validation,test]}))
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect::run(&args.news.context("--news is required")?, &inputs()?)?,
    };
    let report = replay(&dir)?;
    if args.json {
        println!("{report:#}");
        return Ok(());
    }
    println!("TF-IDF → BM25 · validation choice: {}", report["selected"]);
    for w in report["windows"].as_array().context("missing windows")? {
        println!(
            "{} · {} eligible queries · {} skipped · BM25 wins/ties/losses {}",
            w["split"], w["eligible"], w["skipped"], w["bm25_win_tie_loss"]
        );
        for method in METHODS {
            let s = &w["quality"][method];
            println!(
                "  {method}: {} matches · {} index bytes · NDCG@10 ↑ {} · equal story ↑ {}",
                s["matches"], s["index_bytes"], s["at_k"][3]["ndcg"], s["equal_story_ndcg_at_10"]
            );
        }
        costs::print_costs(&w["costs"]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_binding_cannot_hide_wrong_answers_labels_or_rounds() -> Result<()> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join(RESULTS);
        let prior = topics::manifest(&dir)?;
        let Study { build, mut records } = builds::read(&dir, FILE, AUDITED)?;
        let source = &prior.inputs["validation"];
        let r = &mut records[0];
        let reject = |r: &mut Record, message: &str| -> Result<()> {
            r.sha256 = build.binding(&r.window)?;
            let error = r.verify(&build, 1, source).unwrap_err();
            ensure!(error.to_string().contains(message), "{error}");
            Ok(())
        };
        // Choose distinct stories even for runs of identical labels.
        let other = r
            .window
            .stories
            .iter()
            .position(|&g| g != r.window.stories[0])
            .unwrap();
        r.window.stories.swap(0, other);
        reject(r, "ordinals")?;
        r.window.stories.swap(0, other);
        r.window.answers[0][0][0].1 += 1;
        reject(r, "score bits")?;
        r.window.answers[0][0][0].1 -= 1;
        r.window.observations.swap(2, 3);
        reject(r, "process order")?;
        r.window.observations.swap(2, 3);
        r.window.observations[0].report["options"]["k"] = json!(9);
        reject(r, "options")
    }
}
