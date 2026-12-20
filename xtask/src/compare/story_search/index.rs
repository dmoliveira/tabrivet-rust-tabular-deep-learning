//! Fresh-process cost of reusing a saved title index. The original study
//! supplies the answers; no new export serves as its own reference.
use super::{
    METHODS, RESULTS, Window, atlas, builds, collect, costs, digest, inputs, sha256, trials,
    valid_hash,
};
use crate::{artifact, compare::report::median, output_dir};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::Command,
};

const FILE: &str = "native-story-index.json.gz";
pub(super) const AUDITED: &str = "27c0576d5e8d8a3a25b837634bef8002ee083656944ca2333f11f95424b4ef11";
const PLAN: &str = "a5d96b83ef8df7c32d2f59f73a975d7ab6fedde10092ab43d04aa53cd013e704";
const SHORT: [&str; 2] = [
    "8cf5ea7420d00b604a878fa4e7aede140ac013422e1476b49d8abbd057ceb249",
    "2afcb869466f2074b1e3aa9233250375b3ba9f071bc3facc24ed52947cbff655",
];
const N: usize = 64;
const JOBS: [&str; 3] = ["save", "rebuild", "reopen"];
const FLAGS: [&str; 2] = ["--release", "--no-default-features"];

#[derive(clap::Args)]
pub struct Args {
    /// Folder containing the prepared validation.csv and test.csv.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive", value_parser = crate::datasets::input_path())]
    news: Option<PathBuf>,
    /// Replay the saved observations without titles or index files.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include raw observations, hashes and paired measurements.
    #[arg(long, requires = "archive", conflicts_with = "news")]
    json: bool,
}

fn plan() -> Value {
    json!({"version":1,"protocol_sha256":PLAN,"story_search_sha256":super::AUDITED,
        "archive_sha256":crate::datasets::news::SHA256,"build":FLAGS,"workers":1,
        "splits":["validation","test"],"methods":METHODS,"jobs":JOBS,"rounds":6,
        "text":"title","k1":1.2,"b":0.75,"top_k":10,"max_index_mib":64,
        "first_queries":N,"queries_sha256":SHORT,"primary":["test","bm25","wall_ms"]})
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    plan: Value,
    cli_sha256: String,
    cases: Vec<Case>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    split: String,
    method: String,
    observations: Vec<Observation>,
    sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    round: usize,
    job: String,
    #[serde(deserialize_with = "Option::deserialize")]
    input_index_sha256: Option<String>,
    process: atlas::Timing,
    report: Value,
    output_sha256: String,
}

impl Study {
    fn binding(&self, case: &Case) -> Result<String> {
        let key = (
            &self.plan,
            &self.cli_sha256,
            &case.split,
            &case.method,
            &case.observations,
        );
        sha256(serde_json::to_vec(&key)?.as_slice())
    }
}

fn original() -> Result<super::Study> {
    ensure!(
        digest(Path::new("benchmarks/story-index-protocol.md"))? == PLAN,
        "changed index protocol"
    );
    let study: super::Study = builds::read(Path::new(RESULTS), super::FILE, super::AUDITED)?;
    ensure!(study.build.plan == super::plan() && study.records.len() == 2);
    Ok(study)
}

// Round 7 is a separate correctness check, never a sample for any job.
fn schedule() -> impl Iterator<Item = (usize, &'static str)> {
    trials::schedule(&JOBS).chain([(7, "full")])
}

fn output(round: usize, job: &str) -> String {
    let suffix = if job == "save" { "safetensors" } else { "csv" };
    format!("{job}-{round}.{suffix}")
}

struct Expected {
    short: Value,
    csv: Vec<u8>,
    csv_sha256: String,
    full: Value,
    full_sha256: String,
}

impl Expected {
    fn new(w: &Window, split: usize, arm: usize) -> Result<Self> {
        let (full_sha256, full) = w.export(split + 1, arm)?;
        let lists = &w.answers[arm][..N];
        let mut writer = csv::Writer::from_writer(Vec::new());
        writer.write_record(["query_index", "rank", "index", "score"])?;
        for (q, list) in lists.iter().enumerate() {
            for (rank, &(id, bits)) in list.iter().enumerate() {
                writer.serialize((q, rank + 1, id, f32::from_bits(bits)))?;
            }
        }
        let csv = writer.into_inner()?;
        let mut short = full.clone();
        short["queries"] = json!({"rows":N,"sha256":SHORT[split]});
        short["output_rows"] = json!(lists.iter().map(Vec::len).sum::<usize>());
        short["empty_lists"] = json!(lists.iter().filter(|l| l.is_empty()).count());
        Ok(Self {
            short,
            csv_sha256: sha256(csv.as_slice())?,
            csv,
            full,
            full_sha256,
        })
    }

    fn check(&self, o: &Observation, warm: &Observation) -> Result<()> {
        let job = o.job.as_str();
        ensure!(
            o.input_index_sha256.as_ref()
                == matches!(job, "reopen" | "full").then_some(&warm.output_sha256),
            "wrong warm-up index"
        );
        let source = if job == "full" {
            &self.full
        } else {
            &self.short
        };
        let mut expected = if job == "rebuild" {
            source.clone()
        } else {
            // Metadata order can change the file digest. Reads, unlike later
            // saves, must describe the exact file published by the warm-up.
            let bytes = warm.report["artifact_bytes"]
                .as_u64()
                .context("artifact length")?;
            let content = warm.report["content_sha256"]
                .as_str()
                .context("content digest")?;
            let postings = source["postings"].as_u64().context("postings")?;
            ensure!(
                valid_hash(content) && (postings * 8..=64 << 20).contains(&bytes),
                "invalid saved index identity or size"
            );
            let mut report = json!({"version":1,"catalog":source["catalog"],"text":"title",
                "documents":source["catalog"]["rows"],"method":source["options"]["method"],
                "terms":source["terms"],"postings":source["postings"],"index_bytes":source["index_bytes"],
                "artifact_bytes":bytes,"content_sha256":content});
            if job != "save" {
                report["query_text"] = json!("title");
                report["k"] = json!(10);
                for key in ["queries", "output_rows", "empty_lists"] {
                    report[key] = source[key].clone();
                }
            }
            report
        };
        expected["output"] = json!(output(o.round, job));
        ensure!(
            costs::without_cost(o.report.clone())? == expected,
            "changed {job} settings or outcome"
        );
        ensure!(
            match job {
                "save" => valid_hash(&o.output_sha256),
                "full" => o.output_sha256 == self.full_sha256,
                _ => o.output_sha256 == self.csv_sha256,
            },
            "changed {job} output"
        );
        Ok(())
    }
}

#[derive(Default)]
struct Samples {
    wall: [f64; 6],
    operation: [f64; 6],
    peak: [Option<f64>; 6],
}

impl Samples {
    fn summary(&mut self) -> Value {
        let peak = self
            .peak
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()
            .map(|mut p| median(&mut p));
        json!({"wall_ms":median(&mut self.wall),"operation_ms":median(&mut self.operation),
            "peak_bytes":peak,"peak_mib":peak.map(|v| v/1_048_576.)})
    }
}

impl Case {
    fn verify(&self, expected: &Expected) -> Result<Value> {
        let mut samples = JOBS.map(|_| Samples::default());
        let mut paired = costs::Costs::default();
        let mut order = schedule();
        let warm = self.observations.first().context("missing save")?;
        for o in &self.observations {
            ensure!(
                order.next() == Some((o.round, o.job.as_str())),
                "wrong index process order"
            );
            expected.check(o, warm)?;
            let (seconds, _) = costs::check_cost(&o.process, &o.report)?;
            if matches!(o.round, 1..=6) {
                let arm = JOBS
                    .iter()
                    .position(|&job| job == o.job)
                    .context("unknown job")?;
                let s = &mut samples[arm];
                let i = o.round - 1;
                s.wall[i] = o.process.wall_seconds * 1e3;
                s.operation[i] = seconds * 1e3;
                s.peak[i] = o.process.peak_rss_bytes.map(|v| v as f64);
                if arm > 0 {
                    paired.add(o.round, arm - 1, &o.process, &o.report)?;
                }
            }
        }
        ensure!(order.next().is_none(), "incomplete index schedule");
        let paired = paired.summary(&["rebuild", "reopen"]);
        let saving = -paired["wall_ms"]["paired_delta"]
            .as_f64()
            .context("paired wall time")?;
        let save = samples[0].summary();
        let crossover = if saving > 0. {
            let n = (save["wall_ms"].as_f64().context("save time")? / saving).floor();
            ensure!(n < u64::MAX as f64, "crossover out of range");
            Some(n as u64 + 1)
        } else {
            None
        };
        let s = &expected.short;
        Ok(
            json!({"split":self.split,"method":self.method,"sha256":self.sha256,
            "catalog":s["catalog"],"queries":s["queries"],"terms":s["terms"],"postings":s["postings"],
            "index_bytes":s["index_bytes"],"artifact_bytes":warm.report["artifact_bytes"],
            "content_sha256":warm.report["content_sha256"],"artifact_sha256":warm.output_sha256,
            "csv_sha256":expected.csv_sha256,"output_rows":s["output_rows"],"empty_lists":s["empty_lists"],
            "full":{"queries":expected.full["queries"],"csv_sha256":expected.full_sha256,
                "output_rows":expected.full["output_rows"],"empty_lists":expected.full["empty_lists"]},
            "costs":{"save":save,"rebuild":samples[1].summary(),"reopen":samples[2].summary()},
            "paired":paired,"crossover_requests":crossover,"observations":self.observations}),
        )
    }
}

pub(in crate::compare) fn replay(dir: &Path) -> Result<Value> {
    let prior = inputs()?;
    let original = original()?;
    let study: Study = builds::read(dir, FILE, AUDITED)?;
    ensure!(
        study.plan == plan() && valid_hash(&study.cli_sha256) && study.cases.len() == 4,
        "invalid index study"
    );
    let mut cases = Vec::new();
    for (i, record) in original.records.iter().enumerate() {
        let w = &record.window;
        w.check_source(i + 1, &prior.inputs[&w.split])?;
        for (arm, method) in METHODS.into_iter().enumerate() {
            let case = &study.cases[cases.len()];
            ensure!(
                case.split == w.split
                    && case.method == method
                    && case.sha256 == study.binding(case)?,
                "changed index case order or binding"
            );
            cases.push(case.verify(&Expected::new(w, i, arm)?)?);
        }
    }
    Ok(json!({"plan":study.plan,"cli_sha256":study.cli_sha256,"cases":cases}))
}

fn prepare(
    input: &Path,
    dir: &Path,
    w: &Window,
    source: &super::topics::Input,
    i: usize,
) -> Result<()> {
    fs::create_dir(dir)?;
    w.check_source(i + 1, source)?;
    let stories = collect::partition(&input.join(format!("{}.csv", w.split)), dir, source)?;
    let queries = dir.join("queries.csv");
    ensure!(
        stories == w.stories
            && digest(&dir.join("catalog.csv"))? == w.catalog_sha256
            && digest(&queries)? == w.queries_sha256,
        "changed title split"
    );
    let mut reader = csv::Reader::from_path(queries)?;
    let path = dir.join("short.csv");
    let mut writer = csv::Writer::from_writer(File::create_new(&path)?);
    writer.write_byte_record(reader.byte_headers()?)?;
    for row in reader.byte_records().take(N) {
        writer.write_byte_record(&row?)?;
    }
    writer.flush()?;
    ensure!(digest(&path)? == SHORT[i], "different first 64 queries");
    Ok(())
}

fn measure(cli: &Path, dir: &Path, split: &str, method: &str, expected: &Expected) -> Result<Case> {
    let folder = dir.join(method);
    fs::create_dir(&folder)?;
    let catalog = dir.join("catalog.csv");
    let short = dir.join("short.csv");
    let index = folder.join(output(0, "save"));
    let mut observations: Vec<Observation> = Vec::new();
    for (round, job) in schedule() {
        let name = output(round, job);
        let path = folder.join(&name);
        let mut cmd = Command::new(cli);
        cmd.env("RAYON_NUM_THREADS", "1").arg("text");
        let mut input_index_sha256 = None;
        match job {
            "save" => {
                cmd.arg("index").arg(&catalog);
            }
            "rebuild" => {
                cmd.arg("search").arg(&catalog).arg("--query").arg(&short);
            }
            _ => {
                let warm = observations.first().context("read before save")?;
                let hash = digest(&index)?;
                ensure!(hash == warm.output_sha256, "changed warm-up index");
                input_index_sha256 = Some(hash);
                cmd.arg("query").arg(&index).arg(dir.join(if job == "full" {
                    "queries.csv"
                } else {
                    "short.csv"
                }));
            }
        }
        cmd.args(["--text", "title"]);
        if matches!(job, "save" | "rebuild") {
            cmd.args(["--method", method]);
        }
        if job != "save" {
            cmd.args(["--top-k", "10"]);
        }
        let (mut process, mut report) =
            atlas::worker(cmd.args(["--max-index-mib", "64", "-o"]).arg(&path))?;
        if !cfg!(any(target_os = "linux", target_os = "macos")) {
            process.peak_rss_bytes = None;
        }
        ensure!(
            report["output"] == serde_json::to_value(&path)?,
            "wrong output path"
        );
        report["output"] = json!(name);
        if job == "save" {
            ensure!(
                report["artifact_bytes"] == fs::metadata(&path)?.len(),
                "wrong index length"
            );
        } else if job != "full" {
            ensure!(fs::read(&path)? == expected.csv, "changed 64-query export");
        }
        let o = Observation {
            round,
            job: job.into(),
            input_index_sha256,
            process,
            report,
            output_sha256: digest(&path)?,
        };
        expected.check(&o, observations.first().unwrap_or(&o))?;
        observations.push(o);
    }
    for o in &observations {
        ensure!(
            digest(&folder.join(output(o.round, &o.job)))? == o.output_sha256,
            "changed job output"
        );
    }
    Ok(Case {
        split: split.into(),
        method: method.into(),
        observations,
        sha256: String::new(),
    })
}

fn collect(input: &Path) -> Result<PathBuf> {
    let prior = inputs()?;
    let original = original()?;
    let cli = artifact("tabrivet", &FLAGS)?;
    let mut study = Study {
        plan: plan(),
        cli_sha256: digest(&cli)?,
        cases: Vec::new(),
    };
    let out = output_dir("story-index.")?;
    println!("Saving index comparison in {}", out.display());
    for (i, record) in original.records.iter().enumerate() {
        let w = &record.window;
        let dir = out.join(&w.split);
        prepare(input, &dir, w, &prior.inputs[&w.split], i)?;
        for (arm, method) in METHODS.into_iter().enumerate() {
            println!("{} · {method}", w.split);
            let expected = Expected::new(w, i, arm)?;
            let mut case = measure(&cli, &dir, &w.split, method, &expected)?;
            case.sha256 = study.binding(&case)?;
            case.verify(&expected)?;
            study.cases.push(case);
        }
        ensure!(
            digest(&dir.join("catalog.csv"))? == w.catalog_sha256
                && digest(&dir.join("queries.csv"))? == w.queries_sha256
                && digest(&dir.join("short.csv"))? == SHORT[i],
            "changed input files"
        );
    }
    ensure!(digest(&cli)? == study.cli_sha256, "changed CLI");
    builds::save(&out.join(FILE), &study)?;
    Ok(out)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect(&args.news.context("--news is required")?)?,
    };
    let report = replay(&dir)?;
    if args.json {
        println!("{report:#}");
        return Ok(());
    }
    for case in report["cases"].as_array().context("missing cases")? {
        let crossover = case["crossover_requests"]
            .as_u64()
            .map_or_else(|| "none".to_owned(), |n| n.to_string());
        println!(
            "{} · {} · {} logical bytes · {} disk bytes · first cheaper batch: {crossover}",
            case["split"].as_str().context("split")?,
            case["method"].as_str().context("method")?,
            case["index_bytes"],
            case["artifact_bytes"]
        );
        for job in JOBS {
            let c = &case["costs"][job];
            let peak = c["peak_bytes"].as_f64().map_or_else(
                || "unavailable".to_owned(),
                |v| format!("{v:.0} bytes ({:.3} MiB)", v / 1_048_576.),
            );
            println!(
                "  {job}: {:.3} operation ms ↓ · {:.3} wall ms ↓ · peak RSS ↓ {peak}",
                c["operation_ms"].as_f64().context("operation time")?,
                c["wall_ms"].as_f64().context("wall time")?
            );
        }
        println!("  reopen − rebuild");
        costs::print_costs(&case["paired"]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_inputs_full_export_order_and_missing_peaks_independently_of_binding() -> Result<()> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join(RESULTS);
        let prior: super::super::Study =
            builds::read(&dir, super::super::FILE, super::super::AUDITED)?;
        let expected = Expected::new(&prior.records[0].window, 0, 0)?;
        let mut study: Study = builds::read(&dir, FILE, AUDITED)?;
        let case = &mut study.cases[0];
        case.observations.swap(3, 4);
        assert!(case.verify(&expected).is_err());
        case.observations.swap(3, 4);
        let warm = case.observations[2]
            .input_index_sha256
            .replace("0".repeat(64));
        assert!(case.verify(&expected).is_err());
        case.observations[2].input_index_sha256 = warm;
        let full = case.observations.last_mut().unwrap();
        let hash = std::mem::replace(&mut full.output_sha256, expected.csv_sha256.clone());
        assert!(case.verify(&expected).is_err());
        case.observations.last_mut().unwrap().output_sha256 = hash;
        let bytes = case.observations[3].report["artifact_bytes"].take();
        case.observations[3].report["artifact_bytes"] = json!(bytes.as_u64().unwrap() + 1);
        assert!(case.verify(&expected).is_err());
        case.observations[3].report["artifact_bytes"] = bytes;
        // Equal wall times cannot recover the cost of a save. One missing
        // exit counter only removes the affected medians and comparison.
        case.observations[4].process.peak_rss_bytes = None;
        for o in &mut case.observations {
            o.process.wall_seconds = 1.;
        }
        let report = case.verify(&expected)?;
        assert!(report["crossover_requests"].is_null());
        assert!(report["costs"]["rebuild"]["peak_bytes"].is_null());
        assert!(report["costs"]["reopen"]["peak_bytes"].is_number());
        assert!(report["paired"]["peak_mib"].is_null());
        assert_eq!(report["paired"]["wall_ms"]["wins"], 0);
        Ok(())
    }
}
