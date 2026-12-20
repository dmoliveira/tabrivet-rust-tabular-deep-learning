//! Compare the two ways to restrict a saved BM25 index to available titles.
use super::{
    Answers, RESULTS, Window, builds, collect, digest, inputs, sha256, topics, valid_hash,
};
use crate::{
    artifact,
    compare::{
        calls::{self, Sample},
        invoke,
    },
    output_dir,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const FILE: &str = "native-story-filter.json.gz";
const AUDITED: &str = "132d62411bcefeab072381c2d21af25937c3944b8affe7c3be036cd4846c936b";
const PLAN: &str = "137b9dd9dc92ce5eeb83fca6e380da088233092e7dbaf1c587441f495fa81f31";
const ISOLATION: &str = "2b0fea4a093d012e741542c11f587d25f94279d9dd9cef3169f81ccaba9a847d";
// Computed independently from complete term counts, before the guarded run.
const ANSWERS: [[&str; 2]; 2] = [
    [
        "2e8da119e59744f495c04660b3388487776b9e1bbc6ebc99ed1de3cb64741df8",
        "ff85ff8c8b5ec2aaae320895ae04554212f42b967ffd509e2c92476e7c701c20",
    ],
    [
        "e911b55759bb9a115431d224c2c67977af4fad171baecf42a385d2e2c3c61ff2",
        "8e681da3be825e896515eba4e3c1a323ffbd2573767d1d9249a17b9d1a42fb4d",
    ],
];
const CONTENT: [&str; 2] = [
    "871c945131398ab29371028037d1eebc67a848b35078f5de4eec92da8cb03bfb",
    "03517dec8c032bdcf83e92fa88b7e3af8bf0391acee38420fce722fb915ca945",
];
const STRIDES: [usize; 2] = [256, 16];
const MODES: [&str; 2] = ["exclude", "within"];
const FLAGS: [&str; 2] = ["--release", "--no-default-features"];

#[derive(clap::Args)]
pub struct Args {
    /// Folder containing the prepared validation.csv and test.csv.
    #[arg(long, required_unless_present = "archive", conflicts_with = "archive", value_parser = crate::datasets::input_path())]
    news: Option<PathBuf>,
    /// Replay the saved observations without titles or index files.
    #[arg(long, num_args=0..=1, default_missing_value=RESULTS)]
    archive: Option<PathBuf>,
    /// Include raw clocks, hashes, quality and paired measurements.
    #[arg(long, requires = "archive", conflicts_with = "news")]
    json: bool,
    /// On Unix, check for competing builds outside each timer. Retry affected pairs.
    #[arg(long, requires = "news", conflicts_with = "archive")]
    guard_builds: bool,
}

fn plan(guarded: bool) -> Value {
    let mut spec = json!({"version":1,"protocol_sha256":PLAN,"story_search_sha256":super::AUDITED,
        "archive_sha256":crate::datasets::news::SHA256,"content_sha256":CONTENT,
        "build":FLAGS,"workers":1,"splits":["validation","test"],"strides":STRIDES,
        "modes":MODES,"rounds":6,"passes":1,"clocks":["throughput","latency"],
        "text":"title","query_every":5,"method":"bm25","k1":1.2,"b":0.75,"top_k":10,
        "primary":["test",256,"warm_ns"]});
    if guarded {
        spec["build_guard_sha256"] = ISOLATION.into();
    }
    spec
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
    split: String,
    stride: usize,
    output: Value,
    ids_sha256: [String; 2],
    answers: Answers,
    throughput: Vec<Sample>,
    latency: Vec<Sample>,
    sha256: String,
}

impl Study {
    fn binding(&self, case: &Case) -> Result<String> {
        let key = (
            &self.plan,
            &self.worker_sha256,
            &case.split,
            case.stride,
            &case.output,
            &case.ids_sha256,
            &case.answers,
            &case.throughput,
            &case.latency,
        );
        sha256(serde_json::to_vec(&key)?.as_slice())
    }
}

fn original(prior: &topics::Study) -> Result<super::Study> {
    ensure!(
        digest(Path::new("benchmarks/story-filter-protocol.md"))? == PLAN
            && digest(Path::new("benchmarks/story-filter-isolation.md"))? == ISOLATION,
        "changed filter protocol"
    );
    let study: super::Study = builds::read(Path::new(RESULTS), super::FILE, super::AUDITED)?;
    ensure!(study.build.plan == super::plan() && study.records.len() == CONTENT.len());
    for (i, record) in study.records.iter().enumerate() {
        let window = &record.window;
        window.check_source(i + 1, &prior.inputs[&window.split])?;
    }
    Ok(study)
}

// Derive dimensions and logical index size from the pinned full-catalog
// export, and reconstruct both sorted ID lists independently of the worker.
struct Expected {
    stride: usize,
    documents: usize,
    queries: usize,
    index_bytes: usize,
    content: &'static str,
    answers: &'static str,
    ids_sha256: [String; 2],
    id_bytes: [usize; 2],
}

impl Expected {
    fn new(window: &Window, i: usize, stride: usize) -> Result<Self> {
        let (_, export) = window.export(i + 1, 1)?;
        let queries = window.answers[1].len();
        let documents = window.stories.len() - queries;
        let mut ids = [Vec::new(), Vec::new()];
        for id in 0..documents {
            let side = usize::from(id.is_multiple_of(stride));
            ids[side].extend_from_slice(&u32::try_from(id)?.to_le_bytes());
        }
        Ok(Self {
            stride,
            documents,
            queries,
            index_bytes: serde_json::from_value(export["index_bytes"].clone())?,
            content: CONTENT[i],
            answers: ANSWERS[i][STRIDES
                .iter()
                .position(|&s| s == stride)
                .context("unknown stride")?],
            ids_sha256: [sha256(ids[0].as_slice())?, sha256(ids[1].as_slice())?],
            id_bytes: ids.each_ref().map(Vec::len),
        })
    }

    fn check(&self, window: &Window, case: &Case) -> Result<Value> {
        let stride = self.stride;
        ensure!(
            case.split == window.split
                && case.stride == stride
                && case.ids_sha256 == self.ids_sha256
                && case.answers.len() == self.queries,
            "wrong filter case, ID lists or query count"
        );
        let mut bytes = Vec::new();
        for (q, list) in case.answers.iter().enumerate() {
            ensure!(list.len() <= 10, "overlong answer for query {q}");
            bytes.push(list.len() as u8);
            for (j, &(id, bits)) in list.iter().enumerate() {
                let score = f32::from_bits(bits);
                ensure!(
                    (id as usize) < self.documents
                        && (id as usize).is_multiple_of(stride)
                        && score.is_finite()
                        && score > 0.
                        && !list[..j].iter().any(|hit| hit.0 == id)
                        && (j == 0 || (bits, !id) < (list[j - 1].1, !list[j - 1].0)),
                    "invalid filtered result at query {q}, position {j}"
                );
                bytes.extend_from_slice(&id.to_le_bytes());
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        ensure!(
            sha256(bytes.as_slice())? == self.answers,
            "different eligible IDs or score bits"
        );
        let output = json!({
            "catalog_sha256":window.catalog_sha256,"queries_sha256":window.queries_sha256,
            "content_sha256":self.content,"index_bytes":self.index_bytes,
            "documents":self.documents,"queries":self.queries,"stride":stride,
            "eligible":self.documents.div_ceil(stride),"matches":(bytes.len()-self.queries)/8,
            "answers_sha256":self.answers
        });
        ensure!(case.output == output, "changed filtered answers or index");
        super::quality::filtered(&window.stories, &window.answers[1], &case.answers, stride)
    }
}

impl Case {
    fn analyze(&self) -> Result<([usize; 2], calls::Summary)> {
        // Round zero always starts with Exclude then Within. Require each
        // session to keep its own capacity across both complete schedules.
        let capacity = |side: usize| {
            self.throughput
                .get(side)
                .and_then(|s| s.timing.buffer_bytes)
                .filter(|&n| n > 0)
                .context("missing session buffer capacity")
        };
        let buffers = [capacity(0)?, capacity(1)?];
        let summary = calls::analyze(
            &self.throughput,
            &self.latency,
            &MODES,
            self.answers.len(),
            buffers.map(Some),
        )?;
        Ok((buffers, summary))
    }
}

pub(in crate::compare) struct Row {
    pub quality: Value,
    pub stats: calls::Summary,
    pub buffers: [usize; 2],
    pub id_bytes: [usize; 2],
    pub documents: usize,
    pub stride: usize,
    pub index_bytes: usize,
    pub primary: bool,
}

impl Row {
    pub fn recommended(&self) -> bool {
        calls::criteria(&self.stats.rounds, 10).met()
    }
}

fn checked(dir: &Path) -> Result<(Study, Vec<Row>)> {
    let original = original(&inputs()?)?;
    let study: Study = builds::read(dir, FILE, AUDITED)?;
    ensure!(
        study.plan == plan(study.plan.get("build_guard_sha256").is_some())
            && valid_hash(&study.worker_sha256)
            && study.cases.len() == original.records.len() * STRIDES.len(),
        "invalid story filter study"
    );
    let mut rows = Vec::new();
    for (i, record) in original.records.iter().enumerate() {
        let window = &record.window;
        for stride in STRIDES {
            let case = &study.cases[rows.len()];
            ensure!(
                case.sha256 == study.binding(case)?,
                "changed filter case binding"
            );
            let expected = Expected::new(window, i, stride)?;
            let quality = expected.check(window, case)?;
            let (buffers, stats) = case.analyze()?;
            rows.push(Row {
                quality,
                stats,
                buffers,
                id_bytes: expected.id_bytes,
                documents: expected.documents,
                stride,
                index_bytes: expected.index_bytes,
                primary: case.split == "test" && stride == 256,
            });
        }
    }
    Ok((study, rows))
}

pub(in crate::compare) fn summaries(dir: &Path) -> Result<Vec<Row>> {
    Ok(checked(dir)?.1)
}

fn replay(dir: &Path) -> Result<Value> {
    let (study, rows) = checked(dir)?;
    let cases: Vec<_> = study.cases.iter().zip(rows).map(|(case, row)| {
        json!({
            "split":case.split,"stride":case.stride,"output":case.output,"quality":row.quality,
            "measurements":row.stats.report("queries_per_second",10),"recommended":row.recommended(),
            "buffer_bytes":row.buffers,"id_bytes":row.id_bytes,"ids_sha256":case.ids_sha256,
            "sha256":case.sha256,"throughput":case.throughput,"latency":case.latency
        })
    }).collect();
    Ok(json!({"plan":study.plan,"worker_sha256":study.worker_sha256,"cases":cases}))
}

fn measure(
    worker: &Path,
    dir: &Path,
    window: &Window,
    expected: &Expected,
    guard_builds: bool,
) -> Result<Case> {
    let stride = expected.stride;
    let index = dir.join(format!("{stride}.safetensors"));
    let answers = dir.join(format!("{stride}.csv"));
    let command = |_: usize| {
        let mut cmd = Command::new(worker);
        cmd.env("RAYON_NUM_THREADS", "1")
            .arg(&index)
            .arg(dir.join("queries.csv"))
            .arg(stride.to_string());
        cmd
    };
    let output = invoke(
        command(0)
            .args(["reference", "1"])
            .arg("--catalog")
            .arg(dir.join("catalog.csv"))
            .arg("--answers")
            .arg(&answers),
    )?;
    let mut case = Case {
        split: window.split.clone(),
        stride,
        output,
        ids_sha256: expected.ids_sha256.clone(),
        answers: collect::read(&answers, expected.queries)?,
        throughput: Vec::new(),
        latency: Vec::new(),
        sha256: String::new(),
    };
    expected.check(window, &case)?;
    let index_sha256 = digest(&index)?;
    let outputs = case.ids_sha256.each_ref().map(|hash| {
        let mut out = case.output.clone();
        out["ids_sha256"] = json!(hash);
        out
    });
    let guard = guard_builds
        .then(|| calls::Guard::new(&dir.join(format!("{stride}-builds.jsonl"))))
        .transpose()?;
    [case.throughput, case.latency] =
        calls::measure_by_side(command, &MODES, MODES, 1, outputs.each_ref(), guard)?;
    ensure!(digest(&index)? == index_sha256, "changed saved index");
    case.analyze()?;
    Ok(case)
}

fn collect(input: &Path, guard_builds: bool) -> Result<PathBuf> {
    ensure!(
        !guard_builds || cfg!(unix),
        "--guard-builds requires Unix ps"
    );
    let prior = inputs()?;
    let original = original(&prior)?;
    let worker = artifact("story_filters", &FLAGS)?;
    let mut study = Study {
        plan: plan(guard_builds),
        worker_sha256: digest(&worker)?,
        cases: Vec::new(),
    };
    let out = output_dir("story-filter.")?;
    println!("Saving story filter comparison in {}", out.display());
    for (i, record) in original.records.iter().enumerate() {
        let window = &record.window;
        let split = &window.split;
        let dir = out.join(split);
        fs::create_dir(&dir)?;
        let stories = collect::partition(
            &input.join(format!("{split}.csv")),
            &dir,
            &prior.inputs[split],
        )?;
        ensure!(stories == window.stories, "different story ordinals");
        let check_files = || -> Result<()> {
            ensure!(
                digest(&dir.join("catalog.csv"))? == window.catalog_sha256
                    && digest(&dir.join("queries.csv"))? == window.queries_sha256,
                "changed title split"
            );
            Ok(())
        };
        check_files()?;
        for stride in STRIDES {
            println!("{split} · {stride}");
            let expected = Expected::new(window, i, stride)?;
            let mut case = measure(&worker, &dir, window, &expected, guard_builds)?;
            case.sha256 = study.binding(&case)?;
            study.cases.push(case);
            check_files()?;
        }
    }
    ensure!(
        digest(&worker)? == study.worker_sha256,
        "changed filter worker"
    );
    builds::save(&out.join(FILE), &study)?;
    Ok(out)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => collect(&args.news.context("--news is required")?, args.guard_builds)?,
    };
    if args.json {
        println!("{:#}", replay(&dir)?);
    } else {
        let (study, rows) = checked(&dir)?;
        for (case, row) in study.cases.iter().zip(rows) {
            let q = &row.quality;
            println!(
                "{} · {} of {} available · stride {} · recommend Within: {}",
                case.split,
                case.output["eligible"],
                row.documents,
                case.stride,
                row.recommended()
            );
            println!(
                "  shortcut → exact · NDCG@10 ↑ {:.6} → {:.6} ({} eligible, {} skipped) · empty lists ↓ {} → {}",
                q["shortcut"]["at_10"]["ndcg"]
                    .as_f64()
                    .context("shortcut NDCG")?,
                q["exact"]["at_10"]["ndcg"].as_f64().context("exact NDCG")?,
                q["eligible_queries"],
                q["skipped_queries"],
                q["shortcut"]["empty_lists"],
                q["exact"]["empty_lists"]
            );
            println!(
                "  exclude → within · ID bytes {} → {} · session bytes {} → {}",
                row.id_bytes[0], row.id_bytes[1], row.buffers[0], row.buffers[1]
            );
            row.stats.print(MODES, "query", "queries");
            row.stats.print_resolution();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_eligibility_score_bits_and_clocks_separately_from_the_archive_pin() -> Result<()> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join(RESULTS);
        let prior: super::super::Study =
            builds::read(&dir, super::super::FILE, super::super::AUDITED)?;
        let window = &prior.records[0].window;
        let mut study: Study = builds::read(&dir, FILE, AUDITED)?;
        let case = &mut study.cases[0];
        let expected = Expected::new(window, 0, STRIDES[0])?;
        expected.check(window, case)?;
        case.ids_sha256.swap(0, 1);
        assert!(expected.check(window, case).is_err());
        case.ids_sha256.swap(0, 1);
        let q = case
            .answers
            .iter()
            .position(|hits| hits.len() >= 2)
            .unwrap();
        let original = case.answers[q][0];
        for invalid in [
            (original.0 + 1, original.1),
            case.answers[q][1],
            (original.0, original.1 + 1),
            (original.0, f32::NAN.to_bits()),
        ] {
            case.answers[q][0] = invalid;
            assert!(expected.check(window, case).is_err());
        }
        case.answers[q][0] = original;
        case.throughput.swap(2, 3);
        assert!(case.analyze().is_err());
        case.throughput.swap(2, 3);
        let capacity = case.latency[1].timing.buffer_bytes.take();
        assert!(case.analyze().is_err());
        case.latency[1].timing.buffer_bytes = capacity;
        case.latency[3].timing.bins[0][1] += 1;
        assert!(case.analyze().is_err());
        case.latency[3].timing.bins[0][1] -= 1;
        let mut sample = serde_json::to_value(&case.throughput[3])?;
        sample["trial"]["peak_at_exit_bytes"] = Value::Null;
        case.throughput[3] = serde_json::from_value(sample)?;
        let (_, summary) = case.analyze()?;
        assert!(!calls::criteria(&summary.rounds, 10).met());
        assert!(summary.measurements("queries_per_second")["peak_mib"].is_null());
        assert_ne!(study.binding(&study.cases[0])?, study.cases[0].sha256);
        Ok(())
    }
}
