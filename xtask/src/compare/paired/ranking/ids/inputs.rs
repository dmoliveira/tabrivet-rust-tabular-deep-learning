//! Exact score vectors and file identities come from the audited MAP run.
//! Rebuilding the smaller CSV is only necessary for a fresh comparison.
use super::{
    super::{Case, DATASETS, Method, Plan, RESULTS, digest, document, map},
    Layout, Request,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
};

const COMBINED: [&str; 4] = [
    "f272f8b1a89342477eb6b94c42575d882feb3ec4e16b957dc85fb507967d6910",
    "7c6f1cf959b8bb2f21acf55c32b8342b374a331613383467a8cd8789132e5c41",
    "971488e1197c8185cd74f8d715b4badcaf70e634be9707c1f4752c2f4170d181",
    "c2298c18b0b1f0aec65939c392e6d8580b3dd6d82d376dadb278fcc1901dcc47",
];

struct Original {
    labels: PathBuf,
    scores: PathBuf,
    columns: (&'static str, &'static str),
}

impl Original {
    fn new(case: Case, dir: &Path) -> Self {
        Self {
            labels: dir.join(case.dataset.key()).join("test.csv"),
            scores: case.folder(dir).join("test.csv"),
            columns: case.dataset.columns(),
        }
    }

    fn write(&self, out: &mut impl Write, report: &Value) -> Result<()> {
        ensure!(
            report["input_sha256"] == digest(&self.labels)?
                && report["scores_sha256"] == digest(&self.scores)?,
            "expected original MAP inputs"
        );
        let mut data = csv::Reader::from_path(&self.labels)?;
        let mut scores = csv::Reader::from_path(&self.scores)?;
        let header = data.headers()?;
        let index = |name| header.iter().position(|x| x == name).context("column");
        let (a, b) = (index(self.columns.0)?, index(self.columns.1)?);
        ensure!(scores.headers()?.iter().eq(["score"]));
        let mut row = csv::StringRecord::new();
        let mut score = csv::StringRecord::new();
        while data.read_record(&mut row)? {
            ensure!(scores.read_record(&mut score)?, "missing score");
            writeln!(out, "{},{},{}", &row[a], &row[b], &score[0])?;
        }
        ensure!(!scores.read_record(&mut score)?, "extra scores");
        Ok(())
    }
}

pub(super) struct Workload {
    pub request: Request,
    pub expected: Value,
    original: Option<Original>,
    compact: PathBuf,
}

impl Workload {
    pub fn command(&self, exe: &Path) -> Command {
        let mut cmd = Command::new(exe);
        if self.request.layout == Layout::Sdk {
            cmd.arg(&self.compact).arg(self.request.passes.to_string());
        } else {
            cmd.arg("score-ranking");
            if let Some(f) = &self.original {
                cmd.arg(&f.labels)
                    .args(["--group", f.columns.0, "--target", f.columns.1, "--scores"])
                    .arg(&f.scores);
            } else {
                cmd.arg(&self.compact)
                    .args(["--group", "query", "--target", "grade"]);
            }
        }
        cmd
    }
}

fn singleton_report() -> Value {
    let scores = [1, 3, 5, 10].map(|k| {
        json!({
            "k":k, "returned":32768,"hits":32768,"groups_with_hit":32768,
            "precision":1., "recall":1., "map":1., "hit_rate":1., "mrr":1., "ndcg":1.
        })
    });
    json!({"kind":"ranking", "rows":65536, "groups":65536, "skipped_zero_gain":32768,
        "positive_rows":32768, "ndcg_at_10":1., "mrr_at_10":1., "at_k":scores})
}

pub(super) fn workloads(fresh: Option<(&Path, &Path)>) -> Result<Vec<Workload>> {
    let path = Path::new(RESULTS).join(map::FILE);
    ensure!(digest(&path)? == map::AUDITED, "changed MAP reference");
    let archive: Value = document(&path)?;
    let records = archive["processes"].as_array().context("missing reports")?;
    let mut jobs = Vec::new();
    for (i, data) in DATASETS.into_iter().map(Some).chain([None]).enumerate() {
        let key = data.map_or("singletons", |d| d.key());
        let (root, dir) = fresh.unwrap_or((Path::new(""), Path::new("")));
        let compact = dir.join(format!("{key}.csv"));
        let (original, mut expected) = if let Some(dataset) = data {
            let case = Case {
                dataset,
                method: Method::Uniform,
                seed: 42,
            };
            let identity = json!(case);
            let record = records
                .iter()
                .find(|r| r["case"] == identity && r["split"] == "test")
                .context("missing Uniform test report")?;
            let mut report = record["report"].clone();
            let fields = report.as_object_mut().context("missing CLI metrics")?;
            for field in ["peak_rss_mib", "peak_rss_bytes", "elapsed_seconds"] {
                fields.remove(field).context("missing cost field")?;
            }
            (Some(Original::new(case, root)), report)
        } else {
            (None, singleton_report())
        };
        if fresh.is_some() {
            let mut out = BufWriter::new(File::create_new(&compact)?);
            writeln!(out, "query,grade,score")?;
            if let Some(source) = &original {
                source.write(&mut out, &expected)?;
            } else {
                for n in 0..65536 {
                    writeln!(out, "{n:031},{},0", n % 2)?;
                }
            }
            out.flush()?;
            ensure!(
                digest(&compact)? == COMBINED[i],
                "changed combined {key} input"
            );
        }
        let request = |layout, passes| Request {
            dataset: key.into(),
            layout,
            passes,
        };
        if original.is_some() {
            jobs.push(Workload {
                request: request(Layout::Separate, 1),
                expected: expected.clone(),
                original,
                compact: compact.clone(),
            });
        }
        expected["input_sha256"] = COMBINED[i].into();
        expected["scores_sha256"] = Value::Null;
        jobs.push(Workload {
            request: request(Layout::Combined, 1),
            expected: expected.clone(),
            original: None,
            compact: compact.clone(),
        });
        let passes: usize = [4, 2, 8192, 32][i];
        expected["passes"] = passes.into();
        jobs.push(Workload {
            request: request(Layout::Sdk, passes),
            expected,
            original: None,
            compact,
        });
    }
    Ok(jobs)
}
