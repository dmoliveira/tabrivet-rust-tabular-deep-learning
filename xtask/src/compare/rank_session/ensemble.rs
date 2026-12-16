//! Same three resident rankers on both paths. Reconstruct every mean from
//! the original score columns before accepting either the probe or clocks.
use super::{
    Allocation, Args, Dataset, Plan, Summary, UniformPrefix, Workload, calls::builds, collect,
    digest, report, valid_hash,
};
use crate::{
    artifact,
    compare::paired::{
        SEEDS,
        ranking::{Experiment, Method, validation_prefixes},
    },
    install::sha256,
    output_dir,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const PROTOCOL: &str = "benchmarks/ensemble-session-protocol.md";
const PLAN: &str = "2ae25655af7efb1a601c442e04ceeaaefdc188a0a975b6432f030c22ac8fbd16";
const FILE: &str = "native-ensemble-session.json.gz";
const AUDITED: &str = "c3aa024ff02fda6a24ab88b99ab4226cc00dbd5a61066c2a73a0cd716d68b791";
const FORMATS: [&str; 3] = ["rows", "dense", "csr"];

// The original archive only kept seed 42's complete validation prefix.
// Pin all three native scores as interleaved little-endian f32 values,
// extracted independently from the nine SHA-checked validation exports.
fn triples(dataset: Dataset) -> &'static str {
    match dataset {
        Dataset::Retail => "9ecffeda886cbedd9a54a0dea396b3939c43248a0c9329480d1eafb50d7f9e09",
        Dataset::Msweb => "e74a9e085e3ca4f68797a300bcaada9ee98b131962a3a18e31fed641c6c6c131",
        Dataset::Restaurants => "e5595d33504b513375ed68cdfd5d80ef9ab007cfd69041569464495fa70cc8e8",
    }
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Members {
    method: String,
    seeds: [u64; 3],
    content_sha256: [String; 3],
    scores_sha256: [String; 3],
}

impl Members {
    fn selected(ex: &Experiment) -> Result<Self> {
        let method = match (ex.dataset, ex.selected) {
            (Dataset::Retail, Method::Swap) => "swap",
            (Dataset::Msweb | Dataset::Restaurants, Method::Uniform) => "uniform",
            _ => anyhow::bail!("changed validation selection"),
        };
        let fits = ex.paired(ex.selected)?;
        let [a, b, c] = fits.map(|f| f.content_sha256.clone().context("missing native ranker"));
        ensure!(SEEDS == [42, 7, 123]);
        Ok(Self {
            method: method.into(),
            seeds: SEEDS,
            content_sha256: [a?, b?, c?],
            scores_sha256: fits.map(|f| f.exports["validation"].csv_sha256.clone()),
        })
    }

    fn folders(&self, dir: &Path) -> [PathBuf; 3] {
        self.seeds.map(|s| dir.join(format!("{}-{s}", self.method)))
    }

    fn load_scores(&self, dir: &Path, count: usize) -> Result<Vec<[f32; 3]>> {
        let mut scores = vec![[0.; 3]; count];
        for (i, folder) in self.folders(dir).iter().enumerate() {
            let path = folder.join("validation.csv");
            let mut csv = csv::Reader::from_path(&path)?;
            ensure!(csv.headers()?.iter().eq(["score"]));
            let mut row = csv::StringRecord::new();
            for triple in &mut scores {
                ensure!(csv.read_record(&mut row)?, "short validation export");
                let value = row[0].parse::<f64>()?;
                ensure!(value.is_finite() && value == f64::from(value as f32));
                triple[i] = value as f32;
            }
            ensure!(
                digest(&path)? == self.scores_sha256[i],
                "changed {}",
                path.display()
            );
        }
        Ok(scores)
    }

    fn plan(&self, input: &UniformPrefix, scores: &[[f32; 3]]) -> Result<Plan> {
        let mut hash = Sha256::new();
        for &v in scores.iter().flatten() {
            ensure!(v.is_finite());
            hash.update(v.to_le_bytes());
        }
        ensure!(
            hex::encode(hash.finalize()) == triples(input.dataset),
            "changed validation scores or member order"
        );
        let mut remaining = scores;
        let mut queries = Vec::with_capacity(input.queries.len());
        for query in &input.queries {
            let (rows, rest) = remaining
                .split_at_checked(query.len())
                .context("short prefix")?;
            queries.push(
                rows.iter()
                    .map(|&[a, b, c]| (f64::from(a) + f64::from(b) + f64::from(c)) / 3.)
                    .collect(),
            );
            remaining = rest;
        }
        ensure!(remaining.is_empty(), "extra candidates");
        let content = sha256(self.content_sha256.concat().as_bytes())?;
        Ok(Plan::from_scores(
            input,
            content,
            &queries,
            f64::to_le_bytes,
        ))
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    plan: Plan,
    members: Members,
    model_file_sha256: [String; 3],
}

impl Request {
    fn check_probe(&self, a: &Allocation, format: &str, word: usize) -> Result<()> {
        let p = &self.plan;
        a.check_response(p, format)?;
        // One numeric row, two width-16 rows, two borrowed kernel handles,
        // at most one index per categorical field, and two top-ten arrays.
        let indices = if p.dataset == Dataset::Restaurants {
            8
        } else {
            0
        };
        let scratch = 4 * (p.numeric_width() + 32) + word * (2 + indices);
        ensure!(
            a.buffer_bytes == scratch + 320 || (word == 4 && a.buffer_bytes == scratch + 280),
            "unexpected ensemble session capacity"
        );
        Ok(())
    }

    fn files(dir: &Path, members: &Members, plan: &Plan) -> Result<[String; 3]> {
        collect::check_prefix(dir, plan, plan.dataset.width())?;
        // File metadata may differ on a fresh fit. Each worker separately
        // verifies all three content identities in accumulation order.
        let [a, b, c] = members
            .folders(dir)
            .map(|p| digest(&p.join("best.safetensors")));
        Ok([a?, b?, c?])
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    sha256: String,
    data: Workload,
}

impl Record {
    fn summary(self, build: &Build, req: &Request, format: &'static str) -> Result<Summary> {
        ensure!(
            build.binding(req, &self.data)? == self.sha256,
            "mismatched ensemble observations"
        );
        req.check_probe(&self.data.allocations, format, build.word_bytes)?;
        self.data.summary(&req.plan, format)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Series {
    request: Request,
    scores: Vec<[f32; 3]>,
    records: Vec<Record>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Build {
    protocol_sha256: String,
    worker_sha256: String,
    allocation_worker_sha256: String,
    word_bytes: usize,
}

impl Build {
    // Cover the allocator probe and both complete clocks, including their
    // warm-ups. Equal workloads in different formats cannot trade records.
    fn binding(&self, request: &Request, data: &Workload) -> Result<String> {
        sha256(serde_json::to_vec(&(self, request, data))?.as_slice())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    version: u8,
    build: Build,
    experiments: Vec<Series>,
}

fn measure(root: &Path) -> Result<PathBuf> {
    ensure!(
        digest(Path::new(PROTOCOL))? == PLAN,
        "changed ensemble session protocol"
    );
    let mut experiments = Vec::new();
    for (ex, input) in validation_prefixes()? {
        let dir = root.join(ex.dataset.key());
        let members = Members::selected(&ex)?;
        let scores = members.load_scores(&dir, input.queries.iter().map(Vec::len).sum())?;
        let plan = members.plan(&input, &scores)?;
        let model_file_sha256 = Request::files(&dir, &members, &plan)?;
        experiments.push(Series {
            request: Request {
                plan,
                members,
                model_file_sha256,
            },
            scores,
            records: vec![],
        });
    }
    let flags = ["--release", "--no-default-features"];
    let worker = artifact("rank_calls", &flags)?;
    let counter = artifact("rank_alloc", &flags)?;
    let build = Build {
        protocol_sha256: PLAN.into(),
        worker_sha256: digest(&worker)?,
        allocation_worker_sha256: digest(&counter)?,
        word_bytes: size_of::<usize>(),
    };
    let out = output_dir("ensemble-session.")?;
    println!("Saving measurements to {}", out.display());
    for series in &mut experiments {
        let req = &series.request;
        let dir = root.join(req.plan.dataset.key());
        for format in FORMATS {
            let command = |path: &Path| {
                let mut cmd = Command::new(path);
                cmd.arg(&dir)
                    .args([format, "--ensemble", &req.members.method]);
                cmd
            };
            let data = collect::workload(&req.plan, format, command, &worker, &counter, |a| {
                req.check_probe(a, format, build.word_bytes)
            })?;
            series.records.push(Record {
                sha256: build.binding(req, &data)?,
                data,
            });
        }
        ensure!(
            Request::files(&dir, &req.members, &req.plan)? == req.model_file_sha256,
            "changed model"
        );
    }
    ensure!(
        digest(&worker)? == build.worker_sha256
            && digest(&counter)? == build.allocation_worker_sha256
    );
    builds::save(
        &out.join(FILE),
        &Study {
            version: 1,
            build,
            experiments,
        },
    )?;
    Ok(out)
}

pub(in crate::compare) fn summaries(dir: &Path) -> Result<Vec<Summary>> {
    let study: Study = builds::read(dir, FILE, AUDITED)?;
    let build = &study.build;
    let inputs = validation_prefixes()?;
    ensure!(
        study.version == 1
            && build.protocol_sha256 == PLAN
            && digest(Path::new(PROTOCOL))? == PLAN
            && valid_hash(&build.worker_sha256)
            && valid_hash(&build.allocation_worker_sha256)
            && build.worker_sha256 != build.allocation_worker_sha256
            && matches!(build.word_bytes, 4 | 8)
            && study.experiments.len() == inputs.len(),
        "invalid ensemble session study"
    );
    let mut result = vec![];
    for (series, (ex, input)) in study.experiments.into_iter().zip(inputs) {
        let req = series.request;
        let members = Members::selected(&ex)?;
        ensure!(
            req.members == members
                && req.plan == members.plan(&input, &series.scores)?
                && req.model_file_sha256.iter().all(|hash| valid_hash(hash))
                && series.records.len() == FORMATS.len(),
            "changed ensemble inputs or answers"
        );
        let mut retained = None;
        for (record, format) in series.records.into_iter().zip(FORMATS) {
            let summary = record.summary(build, &req, format)?;
            let bytes = summary.stats.buffers;
            ensure!(retained.replace(bytes).is_none_or(|n| n == bytes));
            result.push(summary);
        }
    }
    Ok(result)
}

pub fn run(args: Args) -> Result<()> {
    let dir = match args.archive {
        Some(dir) => dir,
        None => measure(&args.ranking.context("missing --ranking")?)?,
    };
    report(
        "ensemble-session",
        PLAN,
        "rows",
        &summaries(&dir)?,
        args.json,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compare::rank_session::RESULTS;

    #[test]
    fn reject_moved_clocks_and_invalid_probes_even_after_rebinding() -> Result<()> {
        let dir = Path::new("..").join(RESULTS);
        let mut study: Study = builds::read(&dir, FILE, AUDITED)?;
        let build = &study.build;
        let mut series = study.experiments.remove(0);
        let req = &mut series.request;
        let rows = series.records.remove(0);
        let dense = series.records.remove(0);
        let copy =
            || serde_json::from_slice::<Record>(&serde_json::to_vec(&rows).unwrap()).unwrap();
        copy().summary(build, req, "rows")?;
        req.members.content_sha256.swap(1, 2);
        assert!(copy().summary(build, req, "rows").is_err());
        req.members.content_sha256.swap(1, 2);
        let mut moved = copy();
        moved.data.throughput = dense.data.throughput;
        assert!(moved.summary(build, req, "rows").is_err());
        for edit in 0..6 {
            let mut record = copy();
            let data = &mut record.data;
            match edit {
                0 => data.allocations.session.reallocations = 1,
                1 => data.allocations.buffer_bytes += 8,
                2 => data.allocations.full_sha256 = req.plan.top_sha256.clone(),
                3 => data.throughput.swap(0, 1),
                4 => data.latency[2].timing.bins[0][1] += 1,
                _ => data.format = "dense".into(),
            }
            record.sha256 = build.binding(req, data)?;
            assert!(
                record.summary(build, req, "rows").is_err(),
                "accepted edit {edit}"
            );
        }
        Ok(())
    }

    #[test]
    fn full_precision_breaks_a_tie_across_the_tenth_slot() {
        // A one-unit contribution survives f64 accumulation. Narrowing
        // the means to f32 would put candidate 9 ahead of 10 on a tie.
        let big = 1_u64 << 26;
        let a = big as f64 / 3.;
        let b = (big + 1) as f64 / 3.;
        assert_eq!(a as f32, b as f32);
        let input = UniformPrefix {
            dataset: Dataset::Retail,
            queries: vec![],
            train_sha256: String::new(),
            content_sha256: String::new(),
            validation_sha256: String::new(),
            prefix_sha256: String::new(),
        };
        let mut scores = vec![b; 11];
        scores[9] = a;
        let plan = Plan::from_scores(&input, String::new(), &[scores], f64::to_le_bytes);
        let mut expected = Sha256::new();
        expected.update(10_u32.to_le_bytes());
        for i in (0_u32..9).chain([10]) {
            expected.update(i.to_le_bytes());
            expected.update(b.to_le_bytes());
        }
        assert_eq!(plan.top_sha256, hex::encode(expected.finalize()));
        assert_ne!(plan.top_sha256, plan.full_sha256);
    }
}
