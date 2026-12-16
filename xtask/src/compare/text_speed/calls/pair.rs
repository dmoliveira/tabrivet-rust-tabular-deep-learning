//! Two outputs from one message. Tie every clock and counter to the same
//! original corpus, model content, probability bits and independent vectors.
use super::{Case, RESULTS, passes, verify::OUTPUT_BITS, workloads};
use crate::{
    artifact,
    compare::{
        calls::{self, Events, Sample, builds},
        digest, invoke,
        trials::metric,
        valid_hash,
    },
    install::sha256,
    output_dir,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const MODES: [&str; 2] = ["separate", "together"];
const REDUCTION: i128 = 10;
const PROTOCOL: &str = "benchmarks/text-pair-protocol.md";
const PLAN: &str = "5ed5384f44070161963b488a17f480917e5abdb8936d2f3012c950849ec37fbd";
const FILE: &str = "native-text-pair.json.gz";
const AUDITED: &str = "65910d82634453b85a24b7b7e4a53d7ef3e03450ca5d63423c17b90663e49a5f";

// Direct f64 projection from the original SafeTensors on sorted, unique
// vocabulary hits. Row-major little-endian f32s, including bias-only rows.
const VECTORS: [&str; 6] = [
    "aa3baf8bb0d2967debf60a751162f421f297bf1a27991ac87abdd296a57459e8",
    "2626356a3923fbe8b2b1f6754b5a33e15f3fcd23fa279e92179029fe66843229",
    "1f593c3ca2b9801f6c7e4fdd73dc441bcf6222b9a46955f2bef5d15ead559ea3",
    "e5a5afeb8a1cafebf0d24c8b7add0aa4bf7133f3f1f174fc2768d389edbec725",
    "3395eba2c3f462d7d1013e14f11da0bf606fd2988c0e7a8f999ec827d3ba420e",
    "2c8caebdd0241330fab9aea253a1e246ef3f585d201c967bde4a643b30cc7f47",
];
// SHA-256 of the 18 concatenated lowercase hex digests from the separate
// CLI audit: predict, embed, combined, in protocol order.
const EXPORTS: &str = "c5cda9f66860bedac4d67f98445e8613fbfc2d87378b3aaf418f167089e39507";

#[derive(clap::Args)]
pub struct PairArgs {
    #[command(flatten)]
    sources: super::Args,
    /// Report the measured pairs, counter results and speed decisions as JSON.
    #[arg(long, requires = "archive", conflicts_with_all = ["sentiment", "topics"])]
    json: bool,
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Request {
    case: Case,
    method: String,
    passes: usize,
    embedding_width: usize,
    bits_sha256: String,
    embedding_bits_sha256: String,
}

struct Plan {
    title: &'static str,
    request: Request,
    buffer_bytes: usize,
}

fn plans() -> Result<Vec<Plan>> {
    ensure!(
        digest(Path::new(PROTOCOL))? == PLAN,
        "changed text-pair protocol"
    );
    let cases = workloads()?;
    let original = super::summaries(Path::new(RESULTS))?;
    ensure!(cases.len() == VECTORS.len() && original.len() == cases.len());
    Ok(cases
        .into_iter()
        .zip(original)
        .enumerate()
        .map(|(i, ((method, case), old))| {
            let width = if method == "logistic" {
                case.labels().len()
            } else {
                32
            };
            Plan {
                title: old.title,
                // Token and hit buffers see exactly the same messages. Only
                // the additional borrowed vector needs new capacity.
                buffer_bytes: old.buffers + width * size_of::<f32>(),
                request: Request {
                    passes: passes(&case),
                    case,
                    method: method.into(),
                    embedding_width: width,
                    bits_sha256: OUTPUT_BITS[i].into(),
                    embedding_bits_sha256: VECTORS[i].into(),
                },
            }
        })
        .collect())
}

impl Request {
    fn output(&self) -> Value {
        let c = &self.case;
        json!({
            "rows": c.rows, "content_sha256": c.content_sha256,
            "labels": c.labels(), "features": c.features,
            "probabilities_sha256": c.probabilities_sha256,
            "bits_sha256": self.bits_sha256, "embedding_width": self.embedding_width,
            "embedding_bits_sha256": self.embedding_bits_sha256,
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    calls: usize,
    buffer_bytes: usize,
    bits_sha256: String,
    embedding_bits_sha256: String,
    events: Events,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Allocation {
    content_sha256: String,
    separate: Probe,
    together: Probe,
}

impl Allocation {
    fn check(&self, plan: &Plan) -> Result<()> {
        let req = &plan.request;
        ensure!(self.content_sha256 == req.case.content_sha256);
        for p in [&self.separate, &self.together] {
            ensure!(
                p.calls == req.case.rows
                    && p.buffer_bytes == plan.buffer_bytes
                    && p.bits_sha256 == req.bits_sha256
                    && p.embedding_bits_sha256 == req.embedding_bits_sha256
                    && p.events == Events::default(),
                "changed warmed answers, heap activity or session capacity"
            );
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Data {
    model_file_sha256: String,
    exports_sha256: [String; 3],
    allocations: Allocation,
    throughput: Vec<Sample>,
    latency: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    sha256: String,
    request: Request,
    data: Data,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Build {
    protocol_sha256: String,
    original_archive_sha256: String,
    worker_sha256: String,
    allocation_worker_sha256: String,
}

impl Build {
    fn binding(&self, req: &Request, data: &Data) -> Result<String> {
        sha256(serde_json::to_vec(&(self, req, data))?.as_slice())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    version: u8,
    build: Build,
    workloads: Vec<Record>,
}

fn collect(plan: &Plan, args: &super::Args, worker: &Path, counter: &Path) -> Result<Data> {
    let req = &plan.request;
    let case = &req.case;
    let (model, input, column) = case.validation_paths(
        &req.method,
        args.sentiment.as_deref().context("missing --sentiment")?,
        args.topics.as_deref().context("missing --topics")?,
    );
    let check = || -> Result<String> {
        ensure!(
            digest(&input)? == case.input_sha256,
            "different validation documents"
        );
        ensure!(
            digest(&model.with_file_name("validation.csv"))? == case.probabilities_sha256,
            "different original validation probabilities"
        );
        digest(&model)
    };
    let model_file_sha256 = check()?;
    let command = |program: &Path| {
        let mut cmd = Command::new(program);
        cmd.arg(&model).arg(&input).arg(column);
        cmd
    };
    let expected = req.output();
    let mut csr = invoke(command(worker).args(["csr-pair", "1"]))?;
    ensure!(
        csr["active"] == case.active_entries
            && csr["csr_sha256"] == case.csr_sha256
            && csr["output"] == expected,
        "changed CSR, probabilities or vectors"
    );
    let exports_sha256 = serde_json::from_value(csr["exports_sha256"].take())?;
    let allocations: Allocation = serde_json::from_value(invoke(command(counter).arg("--pair"))?)?;
    allocations.check(plan)?;
    let [throughput, latency] =
        calls::measure(|_| command(worker), &MODES, MODES, req.passes, &expected)?;
    ensure!(
        check()? == model_file_sha256,
        "model changed during measurement"
    );
    Ok(Data {
        model_file_sha256,
        exports_sha256,
        allocations,
        throughput,
        latency,
    })
}

fn measure(args: &super::Args) -> Result<PathBuf> {
    let plans = plans()?;
    let flags = ["--release", "--no-default-features"];
    let worker = artifact("text_calls", &flags)?;
    let counter = artifact("text_alloc", &flags)?;
    let build = Build {
        protocol_sha256: PLAN.into(),
        original_archive_sha256: super::AUDITED.into(),
        worker_sha256: digest(&worker)?,
        allocation_worker_sha256: digest(&counter)?,
    };
    let out = output_dir("text-pair.")?;
    println!("Saving measurements to {}", out.display());
    let mut workloads = Vec::new();
    for plan in plans {
        println!("{}", plan.title);
        let data = collect(&plan, args, &worker, &counter).with_context(|| plan.title)?;
        workloads.push(Record {
            sha256: build.binding(&plan.request, &data)?,
            request: plan.request,
            data,
        });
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
            workloads,
        },
    )?;
    Ok(out)
}

pub(in crate::compare) struct Summary {
    pub title: &'static str,
    pub primary: bool,
    pub rows: usize,
    pub width: usize,
    pub heap: [Events; 2],
    pub stats: calls::Summary,
}

impl Summary {
    pub fn recommended(&self) -> bool {
        calls::criteria(&self.stats.rounds, REDUCTION).met()
    }

    pub fn metrics(&self) -> Value {
        let mut report = self.stats.report("messages_per_second", REDUCTION);
        let setup = self
            .stats
            .rounds
            .map(|pair| pair.map(|r| r.setup_ns as f64));
        report["setup_ns"] = json!(metric(setup, false));
        report
    }
}

impl Record {
    fn summary(&self, build: &Build, plan: &Plan) -> Result<Summary> {
        let req = &self.request;
        let d = &self.data;
        ensure!(
            *req == plan.request
                && valid_hash(&d.model_file_sha256)
                && d.exports_sha256.iter().all(|s| valid_hash(s))
                && self.sha256 == build.binding(req, d)?,
            "mismatched text-pair request or observations"
        );
        d.allocations.check(plan)?;
        let stats = calls::analyze(
            &d.throughput,
            &d.latency,
            &MODES,
            req.passes * req.case.rows,
            [Some(plan.buffer_bytes); 2],
        )?;
        Ok(Summary {
            title: plan.title,
            primary: req.case.name == "news" && req.method == "relu32",
            rows: req.case.rows,
            width: req.embedding_width,
            heap: [d.allocations.separate.events, d.allocations.together.events],
            stats,
        })
    }
}

pub(in crate::compare) fn summaries(dir: &Path) -> Result<Vec<Summary>> {
    let study: Study = builds::read(dir, FILE, AUDITED)?;
    let b = &study.build;
    let plans = plans()?;
    ensure!(
        study.version == 1
            && b.protocol_sha256 == PLAN
            && b.original_archive_sha256 == super::AUDITED
            && valid_hash(&b.worker_sha256)
            && valid_hash(&b.allocation_worker_sha256)
            && b.worker_sha256 != b.allocation_worker_sha256
            && study.workloads.len() == plans.len(),
        "invalid text-pair study"
    );
    let mut csv = String::new();
    let mut result = Vec::new();
    for (r, plan) in study.workloads.iter().zip(plans) {
        result.push(r.summary(b, &plan).with_context(|| plan.title)?);
        csv.push_str(&r.data.exports_sha256.concat());
    }
    ensure!(
        sha256(csv.as_bytes())? == EXPORTS,
        "changed text CSV exports"
    );
    Ok(result)
}

pub fn run(args: PairArgs) -> Result<()> {
    let dir = match args.sources.archive {
        Some(dir) => dir,
        None => measure(&args.sources)?,
    };
    let rows = summaries(&dir)?;
    if args.json {
        return calls::print_json("text-pair", PLAN, MODES, None, rows.iter().map(|s| json!({
            "name": s.title, "primary": s.primary, "calls_per_probe": s.rows,
            "embedding_width": s.width, "heap": s.heap, "recommend_together": s.recommended(),
            "metrics": s.metrics(),
        })));
    }
    println!("Separate → together · six pairs · time and RAM ↓ · messages/s ↑");
    for s in rows {
        println!(
            "{} · {} messages per process · {} retained bytes · zero warmed heap events · speed criteria met: {}",
            s.title,
            s.stats.calls,
            s.stats.buffers,
            s.recommended()
        );
        s.stats.print(MODES, "message", "messages");
        s.stats.print_resolution();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bind_both_answers_and_recheck_the_probes_even_if_rehashed() -> Result<()> {
        let mut study: Study = builds::read(&Path::new("..").join(RESULTS), FILE, AUDITED)?;
        let build = &study.build;
        let original = study.workloads.remove(0);
        let plan = Plan {
            title: "reviews",
            request: serde_json::from_value(serde_json::to_value(&original.request)?)?,
            buffer_bytes: original.data.allocations.separate.buffer_bytes,
        };
        original.summary(build, &plan)?;
        let copy =
            || -> Result<Record> { Ok(serde_json::from_value(serde_json::to_value(&original)?)?) };
        let mut moved = copy()?;
        moved.data.latency = study.workloads.remove(0).data.latency;
        assert!(moved.summary(build, &plan).is_err());
        for mutation in 0..6 {
            let mut record = copy()?;
            let data = &mut record.data;
            match mutation {
                0 => data.allocations.together.events.frees = 1,
                1 => data.allocations.separate.buffer_bytes += 4,
                2 => data.allocations.together.embedding_bits_sha256 = VECTORS[1].into(),
                3 => record.request.embedding_bits_sha256 = OUTPUT_BITS[0].into(),
                4 => data.throughput[0].timing.setup_ns = None,
                _ => data.latency.swap(2, 3),
            }
            record.sha256 = build.binding(&record.request, data)?;
            assert!(record.summary(build, &plan).is_err(), "mutation {mutation}");
        }
        Ok(())
    }
}
