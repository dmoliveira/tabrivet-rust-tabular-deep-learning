//! Each process cycles through a fixed matrix, one encoded row at a time.
//! The complete prediction replay (including class IDs) is outside the clock.
use super::{
    Worker, digest,
    fit::{Engine, Plan},
    fixtures, records,
};
use crate::compare::{
    atlas::{Timing, worker},
    report::median,
    stats::summarize,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    collections::BTreeMap,
    fmt::Debug,
    path::{Path, PathBuf},
};

pub(super) const N: usize = 16_384;
const WARM: usize = 1024;

pub(super) struct Request<'a, C> {
    pub case: C,
    pub round: usize,
    pub rows: usize,
    pub input: PathBuf,
    pub model_sha256: &'a str,
    pub input_sha256: &'a str,
    pub validation_sha256: &'a str,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Samples<C> {
    case: C,
    round: usize,
    model_sha256: String,
    input_sha256: String,
    warmup: usize,
    process: Timing,
    load_ns: u64,
    first_ns: u64,
    wall_ns: u64,
    ns: Vec<u64>,
    predictions: Vec<f64>,
}

#[derive(Clone, Copy, Serialize)]
pub(in crate::compare) struct Trial<C> {
    pub case: C,
    pub peak: Option<u64>,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub rate: f64,
    pub error: f64,
}

pub(super) fn run<C: Plan + Serialize>(
    root: &Path,
    file: &Path,
    schedule: Vec<Request<'_, C>>,
    native: &Worker,
    trees: Option<&Worker>,
) -> Result<String> {
    let mut out = records::Writer::new(file)?;
    for request in schedule {
        let case = request.case;
        let classes = case
            .objective()
            .classes()
            .context("expected row objective")?;
        let mut cmd = match case.engine() {
            Engine::TabRivet => {
                let mut c = native.command();
                c.arg("--transformed");
                c
            }
            Engine::XGBoost => {
                let mut c = trees.context("missing XGBoost")?.command();
                c.arg("time");
                c
            }
        };
        let model = case.model(root);
        let model_sha256 = digest(&model)?;
        let input_sha256 = digest(&request.input)?;
        ensure!(model_sha256 == request.model_sha256 && input_sha256 == request.input_sha256);
        let (process, mut reply) =
            worker(cmd.arg(model).arg(request.input).args(
                [case.features(), request.rows, classes, 1, WARM, N].map(|n| n.to_string()),
            ))?;
        out.line(&Samples {
            case,
            round: request.round,
            model_sha256,
            input_sha256,
            process,
            warmup: WARM,
            load_ns: reply["load_ns"].as_u64().context("missing load time")?,
            first_ns: reply["first_ns"].as_u64().context("missing first call")?,
            wall_ns: reply["wall_ns"].as_u64().context("missing duration")?,
            ns: serde_json::from_value(reply["ns"].take())?,
            predictions: serde_json::from_value(reply["predictions"].take())?,
        })?;
    }
    out.finish(file)
}

pub(super) fn verify<C: Plan + DeserializeOwned + PartialEq + Debug>(
    file: &Path,
    hash: &str,
    schedule: Vec<Request<'_, C>>,
    validation: &BTreeMap<String, Vec<f64>>,
) -> Result<Vec<Trial<C>>> {
    let mut stream = records::Reader::<{ 2 << 20 }>::open(file, hash)?;
    let mut trials = Vec::new();
    for request in schedule {
        let case = request.case;
        let classes = case
            .objective()
            .classes()
            .context("expected row objective")?;
        let mut s: Samples<C> = stream.next(None)?;
        s.process.check()?;
        ensure!(
            s.case == case
                && s.round == request.round
                && s.model_sha256 == request.model_sha256
                && s.input_sha256 == request.input_sha256
                && s.warmup == WARM
                && s.ns.len() == N
                && s.load_ns > 0
                && s.first_ns > 0
                && (s.wall_ns as f64 + s.load_ns as f64 + s.first_ns as f64)
                    <= s.process.wall_seconds * 1e9,
            "wrong timing input, order or duration for {case:?}"
        );
        let reference = validation
            .get(request.validation_sha256)
            .context("missing validation reply")?;
        ensure!(reference.len() == request.rows * (classes + 1));
        let error = fixtures::difference(&s.predictions, reference, classes)?;
        ensure!(
            s.ns.iter().any(|&n| n > 0),
            "all calls below clock resolution"
        );
        let m = summarize(&mut s.ns, 1, s.wall_ns)?;
        trials.push(Trial {
            case,
            peak: s.process.peak_rss_bytes,
            p50: m["p50_us"],
            p95: m["p95_us"],
            p99: m["p99_us"],
            rate: m["calls_per_second"],
            error,
        });
    }
    stream.finish()?;
    Ok(trials)
}

pub(in crate::compare) fn summary<C: Copy + PartialEq>(trials: &[Trial<C>], case: C) -> Trial<C> {
    let selected = trials.iter().filter(|t| t.case == case).collect::<Vec<_>>();
    let middle =
        |f: fn(&Trial<C>) -> f64| median(&mut selected.iter().map(|t| f(t)).collect::<Vec<_>>());
    let peak = selected
        .iter()
        .map(|t| t.peak)
        .collect::<Option<Vec<_>>>()
        .map(|mut peaks| {
            peaks.sort_unstable();
            peaks[1]
        });
    Trial {
        case,
        peak,
        p50: middle(|t| t.p50),
        p95: middle(|t| t.p95),
        p99: middle(|t| t.p99),
        rate: middle(|t| t.rate),
        error: selected.iter().map(|t| t.error).fold(0., f64::max),
    }
}
