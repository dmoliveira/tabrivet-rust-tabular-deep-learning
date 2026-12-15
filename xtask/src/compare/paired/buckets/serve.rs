//! Measure one already-encoded row per request. Preserve each duration
//! and the complete validation-prefix replay, including model winners.
use super::{
    super::{Worker, fixtures},
    CALLS, Case, Engine, Plan, Study, WIDTHS, digest, matrix_path,
    trace::Prefix,
};
use crate::compare::{
    atlas::{Timing, worker},
    report::median,
    stats::summarize,
};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, bufread::GzDecoder, write::GzEncoder};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};

pub(super) const ROWS: usize = 4096;
pub(super) const N: usize = 16_384;
const WARM: usize = 1024;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Samples {
    case: Case,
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

pub(in crate::compare) struct Trial {
    pub case: Case,
    pub peak: Option<u64>,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub rate: f64,
    pub error: f64,
}

fn schedule(trees: bool) -> Vec<(usize, Case)> {
    let mut order = Vec::new();
    for round in 1..=3 {
        for (i, n) in WIDTHS.into_iter().enumerate() {
            let case = Case::native(n, 42);
            let tree = Case {
                engine: Engine::XGBoost,
                ..case
            };
            let tree_first = (round + i).is_multiple_of(2);
            if trees && tree_first {
                order.push((round, tree));
            }
            order.push((round, case));
            if trees && !tree_first {
                order.push((round, tree));
            }
            if n > 0 {
                order.push((
                    round,
                    Case {
                        manual: true,
                        ..case
                    },
                ));
            }
        }
    }
    order
}

fn ns(v: &Value, key: &str) -> Result<u64> {
    v[key].as_u64().with_context(|| format!("missing {key}"))
}

pub(super) fn run(
    root: &Path,
    study: &Study,
    native: &Worker,
    trees: Option<&Worker>,
) -> Result<String> {
    for n in WIDTHS {
        let case = Case::native(n, 42);
        let dir = case.matrices(root);
        let bytes = (ROWS * 4 * case.features()) as u64;
        let mut source = fs::File::open(matrix_path(&dir, "validation"))?.take(bytes);
        let mut file = fs::File::create_new(dir.join("prefix.f32"))?;
        ensure!(std::io::copy(&mut source, &mut file)? == bytes);
    }
    let file = root.join(CALLS);
    let mut out = GzEncoder::new(
        BufWriter::new(fs::File::create_new(&file)?),
        Compression::fast(),
    );
    for (round, case) in schedule(trees.is_some()) {
        let mut cmd = match case.engine {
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
        let input = case.matrices(root).join("prefix.f32");
        let model_sha256 = digest(&model)?;
        let input_sha256 = digest(&input)?;
        ensure!(model_sha256 == study.fit(case)?.model_sha256);
        let (process, mut reply) = worker(
            cmd.arg(model)
                .arg(input)
                .args([case.features(), ROWS, 2, 1, WARM, N].map(|n| n.to_string())),
        )?;
        let samples = Samples {
            case,
            round,
            model_sha256,
            input_sha256,
            process,
            warmup: WARM,
            load_ns: ns(&reply, "load_ns")?,
            first_ns: ns(&reply, "first_ns")?,
            wall_ns: ns(&reply, "wall_ns")?,
            ns: serde_json::from_value(reply["ns"].take())?,
            predictions: serde_json::from_value(reply["predictions"].take())?,
        };
        serde_json::to_writer(&mut out, &samples)?;
        out.write_all(b"\n")?;
    }
    out.finish()?.flush()?;
    digest(&file)
}

pub(super) fn verify(root: &Path, study: &Study, prefix: &Prefix) -> Result<Vec<Trial>> {
    let file = root.join(CALLS);
    ensure!(
        digest(&file)? == study.calls_sha256,
        "changed timing archive"
    );
    let gzip = GzDecoder::new(BufReader::new(fs::File::open(file)?));
    let mut stream = BufReader::new(gzip);
    let mut trials = Vec::new();
    let mut bytes = Vec::new();
    for (round, case) in schedule(study.trees()) {
        let fit = study.fit(case)?;
        bytes.clear();
        (&mut stream).take(2 << 20).read_until(b'\n', &mut bytes)?;
        ensure!(bytes.last() == Some(&b'\n'), "incomplete timing samples");
        let mut s: Samples = serde_json::from_slice(&bytes)?;
        s.process.check()?;
        let design = Case::native(case.buckets, 42).design();
        ensure!(
            s.case == case
                && s.round == round
                && s.model_sha256 == fit.model_sha256
                && study.design["splits"]["validation"]["prefix_sha256"][design] == s.input_sha256
                && s.warmup == WARM
                && s.ns.len() == N
                && s.load_ns > 0
                && s.first_ns > 0
                && (s.wall_ns as f64 + s.load_ns as f64 + s.first_ns as f64)
                    <= s.process.wall_seconds * 1e9,
            "wrong timing input, order or duration for {case:?}"
        );
        let reference = prefix
            .get(&fit.exports["validation"].csv_sha256)
            .context("missing validation prefix")?;
        let error = fixtures::difference(&s.predictions, reference, 2)?;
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
    ensure!(
        stream.fill_buf()?.is_empty() && stream.into_inner().into_inner().fill_buf()?.is_empty(),
        "extra timing samples"
    );
    Ok(trials)
}

pub(in crate::compare) fn summary(trials: &[Trial], case: Case) -> Trial {
    let selected = trials.iter().filter(|t| t.case == case).collect::<Vec<_>>();
    let middle =
        |f: fn(&Trial) -> f64| median(&mut selected.iter().map(|t| f(t)).collect::<Vec<_>>());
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

pub(super) fn print(trials: &[Trial]) {
    println!("Encoded requests · p50 / p95 / p99 µs ↓ · calls/s ↑ · peak MiB ↓ · max error");
    for t in &trials[..trials.len() / 3] {
        let m = summary(trials, t.case);
        let peak = m
            .peak
            .map_or_else(|| "—".into(), |b| format!("{:.2}", b as f64 / 1048576.));
        println!(
            "  {}: {:.3} / {:.3} / {:.3} · {:.0} · {peak} · {:.2e}",
            m.case.name(),
            m.p50,
            m.p95,
            m.p99,
            m.rate,
            m.error
        );
    }
}
