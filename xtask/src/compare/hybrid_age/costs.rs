//! Every measured round includes all four rules. Keep raw nanoseconds
//! in issue order so replay can reconstruct every per-process percentile.
use super::*;
use crate::{
    compare::{
        stats,
        trials::{self, Trial},
    },
    replay::timed,
};
use flate2::{Compression, bufread::GzDecoder, write::GzEncoder};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read, Write},
};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Sample {
    pub trial: Trial,
    pub result: Value,
}

fn schedule() -> impl Iterator<Item = (usize, &'static str)> {
    let warm = RULES.map(|rule| (0, rule.name()));
    let rounds = ORDERS.into_iter().cycle().take(8).enumerate();
    warm.into_iter()
        .chain(rounds.flat_map(|(r, order)| order.map(|i| (r + 1, RULES[i].name()))))
}

fn requests(ns: &mut [u64]) -> Result<Value> {
    let sum = ns
        .iter()
        .try_fold(0u64, |s, &t| s.checked_add(t))
        .context("duration overflow")?;
    let stats = stats::summarize(ns, 1, sum)?;
    ensure!(stats["p50_us"] > 0., "missing session times");
    Ok(json!({"count":ns.len(),"search_ns":sum,"stats":stats}))
}

pub(super) fn collect(
    bin: &Path,
    i: usize,
    w: &Value,
    times: Option<&Path>,
) -> Result<Vec<Sample>> {
    let mut samples = vec![];
    let mut stream = vec![];
    for (round, name) in schedule() {
        let mut cmd = command(bin, i, "time")?;
        cmd.arg(name);
        if times.is_some() {
            cmd.arg("--calls");
        }
        let mut job = timed(&cmd, None, 0)?;
        let trial = Trial::new(round, name, &job)?;
        let mut result = job["result"].take();
        if times.is_some() {
            let raw = result
                .as_object_mut()
                .and_then(|v| v.remove("ns"))
                .context("missing durations")?;
            let mut ns: Vec<u64> = serde_json::from_value(raw)?;
            stream.extend(ns.iter().flat_map(|t| t.to_le_bytes()));
            result["requests"] = requests(&mut ns)?;
        }
        samples.push(Sample { trial, result });
    }
    if let Some(path) = times {
        let mut gz = GzEncoder::new(File::create_new(path)?, Compression::default());
        gz.write_all(&stream)?;
        gz.finish()?;
    }
    check(&samples, w, times)?;
    Ok(samples)
}

fn check_sample(s: &Sample, w: &Value, durations: Option<&mut [u64]>) -> Result<()> {
    let r = &s.result;
    let mode = s.trial.mode();
    let count_only = mode == Rule::Count.name();
    for key in [
        "cohort",
        "text_sha256",
        "reference_sha256",
        "history_sha256",
        "graph_sha256",
        "index_bytes",
    ] {
        ensure!(r[key] == w[key], "changed {mode} {key}");
    }
    ensure!(
        r["rule"] == mode
            && r["candidates_sha256"] == w["methods"][mode]["candidates_sha256"]
            && r.get("decay_sha256")
                == Some(if count_only {
                    &Value::Null
                } else {
                    &w["decay_sha256"]
                })
            && r["full_affinity_bytes"]
                == if count_only {
                    0
                } else {
                    count(&w["full_affinity_bytes"])?
                }
            && r["extra_bytes"]
                == if count_only {
                    0
                } else {
                    count(&w["extra_bytes"])?
                },
        "changed {mode} query, result or logical bytes"
    );
    let seconds = |key: &str| {
        r[key]
            .as_f64()
            .filter(|&v| v > 0.)
            .with_context(|| format!("invalid {key}"))
    };
    let mut total = seconds("prefix_seconds")? + seconds("build_seconds")?;
    if let Some(ns) = durations {
        let histogram = requests(ns)?;
        ensure!(
            r.get("retrieval_seconds").is_none() && r["requests"] == histogram,
            "changed session durations or percentiles"
        );
        total += histogram["search_ns"]
            .as_u64()
            .context("missing duration")? as f64
            / 1e9;
    } else {
        ensure!(r.get("requests").is_none(), "session times in batch study");
        total += seconds("retrieval_seconds")?;
    }
    ensure!(
        total <= s.trial.wall_seconds(),
        "operation times exceed process time"
    );
    Ok(())
}

fn check(samples: &[Sample], w: &Value, times: Option<&Path>) -> Result<()> {
    let trials = samples.iter().map(|s| s.trial.clone()).collect::<Vec<_>>();
    trials::check_order(&trials, schedule())?;
    if let Some(path) = times {
        let mut gz = BufReader::new(GzDecoder::new(BufReader::new(File::open(path)?)));
        let n = usize::try_from(count(&w["history"]["rows"])?)?;
        ensure!(
            (1..=1_000_000 / PASSES).contains(&n),
            "too many session calls"
        );
        let mut ns = vec![0u64; n * PASSES];
        for s in samples {
            for t in &mut ns {
                let mut bytes = [0; 8];
                gz.read_exact(&mut bytes)?;
                *t = u64::from_le_bytes(bytes);
            }
            check_sample(s, w, Some(&mut ns))?;
        }
        ensure!(
            gz.fill_buf()?.is_empty() && gz.into_inner().into_inner().fill_buf()?.is_empty(),
            "unexpected trailing session data"
        );
    } else {
        for s in samples {
            check_sample(s, w, None)?;
        }
    }
    Ok(())
}

// Slot order changes in every round. The full schedule has already been
// checked, including the four excluded processes at its start.
fn compare(samples: &[Sample], name: &str, get: impl Fn(&Sample) -> Option<f64>) -> Value {
    let pairs = samples[RULES.len()..]
        .as_chunks::<{ RULES.len() }>()
        .0
        .iter()
        .map(|round| {
            ["count", name].map(|method| {
                round
                    .iter()
                    .find(|s| s.trial.mode() == method)
                    .and_then(&get)
            })
        });
    purchases::cost_ranges(name, pairs)
}

pub(super) fn summarize(case: &Case, times: &Path) -> Result<Value> {
    let Case {
        report,
        batch,
        calls,
        ..
    } = case;
    check(batch, report, None)?;
    check(calls, report, Some(times))?;
    let mut costs = json!({
        "extra_bytes":report["extra_bytes"], "full_affinity_bytes":report["full_affinity_bytes"],
        "calls_per_process":calls[0].result["requests"]["count"],
    });
    for name in RULES.map(Rule::name).into_iter().skip(1) {
        let mut out = json!({
            "wall_ms":compare(batch,name,|s| Some(s.trial.wall_seconds()*1e3)),
            "peak_mib":compare(batch,name,|s| Some(s.trial.peak_at_exit_bytes()? as f64/1_048_576.)),
        });
        for stage in ["prefix", "build", "retrieval"] {
            let key = format!("{stage}_seconds");
            out[format!("{stage}_ms")] =
                compare(batch, name, |s| Some(s.result[&key].as_f64()? * 1e3));
        }
        for p in ["p50_us", "p95_us", "p99_us"] {
            out[p] = compare(calls, name, |s| s.result["requests"]["stats"][p].as_f64());
        }
        out["checks"] = purchases::cost_checks(&out);
        costs[name] = out;
    }
    Ok(costs)
}
