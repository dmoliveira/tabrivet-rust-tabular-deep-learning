//! Matched batch and request experiments. Preserve the excluded warm-ups
//! as well as the output identities of every individual process.
use super::*;
use crate::{
    compare::trials::{self, Trial},
    replay::timed,
};

const POLICIES: [&str; 2] = ["count", "decay"];

#[derive(Serialize, Deserialize)]
pub(super) struct Sample {
    #[serde(flatten)]
    trial: Trial,
    result: Value,
}

fn schedule() -> impl Iterator<Item = (usize, &'static str)> {
    trials::schedule(&POLICIES).chain(
        trials::schedule(&POLICIES)
            .skip(2)
            .map(|(round, mode)| (round + 6, mode)),
    )
}

pub(super) fn collect(bin: &Path, i: usize, report: &Value, calls: bool) -> Result<Vec<Sample>> {
    let mut samples = Vec::new();
    for (round, mode) in schedule() {
        let idx = usize::from(mode == "decay");
        let weight = report["weights"][idx].as_f64().context("missing bonus")? as f32;
        let mut cmd = command(bin, i, "time")?;
        cmd.arg(mode).arg(weight.to_string());
        if calls {
            cmd.arg("--calls");
        }
        let mut job = timed(&cmd, None, 0)?;
        samples.push(Sample {
            trial: Trial::new(round, mode, &job)?,
            result: job["result"].take(),
        });
    }
    check(&samples, report, calls)?;
    Ok(samples)
}

fn check(samples: &[Sample], report: &Value, calls: bool) -> Result<()> {
    let trials: Vec<_> = samples.iter().map(|s| s.trial.clone()).collect();
    trials::check_order(&trials, schedule())?;
    let n = report["history"]["rows"]
        .as_u64()
        .context("missing shoppers")?;
    let extra = report["affinity"]["sparse_bytes"]
        .as_u64()
        .context("missing affinity size")?;
    for Sample { trial, result: r } in samples {
        let mode = trial.mode();
        let idx = usize::from(mode == "decay");
        ensure!(
            r["weight"] == report["weights"][idx]
                && r["history_sha256"] == report["history_sha256"]
                && r["graph_sha256"] == report["graph_sha256"]
                && r["candidates_sha256"] == report["methods"][mode]["candidates_sha256"]
                && r["extra_bytes"] == if idx == 1 { extra } else { 0 },
            "different {mode} prefix, scores, weight or memory accounting"
        );
        let mut total = 0.;
        for field in ["prefix_seconds", "graph_seconds", "retrieval_seconds"] {
            let time = r[field].as_f64().context("missing stage time")?;
            ensure!(time > 0., "invalid {field}");
            total += time;
        }
        ensure!(total <= trial.wall_seconds(), "stages exceed wall time");
        let q = &r["requests"];
        if calls {
            let mut prior = 0;
            ensure!(q["count"] == n * 10, "wrong number of calls");
            for field in ["p50_ns", "p95_ns", "p99_ns"] {
                let ns = q[field].as_u64().context("missing request time")?;
                ensure!(ns > 0 && ns >= prior && ns as f64 <= trial.wall_seconds() * 1e9);
                prior = ns;
            }
        } else {
            ensure!(q.is_null(), "request timing in batch study");
        }
    }
    Ok(())
}

fn compare(samples: &[Sample], get: impl Fn(&Sample) -> Option<f64>) -> Value {
    let pairs = samples[2..].as_chunks::<2>().0.iter().map(|pair| {
        let i = usize::from(pair[0].trial.mode() == "decay");
        [get(&pair[i]), get(&pair[1 - i])]
    });
    purchases::cost_ranges("decay", pairs)
}

pub(super) fn summarize(case: &Case) -> Result<Value> {
    let Case {
        batch,
        calls,
        report,
        ..
    } = case;
    check(batch, report, false)?;
    check(calls, report, true)?;
    let mut out = json!({
        "extra_bytes":report["affinity"]["sparse_bytes"],
        "calls_per_process":calls[0].result["requests"]["count"],
        "wall_ms":compare(batch, |s| Some(s.trial.wall_seconds()*1e3)),
        "peak_mib":compare(batch, |s| Some(s.trial.peak_at_exit_bytes()? as f64/1_048_576.)),
    });
    for stage in ["prefix", "graph", "retrieval"] {
        let key = format!("{stage}_seconds");
        out[format!("{stage}_ms")] = compare(batch, |s| Some(s.result[&key].as_f64()? * 1e3));
    }
    for p in ["p50", "p95", "p99"] {
        let key = format!("{p}_ns");
        out[format!("{p}_us")] = compare(calls, |s| {
            Some(s.result["requests"][&key].as_u64()? as f64 / 1e3)
        });
    }
    out["checks"] = purchases::cost_checks(&out);
    Ok(out)
}
