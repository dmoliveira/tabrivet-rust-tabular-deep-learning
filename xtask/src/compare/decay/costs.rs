//! Matched batch and request experiments. Preserve the excluded warm-ups
//! as well as the output identities of every individual process.
use super::*;
use crate::{
    compare::{
        report::median,
        trials::{self, Trial},
    },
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
        let mut cmd = command(bin, i, "time");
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

fn range(mut v: Vec<f64>) -> Value {
    let mid = median(&mut v);
    json!({"median": mid, "min":v[0], "max":v[v.len()-1]})
}

// Check the entire schedule first, so the two entries of each timed
// round are known to belong together. Do not impute unavailable peaks.
fn compare(samples: &[Sample], get: impl Fn(&Sample) -> Option<f64>) -> Value {
    let mut before = vec![];
    let mut after = vec![];
    let mut deltas = vec![];
    let mut changes = vec![];
    for pair in samples[2..].as_chunks::<2>().0 {
        let i = usize::from(pair[0].trial.mode() == "decay");
        let (Some(a), Some(b)) = (get(&pair[i]), get(&pair[1 - i])) else {
            return Value::Null;
        };
        before.push(a);
        after.push(b);
        deltas.push(b - a);
        changes.push((b - a) * 100. / a);
    }
    let lower = deltas.iter().filter(|&&x| x < 0.).count();
    json!({
        "count":range(before), "decay":range(after), "lower":lower,
        "paired":range(deltas), "paired_pct":range(changes),
    })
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
    let below = |field: &str| {
        out[field]["paired_pct"]["median"]
            .as_f64()
            .map(|x| x <= 10.)
    };
    out["checks"] = json!({
        "wall":below("wall_ms"), "p95":below("p95_us"),
        "peak":out["peak_mib"]["paired"]["median"].as_f64().map(|x| x <= 3.),
    });
    Ok(out)
}
