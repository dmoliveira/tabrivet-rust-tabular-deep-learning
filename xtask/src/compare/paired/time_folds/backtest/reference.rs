//! Reconstruct the entire non-timing report from the earlier study,
//! including the exact numeric CSV bytes. No model or SDK required.
use super::{
    super::{
        Report,
        design::{FIRST, INPUT, WEEK},
        verify,
    },
    CSV, History, K, POLICIES, RESULTS, SEEDS, Table, model, sha256,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

#[derive(Clone, Copy, Serialize)]
pub(in crate::compare) struct Scores {
    pub rmse: f64,
    pub mae: f64,
    pub r2: f64,
}

impl Scores {
    fn calculate(actual: &[f32], predictions: &[f64]) -> Result<Self> {
        ensure!(!actual.is_empty() && actual.len() == predictions.len());
        let n = actual.len() as f64;
        let mean = actual.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let (mut squared, mut absolute, mut total) = (0., 0., 0.);
        for (&label, &prediction) in actual.iter().zip(predictions) {
            let y = f64::from(label);
            squared += (prediction - y).powi(2);
            absolute += (prediction - y).abs();
            total += (y - mean).powi(2);
        }
        ensure!(total > 0. && squared.is_finite());
        Ok(Self {
            rmse: (squared / n).sqrt(),
            mae: absolute / n,
            r2: 1. - squared / total,
        })
    }

    fn weekly(weeks: &[Self]) -> Self {
        let mean = |value: fn(&Self) -> f64| weeks.iter().map(value).sum::<f64>() / K as f64;
        Self {
            rmse: mean(|s| s.rmse),
            mae: mean(|s| s.mae),
            r2: mean(|s| s.r2),
        }
    }

    fn fields(self, rows: usize) -> Value {
        json!({"kind":"regression","rows":rows,"rmse":self.rmse,"mae":self.mae,"r2":self.r2})
    }
}

#[derive(Serialize)]
pub(in crate::compare) struct Seed {
    pub seed: u64,
    pub best_epochs: Vec<u64>,
    pub weeks: Vec<Scores>,
    pub pooled: Scores,
    pub equal_fold: Scores,
    pub export_bytes: usize,
}

pub(super) struct Reference {
    pub expected: Value,
    pub scores: Seed,
    pub split_bytes: usize,
    pub snapshot_bytes: usize,
}

#[derive(Default)]
struct Weeks {
    predictions: Vec<f64>,
    fits: Vec<Value>,
    scores: Vec<Scores>,
}

/// Also return the original comparison so chart generation can verify
/// the matrices, decompressed trace and 60 fits just once.
pub(super) fn reconstruct(table: &Table) -> Result<(Report, Vec<Reference>)> {
    let mut cases = BTreeMap::<_, Weeks>::new();
    let study = verify(Path::new(RESULTS), table, |policy, fold, data, trace| {
        if trace.method != "TabRivet" {
            return Ok(());
        }
        let index = SEEDS
            .iter()
            .position(|&s| s == trace.seed)
            .context("unknown seed")?;
        let original = &data["fits"][index]["TabRivet"];
        let inputs = &data["inputs"];
        let [_, selection, test] = policy.ranges(fold);
        let choose = Scores::calculate(&table.actual[selection], &trace.predictions["validation"])?;
        let values = &trace.predictions["test"];
        let scores = Scores::calculate(&table.actual[test], values)?;
        let weeks = cases.entry((policy, trace.seed)).or_default();
        ensure!(weeks.fits.len() == fold, "unexpected forecast order");
        weeks.predictions.extend_from_slice(values);
        weeks.scores.push(scores);
        weeks.fits.push(json!({
            "fold":fold, "window":policy.windows()[fold],
            "train":inputs["train"], "validation":inputs["validation"], "outer":inputs["test"],
            "completed_epochs":original["completed_epochs"], "best_epoch":original["epoch"],
            "selection":choose.fields(WEEK), "metrics":scores.fields(WEEK),
            "model":model(fold), "content_sha256":original["content_sha256"]
        }));
        Ok(())
    })?;
    let mut references = vec![];
    for policy in POLICIES {
        let cap = (policy == History::Rolling).then_some(4 * WEEK);
        let start = policy.ranges(0)[0].start;
        let snapshot_bytes = table.csv(start..table.actual.len())?.len();
        let mut split_bytes = 0;
        for range in (0..K).flat_map(|fold| policy.ranges(fold)) {
            split_bytes += table.csv(range)?.len();
        }
        for seed in SEEDS {
            let case = cases.remove(&(policy, seed)).context("missing history")?;
            ensure!(case.fits.len() == K && case.predictions.len() == K * WEEK);
            let mut csv = csv::WriterBuilder::new()
                .has_headers(false)
                .from_writer(vec![]);
            csv.write_record(["source_row", "fold", "prediction"])?;
            for (i, value) in case.predictions.iter().enumerate() {
                csv.serialize((FIRST + i + 1, i / WEEK, value))?;
            }
            let bytes = csv.into_inner()?;
            let pooled = Scores::calculate(&table.actual[FIRST..], &case.predictions)?;
            let equal_fold = Scores::weekly(&case.scores);
            let best_epochs = case
                .fits
                .iter()
                .map(|fit| fit["best_epoch"].as_u64().context("missing selected epoch"))
                .collect::<Result<_>>()?;
            let expected = json!({
                "source":{"rows":table.actual.len(),"sha256":INPUT},
                "axis":{"time":"target_time","origin":"origin_time","order":"text"},
                "options":{"folds":K,"test_rows":WEEK,"selection_rows":WEEK,"gap":5,"max_train_rows":cap},
                "training_seed":seed, "folds":case.fits,
                "pooled":pooled.fields(K * WEEK), "equal_fold":equal_fold.fields(K * WEEK),
                "out_of_fold":{"path":CSV,"rows":K * WEEK,"bytes":bytes.len(),"sha256":sha256(&bytes[..])?},
                "snapshot_bytes":snapshot_bytes
            });
            references.push(Reference {
                expected,
                scores: Seed {
                    seed,
                    best_epochs,
                    weeks: case.scores,
                    pooled,
                    equal_fold,
                    export_bytes: bytes.len(),
                },
                split_bytes,
                snapshot_bytes,
            });
        }
    }
    ensure!(cases.is_empty(), "unexpected history");
    Ok((study, references))
}

/// Keep IDs, counts, paths, schema, choices and digests exact. The
/// independent two-pass calculation of R² can differ in its last digits.
pub(super) fn matches(actual: &Value, expected: &Value) -> bool {
    match (actual, expected) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && b.iter().all(|(k, v)| {
                    a.get(k).is_some_and(|x| {
                        if matches!(k.as_str(), "rmse" | "mae" | "r2") {
                            x.as_f64()
                                .zip(v.as_f64())
                                .is_some_and(|(x, y)| (x - y).abs() <= 1e-9)
                        } else {
                            matches(x, v)
                        }
                    })
                })
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| matches(x, y))
        }
        _ => actual == expected,
    }
}
