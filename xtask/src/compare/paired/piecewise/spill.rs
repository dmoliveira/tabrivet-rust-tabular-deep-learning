//! Airfoil out-of-core `check`. Only the fresh worker is on the clock.
use crate::compare::{
    Worker,
    atlas::{Timing, worker},
    digest,
    report::median,
    save,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, io::Write, path::Path};

const TRAIN: &str = "8f45adf2851532c0d60f71a443b0c5dafc59c64cf2ece46f601056afafeea815";
const VALIDATION: &str = "62d4c3fac493c13b49cd1b61e8f95978114ae0fc86fd7aa7186717039d4fcfff";
const REPEATS: usize = 1200;
const ROWS: usize = 887 * REPEATS;
const MIB: f64 = 1_048_576.;
const SIDES: [&str; 2] = ["scalar", "ramp9"];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spill {
    source_train_sha256: String,
    source_validation_sha256: String,
    repeats: usize,
    settings: Value,
    fits: Value,
    runs: Vec<Run>,
    pub(super) medians: Value,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    pair: usize,
    discarded: bool,
    design: String,
    timing: Timing,
    peak_rss_mib: Option<f64>,
}

fn order(pair: usize) -> [&'static str; 2] {
    if pair == 0 || pair % 2 == 1 {
        SIDES
    } else {
        ["ramp9", "scalar"]
    }
}

fn settings() -> Value {
    let scalar = json!({
        "version": 1,
        "data": {"train":"train.csv", "validation":"validation.csv"},
        "schema": {"task":"regression", "target":"scaled_spl_db",
            "features":["angle_deg","chord_m","velocity_m_s","displacement_m","frequency_hz"]},
        "model": {"width":32, "blocks":2},
        "training": {"device":"cpu", "threads":1, "seed":42, "epochs":200, "patience":25,
            "batch_size":32, "shuffle_batches":32, "checkpoint_steps":1000,
            "learning_rate":0.003, "weight_decay":0.01, "dropout":0.0,
            "warmup_steps":0, "cosine_steps":0}
    });
    let mut ramp = scalar.clone();
    ramp["schema"]["piecewise_bins"] = json!({"frequency_hz":9});
    json!({"scalar":scalar, "ramp9":ramp})
}

fn source() -> Result<String> {
    let base = Path::new("examples/airfoil");
    ensure!(
        digest(&base.join("validation.csv"))? == VALIDATION,
        "Airfoil validation changed"
    );
    let train = fs::read_to_string(base.join("train.csv"))?;
    ensure!(
        crate::install::sha256(train.as_bytes())? == TRAIN,
        "Airfoil train changed"
    );
    Ok(train)
}

// Replay from the original bytes, never from a worker's input hash or fitted profile.
fn reference(train: &str) -> Result<Value> {
    let mut lines = train.split_inclusive('\n');
    let mut hash = Sha256::new();
    hash.update(lines.next().context("missing header")?);
    let records: Vec<_> = lines.collect();
    ensure!(records.len() == 887);
    let mut rows = Vec::new();
    for record in csv::Reader::from_reader(train.as_bytes()).records() {
        let record = record?;
        let mut row = [0f32; 6];
        for (x, i) in row.iter_mut().zip([1, 2, 3, 4, 0, 5]) {
            *x = record[i].parse()?;
            ensure!(x.is_finite());
        }
        rows.push(row);
    }
    ensure!(rows.len() == records.len());
    let mut moments = [(0., 0.); 6];
    let mut hz = Vec::with_capacity(ROWS);
    for _ in 0..REPEATS {
        for (record, row) in records.iter().zip(&rows) {
            hash.update(record.as_bytes());
            hz.push(row[4]);
            let n = hz.len() as f64;
            for ((mean, m2), x) in moments.iter_mut().zip(row.map(f64::from)) {
                let delta = x - *mean;
                *mean += delta / n;
                *m2 += delta * (x - *mean);
            }
        }
    }
    let scales = moments.map(|(mean, m2)| json!({"mean":mean, "std":(m2 / ROWS as f64).sqrt()}));
    let edges = super::design::quantiles(hz, 9)?;

    let recipes = settings();
    let recipe = &recipes["scalar"];
    let mut scalar = json!({
        "inputs":{"train":{"rows":ROWS, "sha256":hex::encode(hash.finalize())},
            "validation":{"rows":307, "sha256":VALIDATION}},
        "profile":{"schema":recipe["schema"], "model":recipe["model"],
            "columns":&scales[..5], "target":scales[5]},
        "buffers":{"shuffle_rows":1024, "shuffle_bytes":1024 * 28,
            "max_shuffle_batches":1024, "batch_bytes":32 * 11 * 4}
    });
    scalar["profile"]["schema"]["classes"] = Value::Null;
    let mut ramp = scalar.clone();
    ramp["profile"]["schema"]["piecewise_bins"] =
        recipes["ramp9"]["schema"]["piecewise_bins"].clone();
    ramp["profile"]["piecewise_edges"] = json!([{"feature":4, "edges":edges}]);
    ramp["buffers"]["batch_bytes"] = json!(32 * 19 * 4);
    ramp["piecewise_layout"] = json!({"inputs":18, "parameters":19 * 32 + 2 * 33 * 32 + 33,
        "columns":[{"name":"frequency_hz", "requested":9, "start":4, "width":9, "missing":17}]});
    ramp["piecewise_spill_bytes"] = json!(ROWS * 4);
    Ok(json!({"scalar":scalar, "ramp9":ramp}))
}

pub(super) fn collect(root: &Path, cli: &Worker) -> Result<Spill> {
    let train = source()?;
    let dir = root.join("spill");
    fs::create_dir(&dir)?;
    let (header, body) = train.split_once('\n').context("missing Airfoil rows")?;
    let mut out = fs::File::create_new(dir.join("train.csv"))?;
    writeln!(out, "{header}")?;
    for _ in 0..REPEATS {
        out.write_all(body.as_bytes())?;
    }
    drop(out);
    fs::copy(
        "examples/airfoil/validation.csv",
        dir.join("validation.csv"),
    )?;
    let settings = settings();
    for side in SIDES {
        fs::write(
            dir.join(format!("{side}.toml")),
            toml::to_string(&settings[side])?,
        )?;
    }

    let mut fits = json!({});
    let mut runs = Vec::new();
    for pair in 0..=6 {
        for side in order(pair) {
            let config = dir.join(format!("{side}.toml"));
            let (timing, mut fit) = worker(cli.command().arg("check").arg(config))?;
            timing.check()?;
            // Use supervisor timings through exit, not the CLI's in-process snapshot.
            let fields = fit.as_object_mut().context("invalid check result")?;
            for key in ["elapsed_seconds", "peak_rss_bytes", "peak_rss_mib"] {
                fields.remove(key).context("missing check measurement")?;
            }
            if pair == 0 {
                fits[side] = fit;
            } else {
                ensure!(fits[side] == fit, "inconsistent {side} fit in pair {pair}");
            }
            runs.push(Run {
                pair,
                discarded: pair == 0,
                design: side.into(),
                peak_rss_mib: timing.peak_rss_bytes.map(|b| b as f64 / MIB),
                timing,
            });
        }
    }
    save(&dir.join("checks.json"), &json!({"fits":fits, "runs":runs}))?;
    let spill = Spill {
        source_train_sha256: TRAIN.into(),
        source_validation_sha256: VALIDATION.into(),
        repeats: REPEATS,
        settings,
        fits,
        medians: summarize(&runs),
        runs,
    };
    spill.verify(Some(root))?;
    Ok(spill)
}

// Pair before sorting. An unavailable peak invalidates only medians that need it.
fn summarize(runs: &[Run]) -> Value {
    let pairs: Vec<_> = runs[2..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| {
            if p[0].design == "scalar" {
                [&p[0], &p[1]]
            } else {
                [&p[1], &p[0]]
            }
        })
        .collect();
    let metric = |get: fn(&Run) -> Option<f64>| {
        let mid = |select: fn([Option<f64>; 2]) -> Option<f64>| {
            let mut xs = pairs
                .iter()
                .map(|p| select(p.map(get)))
                .collect::<Option<Vec<_>>>()?;
            Some(median(&mut xs))
        };
        json!({"scalar":mid(|p| p[0]), "ramp9":mid(|p| p[1]),
            "paired_ramp9_minus_scalar":mid(|[s, r]| Some(r? - s?))})
    };
    json!({
        "wall_seconds":metric(|r| Some(r.timing.wall_seconds)),
        "peak_rss_bytes":metric(|r| r.timing.peak_rss_bytes.map(|b| b as f64)),
        "peak_rss_mib":metric(|r| r.peak_rss_mib),
        "spill_bytes":metric(|r| Some(if r.design == "scalar" { 0. } else { (ROWS * 4) as f64 })),
        "spill_mib":metric(|r| Some(if r.design == "scalar" { 0. } else { (ROWS * 4) as f64 / MIB }))
    })
}

impl Spill {
    pub(super) fn verify(&self, local: Option<&Path>) -> Result<()> {
        ensure!(
            self.source_train_sha256 == TRAIN
                && self.source_validation_sha256 == VALIDATION
                && self.repeats == REPEATS
                && self.settings == settings(),
            "wrong spill recipe or inputs"
        );
        ensure!(self.runs.len() == 14, "expected seven spill pairs");
        for (pair, runs) in self.runs.as_chunks::<2>().0.iter().enumerate() {
            for (run, side) in runs.iter().zip(order(pair)) {
                run.timing.check()?;
                ensure!(
                    run.pair == pair && run.discarded == (pair == 0) && run.design == side,
                    "wrong spill order in pair {pair}"
                );
                ensure!(run.peak_rss_mib == run.timing.peak_rss_bytes.map(|b| b as f64 / MIB));
            }
        }
        ensure!(self.medians == summarize(&self.runs), "wrong spill medians");
        ensure!(
            self.fits == reference(&source()?)?,
            "spill check differs from full-sort reference"
        );
        if let Some(root) = local {
            let dir = root.join("spill");
            for side in SIDES {
                let text = fs::read_to_string(dir.join(format!("{side}.toml")))?;
                ensure!(toml::from_str::<Value>(&text)? == self.settings[side]);
            }
            for split in ["train", "validation"] {
                ensure!(
                    self.fits["scalar"]["inputs"][split]["sha256"]
                        == digest(&dir.join(format!("{split}.csv")))?
                );
            }
            let checks = crate::compare::read_json(&dir.join("checks.json"))?;
            ensure!(
                checks == json!({"fits":self.fits, "runs":self.runs}),
                "local spill checks changed"
            );
        }
        Ok(())
    }

    pub(super) fn print(medians: &Value) {
        println!(
            "Airfoil check · {ROWS} training rows · 1 discarded + 6 measured pairs · medians ↓"
        );
        println!("Measure | Scalar | Ramp 9 | Paired Δ (Ramp 9 − Scalar)");
        println!("--- | ---: | ---: | ---:");
        for key in [
            "wall_seconds",
            "peak_rss_bytes",
            "peak_rss_mib",
            "spill_bytes",
            "spill_mib",
        ] {
            let row = &medians[key];
            println!(
                "{key} | {} | {} | {}",
                row["scalar"], row["ramp9"], row["paired_ramp9_minus_scalar"]
            );
        }
    }
}
