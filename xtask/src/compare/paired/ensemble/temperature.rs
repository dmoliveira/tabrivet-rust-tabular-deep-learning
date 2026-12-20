//! One calibration split per dataset, one temperature per trained mean.
//! Lock all six fits before any process sees the held-out rows.
mod directory;
mod exports;
mod fixtures;
mod reference;
mod scores;
mod serving;
mod split;
#[cfg(test)]
mod tests;

pub(super) use fixtures::Fits;
pub(crate) use fixtures::prepare;
pub(super) use scores::check_raw;

use super::{
    super::{Run, save, valid_hash},
    Case, Dataset, Engine, Fit, Plan, RESULTS, SEEDS, collect, design, digest,
    exports as predictions, sha256, shared,
};
use crate::compare::{
    atlas::Timing,
    calls::{builds, json_digest},
    trials::costs,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use split::Data;
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

const FILE: &str = "shared-temperature.json.gz";
const PROTOCOL: &str = "9c43b6b9679468cb80eb3177380acde9e416ffc40597d76b7a1d18811544037b";
const AUDITED: &str = "4214d4a190dd47b4cf17099845722ce9ce3ad9d9f8f61f52f0409ce3f4b73277";

#[derive(clap::Args)]
pub struct Args {
    /// After locking all six temperatures, also export held-out scores.
    #[arg(long)]
    include_test: bool,
    /// Measure paired batch latency, throughput and memory on a quiet Unix host.
    #[arg(long)]
    measure: bool,
    /// Verify an archived study or a local run directory without training.
    #[arg(long,num_args=0..=1,default_missing_value=RESULTS,conflicts_with_all=["include_test","measure"])]
    archive: Option<PathBuf>,
    /// Print the full verified comparison, including all accepted pairs.
    #[arg(long, requires="archive", conflicts_with_all=["include_test","measure"])]
    json: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    plan: Value,
    worker_sha256: String,
    include_test: bool,
    measure: bool,
    cases: Vec<Record>,
    lock_sha256: String,
    workloads: Vec<serving::Workload>,
    binding: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    dataset: Dataset,
    seed: u64,
    training: Fit,
    selection: String,
    temperature: Temperature,
    fit: Calibration,
    process: Timing,
    cost: Value,
    calibration: Output,
    #[serde(deserialize_with = "Option::deserialize")]
    test: Option<Output>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Output {
    raw: String,
    scaled: String,
    heads: [String; 3],
    ranks: [String; 2],
    reports: [Value; 2],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Temperature {
    parameters: Parameters,
    sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    version: u32,
    model_sha256: String,
    calibration_sha256: String,
    rows: usize,
    temperature: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Calibration {
    rows: usize,
    evaluations: usize,
    spill_bytes: usize,
    log_loss_before: f64,
    log_loss_after: f64,
}

fn plan(data: &[Data; 2]) -> Result<Value> {
    ensure!(
        digest(Path::new("benchmarks/shared-temperature-protocol.md"))? == PROTOCOL,
        "changed shared calibration protocol"
    );
    Ok(
        json!({"protocol_sha256":PROTOCOL,"datasets":[data[0].plan()?,data[1].plan()?],
        "seeds":SEEDS,"shared_members":3,"batch_size":512,"threads":1,"bounds":[0.25,4.0],
        "serving":{"batches":serving::BATCHES,"passes":serving::PASSES,"seed":SEEDS[0],
        "modes":["raw","scaled"],"scaled_first":serving::FIRST,"excluded_round":0}}),
    )
}

impl Record {
    fn folder(&self, root: &Path) -> PathBuf {
        self.training.case.folder(&root.join(self.seed.to_string()))
    }

    fn lock(&self) -> Result<Value> {
        Ok(
            json!({"dataset":self.dataset,"seed":self.seed,"epoch":self.training.selected,
            "content_sha256":self.training.content_sha256,"training":json_digest(&self.training)?,
            "selection_sha256":sha256(self.selection.as_bytes())?,
            "temperature":self.temperature,"fit":self.fit,
            "calibration_exports":json_digest(&self.calibration)?}),
        )
    }

    fn check_temperature(&self, calibration_sha256: &str, rows: usize) -> Result<()> {
        let p = &self.temperature.parameters;
        let mut bytes = b"tabrivet-temperature-v2\0".to_vec();
        serde_json::to_writer(&mut bytes, p)?;
        ensure!(
            p.version == 2
                && Some(&p.model_sha256) == self.training.content_sha256.as_ref()
                && p.calibration_sha256 == calibration_sha256
                && p.rows == rows
                && (0.25..=4.).contains(&p.temperature)
                && self.temperature.sha256 == sha256(&bytes[..])?,
            "wrong temperature identity, bound or checksum"
        );
        Ok(())
    }

    fn check(&self, data: &Data, seed: u64, local: Option<&Path>) -> Result<scores::Pair> {
        let d = data.dataset;
        let case = Case {
            dataset: d,
            seed,
            engine: Engine::TabRivet,
            shared: true,
        };
        ensure!(
            self.dataset == d
                && self.seed == seed
                && self.training.case == case
                && self.training.exports.is_empty(),
            "unexpected fit or case order"
        );
        let base = local.map(|root| root.join(seed.to_string()));
        let dir = local.map(|root| self.folder(root));
        self.training.check_selection(base.as_deref())?;
        shared::check_size(&self.training, &data.profile, base.as_deref())?;
        if let Some(base) = &base {
            data.check(&base.join(d.key()))?;
            collect::check_inputs(base, &self.training, &data.profile, &data.inputs)?;
            let folder = case.folder(base);
            ensure!(
                fs::read_to_string(folder.join("selection-raw.csv"))? == self.selection
                    && fs::read(folder.join("temperature.json"))?
                        == serde_json::to_vec_pretty(&self.temperature)?,
                "changed selection CSV or sidecar"
            );
        }
        let chosen = scores::selected(&self.selection, &data.selected, d.classes())?;
        self.training.check_loss(chosen)?;
        costs::check_cost(&self.process, &self.cost)?;
        ensure!(costs::without_cost(self.cost.clone())? == json!({}));
        self.check_temperature(&data.calibration_sha256, data.labels.len())?;
        let p = &self.temperature.parameters;
        self.calibration.check_files(
            dir.as_deref(),
            "calibration",
            data.labels.len(),
            d.classes(),
        )?;
        let result = scores::verify(
            &self.calibration,
            &data.labels,
            d.classes(),
            p.temperature,
            true,
        )?;
        let minimum = if p.temperature == 1. {
            1
        } else if matches!(p.temperature, 0.25 | 4.) {
            2
        } else {
            3
        };
        ensure!(
            self.fit.rows == p.rows
                && (minimum..=50).contains(&self.fit.evaluations)
                && self.fit.spill_bytes == 0
                && (self.fit.log_loss_before - result.raw.log_loss).abs() <= 1e-12
                && (self.fit.log_loss_after - result.scaled.log_loss).abs() <= 1e-12,
            "wrong calibration summary"
        );
        Ok(result)
    }

    fn row(&self, pair: scores::Pair, test: Option<scores::Pair>) -> Result<Value> {
        Ok(
            json!({"dataset":self.dataset,"seed":self.seed,"selected_epoch":self.training.selected,
            "epochs":self.training.validation_loss.len(),"content_sha256":self.training.content_sha256,
            "train":self.training.process,"model_bytes":self.training.model_bytes,
            "temperature":self.temperature.parameters.temperature,
            "sidecar_bytes":serde_json::to_vec_pretty(&self.temperature)?.len(),
            "calibrate":self.process,"fit_seconds":self.cost["elapsed_seconds"],"fit":self.fit,
            "calibration":pair,"test":test}),
        )
    }
}

impl Study {
    fn lock(&self) -> Result<Vec<u8>> {
        let fitted = self
            .cases
            .iter()
            .map(Record::lock)
            .collect::<Result<Vec<_>>>()?;
        Ok(serde_json::to_vec_pretty(
            &json!({"plan":self.plan,"worker_sha256":self.worker_sha256,
            "include_test":self.include_test,"measure":self.measure,"fitted":fitted}),
        )?)
    }

    fn binding(&self) -> Result<String> {
        json_digest(&(&self.lock_sha256, &self.cases, &self.workloads))
    }

    fn check_lock(&self, data: &[Data; 2], local: Option<&Path>) -> Result<Vec<scores::Pair>> {
        ensure!(
            self.plan == plan(data)?
                && valid_hash(&self.worker_sha256)
                && self.cases.len() == data.len() * SEEDS.len(),
            "wrong plan, worker or case count"
        );
        let lock = self.lock()?;
        ensure!(
            sha256(lock.as_slice())? == self.lock_sha256,
            "wrong selection lock"
        );
        if let Some(root) = local {
            ensure!(
                fs::read(root.join("selected.json"))? == lock,
                "changed local lock"
            );
        }
        let mut ids = BTreeSet::new();
        let mut results = Vec::new();
        for (i, c) in self.cases.iter().enumerate() {
            let source = &data[i / 3];
            let seed = SEEDS[i % 3];
            let pair = c
                .check(source, seed, local)
                .with_context(|| format!("{:?} seed {seed}", source.dataset))?;
            ensure!(
                ids.insert(&c.temperature.parameters.model_sha256),
                "repeated model"
            );
            results.push(pair);
        }
        Ok(results)
    }

    fn verify(&self, data: &[Data; 2], local: Option<&Path>) -> Result<Value> {
        ensure!(
            self.binding == self.binding()?
                && self.workloads.len() == if self.measure { 4 } else { 0 },
            "wrong study binding or workload count"
        );
        let calibration = self.check_lock(data, local)?;
        if let Some(root) = local {
            directory::outputs(root, self)?;
        }
        let mut cases = Vec::new();
        let mut decisions = Vec::new();
        let mut workloads = Vec::new();
        for (i, source) in data.iter().enumerate() {
            let y = self.include_test.then(|| source.test()).transpose()?;
            let mut scores = Vec::new();
            for j in 0..3 {
                let n = i * 3 + j;
                let c = &self.cases[n];
                ensure!(
                    c.test.is_some() == self.include_test,
                    "incomplete or unexpected test data"
                );
                let test = if let Some((y, out)) = y.as_ref().zip(c.test.as_ref()) {
                    let dir = local.map(|root| c.folder(root));
                    out.check_files(dir.as_deref(), "test", y.len(), c.dataset.classes())?;
                    let pair = scores::verify(
                        out,
                        y,
                        c.dataset.classes(),
                        c.temperature.parameters.temperature,
                        false,
                    )?;
                    scores.push(pair);
                    Some(pair)
                } else {
                    None
                };
                cases.push(c.row(calibration[n], test)?);
            }
            if self.include_test {
                let seeds = scores
                    .try_into()
                    .ok()
                    .context("expected three test seeds")?;
                decisions.push(json!({"dataset":source.dataset,"test":scores::decision(seeds)}));
            }
            if self.measure {
                for batch in serving::BATCHES {
                    let work = &self.workloads[workloads.len()];
                    workloads.push(work.verify(
                        &self.cases[i * 3],
                        &source.inputs["validation"],
                        batch,
                        local,
                    )?);
                }
            }
        }
        Ok(json!({"plan":self.plan,"worker_sha256":self.worker_sha256,
            "lock_sha256":self.lock_sha256,"binding":self.binding,
            "cases":cases,"decisions":decisions,"workloads":workloads}))
    }
}

fn collect(data: &[Data; 2], include_test: bool, measure: bool) -> Result<PathBuf> {
    ensure!(
        !measure || cfg!(unix),
        "guarded timings require a Unix host with ps"
    );
    let plan = plan(data)?;
    let run = Run::new(None, include_test)?;
    let root = crate::output_dir("shared-temperature.")?;
    println!("Saving shared temperatures in {}", root.display());
    let mut study = Study {
        plan,
        worker_sha256: digest(&run.cli.bin)?,
        include_test,
        measure,
        cases: Vec::new(),
        lock_sha256: String::new(),
        workloads: Vec::new(),
        binding: String::new(),
    };
    for source in data {
        for seed in SEEDS {
            let record = Record::train(&run, &root, source, seed)?;
            println!(
                "{:?} · seed {seed} · selected epoch {} · T {:.6}",
                source.dataset, record.training.selected, record.temperature.parameters.temperature
            );
            study.cases.push(record);
        }
    }
    let lock = study.lock()?;
    study.lock_sha256 = sha256(lock.as_slice())?;
    let path = root.join("selected.json");
    save(&path, &serde_json::from_slice(&lock)?)?;
    ensure!(digest(&run.cli.bin)? == study.worker_sha256);
    study.check_lock(data, Some(&root))?;
    println!("Locked all six fits · {}", study.lock_sha256);
    if include_test {
        for (i, case) in study.cases.iter_mut().enumerate() {
            case.held_out(&run, &root, &data[i / 3])?;
        }
    }
    if measure {
        for (i, source) in data.iter().enumerate() {
            let case = &study.cases[3 * i];
            for batch in serving::BATCHES {
                println!("{:?} · serving batch {batch}", source.dataset);
                study
                    .workloads
                    .push(serving::measure(&run, &root, case, batch)?);
            }
        }
    }
    ensure!(
        digest(&run.cli.bin)? == study.worker_sha256 && digest(&path)? == study.lock_sha256,
        "changed CLI or selection lock"
    );
    study.binding = study.binding()?;
    builds::save(&root.join(FILE), &study)?;
    Ok(root)
}

pub(in crate::compare) fn verified(root: &Path) -> Result<Value> {
    let study: Study = builds::read_bounded(root, FILE, AUDITED, 8 << 20)?;
    let data = [Data::new(Dataset::Spam)?, Data::new(Dataset::Digits)?];
    let local = (root != Path::new(RESULTS)).then_some(root);
    ensure!(
        local.is_some() || study.include_test && study.measure,
        "incomplete publication"
    );
    let report = study.verify(&data, local)?;
    if let Some(dir) = local {
        directory::hosted(dir, &report)?;
    }
    Ok(report)
}

// Keep the hosted native report independently reproducible. The comparison
// uses the exact same locked scores and a separately fitted Python reference.
pub(in crate::compare) fn comparison(root: &Path) -> Result<Value> {
    let study: Study = builds::read_bounded(root, FILE, AUDITED, 8 << 20)?;
    let data = [Data::new(Dataset::Spam)?, Data::new(Dataset::Digits)?];
    ensure!(
        study.include_test && study.measure,
        "incomplete publication"
    );
    let report = study.verify(&data, None)?;
    reference::compare(root, &study, &data, report)
}

pub fn run(args: Args) -> Result<()> {
    let root = if let Some(dir) = args.archive {
        dir
    } else {
        let data = [Data::new(Dataset::Spam)?, Data::new(Dataset::Digits)?];
        collect(&data, args.include_test, args.measure)?
    };
    let report = verified(&root)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print(&report)?;
    }
    Ok(())
}

fn print(report: &Value) -> Result<()> {
    use super::quality::number;
    let peak = |p: &Value| {
        p.as_f64()
            .map_or("unavailable".into(), |b| format!("{:.3}", b / 1_048_576.))
    };
    for row in report["cases"].as_array().context("missing cases")? {
        println!(
            "{} · seed {} · T {:.5} · calibration log loss ↓ {:.6} → {:.6} · fit T wall ↓ {:.2} ms · exit peak ↓ {} MiB",
            row["dataset"].as_str().unwrap(),
            row["seed"],
            number(row, "temperature")?,
            number(&row["calibration"]["raw"], "log_loss")?,
            number(&row["calibration"]["scaled"], "log_loss")?,
            1000. * number(&row["calibrate"], "wall_seconds")?,
            peak(&row["calibrate"]["peak_rss_bytes"])
        );
    }
    for row in report["decisions"]
        .as_array()
        .context("missing decisions")?
    {
        let test = &row["test"];
        println!(
            "{} · test log loss ↓ {:.6} → {:.6} · Brier ↓ {:.6} → {:.6} · {}/3 lower loss · improves: {}",
            row["dataset"].as_str().unwrap(),
            number(&test["raw"], "log_loss")?,
            number(&test["scaled"], "log_loss")?,
            number(&test["raw"], "brier_score")?,
            number(&test["scaled"], "brier_score")?,
            test["wins"],
            test["improves"]
        );
    }
    for row in report["workloads"]
        .as_array()
        .context("missing workloads")?
    {
        println!(
            "{} · batch {} · Raw → Scaled",
            row["dataset"].as_str().unwrap(),
            row["batch_size"]
        );
        for (key, name) in [
            ("p50_us", "p50 µs ↓"),
            ("p95_us", "p95 µs ↓"),
            ("p99_us", "p99 µs ↓"),
            ("rows_per_second", "rows/s ↑"),
            ("load_us", "load µs ↓"),
            ("wall_ms", "wall ms ↓"),
            ("peak_mib", "exit peak MiB ↓"),
        ] {
            let v = &row[key];
            if v.is_null() {
                println!("  {name} unavailable");
            } else {
                println!(
                    "  {name} {:.3} → {:.3} · paired Δ {:+.3}",
                    number(v, "previous")?,
                    number(v, "current")?,
                    number(v, "paired_delta")?
                );
            }
        }
        println!("  Cost flags: {}", row["flags"]);
    }
    Ok(())
}
