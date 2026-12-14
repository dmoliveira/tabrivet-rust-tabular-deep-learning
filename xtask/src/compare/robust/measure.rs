use super::{CALLS, Case, Fit, LossGrid, Protocol, Raw, SEEDS, SETS, Scale, Study, alter, labels};
use crate::{
    compare::{WARMUP, Worker, digest, invoke, save},
    replay::timed,
};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, write::GzEncoder};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
    process::Command,
};

// There is just one fitted preprocessing profile per grid. Export it
// once, then feed the exact same feature bytes to both response workers.
fn matrix(
    cli: &Path,
    model: &Path,
    input: &Path,
    output: &Path,
    width: usize,
    y: &[f32],
) -> Result<String> {
    let table = output.with_extension("features.csv");
    let report = invoke(
        Command::new(cli)
            .arg("transform")
            .arg(model)
            .arg(input)
            .arg("-o")
            .arg(&table),
    )?;
    ensure!(
        report["rows"] == y.len() && report["dimensions"] == width,
        "unexpected transform dimensions"
    );
    let mut file = BufWriter::new(fs::File::create_new(output)?);
    let mut count = 0;
    for record in csv::Reader::from_path(table)?.records() {
        let row = record?;
        ensure!(row.len() == width, "missing input channels");
        for value in &row {
            file.write_all(&value.parse::<f32>()?.to_le_bytes())?;
        }
        count += 1;
    }
    file.flush()?;
    ensure!(count == y.len(), "incomplete matrix");
    let mut labels = BufWriter::new(fs::File::create_new(input.with_extension("labels"))?);
    for value in y {
        labels.write_all(&value.to_le_bytes())?;
    }
    labels.flush()?;
    digest(output)
}

struct Model<'a> {
    worker: &'a Worker,
    path: &'a Path,
    hash: String,
    epoch: usize,
    seed: u64,
    method: &'static str,
    fit_seconds: f64,
    tree_fit_peak_bytes: Option<u64>,
}

impl Model<'_> {
    fn response(
        &self,
        dir: &Path,
        width: usize,
        labels: &[f32],
        raw: &mut impl Write,
    ) -> Result<Fit> {
        let mut cmd = self.worker.command();
        if self.worker.library.is_some() {
            cmd.arg("time");
        } else {
            cmd.arg("--transformed");
        }
        cmd.arg(self.path).arg(dir.join("input.f32")).args([
            width.to_string(),
            labels.len().to_string(),
            "0".into(),
            "1".into(),
            WARMUP.to_string(),
            CALLS.to_string(),
        ]);
        let mut job = timed(&cmd, None, 0)?;
        let result = &mut job["result"];
        let mut sample = Raw {
            model_sha256: self.hash.clone(),
            predictions: serde_json::from_value(result["predictions"].take())?,
            wall_ns: result["wall_ns"].as_u64().context("missing wall clock")?,
            ns: serde_json::from_value(result["ns"].take())?,
        };
        serde_json::to_writer(&mut *raw, &sample)?;
        raw.write_all(b"\n")?;
        let summary = sample.summary(labels)?;
        Ok(Fit {
            method: self.method.into(),
            seed: self.seed,
            epoch_or_round: self.epoch,
            model_sha256: self.hash.clone(),
            fit_seconds: self.fit_seconds,
            tree_fit_peak_bytes: self.tree_fit_peak_bytes,
            summary,
            peak_bytes: job["peak_rss_bytes"].as_u64(),
        })
    }
}

struct Workers<'a> {
    losses: &'static LossGrid,
    cli: &'a Path,
    rust: Worker,
    trees: Option<Worker>,
}

impl Workers<'_> {
    fn case(
        &self,
        out: &Path,
        set: usize,
        changed: bool,
        mode: Scale,
        raw: &mut impl Write,
    ) -> Result<Case> {
        let (name, target, n, m, width) = SETS[set];
        let base = Path::new("examples").join(name);
        let dir = out.join(format!(
            "{name}-{}{}",
            if changed { "slips" } else { "original" },
            if mode == Scale::Robust { "-robust" } else { "" }
        ));
        fs::create_dir(&dir)?;
        let recipe = dir.join("regression.yaml");
        let train = dir.join("train.csv");
        let validation = dir.join("validation.csv");
        fs::write(&recipe, mode.recipe(&base)?)?;
        fs::copy(base.join("validation.csv"), &validation)?;
        if changed {
            fs::write(&train, alter(&base.join("train.csv"), target)?)?;
        } else {
            fs::copy(base.join("train.csv"), &train)?;
        }
        let y = labels(&fs::read(&train)?, target)?;
        let v = labels(&fs::read(&validation)?, target)?;
        ensure!(y.len() == n && v.len() == m, "different split");
        let grid = dir.join("grid");
        let job = timed(
            Command::new(self.cli)
                .arg("tune")
                .arg(&recipe)
                .args(["--grid", self.losses.path, "--run"])
                .arg(&grid),
            None,
            0,
        )?;
        let report = &job["result"];
        let train_sha256 = digest(&train)?;
        let validation_sha256 = digest(&validation)?;
        ensure!(
            report["metric"] == "rmse"
                && report["inputs"]["train"]["sha256"] == train_sha256
                && report["inputs"]["validation"]["sha256"] == validation_sha256,
            "different inputs"
        );
        let board = report["leaderboard"].as_array().context("missing grid")?;
        ensure!(
            board.len() == self.losses.thresholds.len()
                && report["selected_model"] == board[0]["runs"][0]["model"],
            "wrong grid size or seed"
        );
        let selected = board[0]["number"]
            .as_u64()
            .context("missing winning trial")? as usize
            - 1;
        let first = Path::new(report["selected_model"].as_str().context("missing model")?);
        let reference = invoke(Command::new(self.cli).arg("inspect").arg(first))?;
        let profile = &reference["profile"];
        let check = invoke(Command::new(self.cli).arg("check").arg(&recipe))?;
        ensure!(
            check["profile"] == *profile && check["inputs"] == report["inputs"],
            "input check disagrees with selected model"
        );
        let quartiles = if mode == Scale::Robust {
            let q = &check["target_quartiles"];
            ensure!(q["spill_bytes"] == 0, "unexpected spill for small table");
            Some(serde_json::from_value(serde_json::json!([
                q["q1"],
                q["median"],
                q["q3"]
            ]))?)
        } else {
            None
        };
        let matrix_sha256 = [
            matrix(self.cli, first, &train, &dir.join("train.f32"), width, &y)?,
            matrix(
                self.cli,
                first,
                &validation,
                &dir.join("input.f32"),
                width,
                &v,
            )?,
        ];
        let scale = |key: &str| {
            profile["target"][key]
                .as_f64()
                .context("missing target scale")
        };
        let divisor = scale("std")?;
        let mut fits = Vec::new();
        for (j, value) in self.losses.thresholds.into_iter().enumerate() {
            let trial = board
                .iter()
                .find(|r| r["number"] == j + 1)
                .context("missing loss")?;
            ensure!(
                trial["training"][self.losses.field] == serde_json::to_value(value)?
                    && trial["target_scaling"] == mode.name()
                    && trial["training"]["threads"] == 1
                    && trial["training"]["seed"] == SEEDS[0],
                "different grid"
            );
            if let Some(v) = value {
                let (delta, cutoff) = if self.losses.field == "huber_delta" {
                    (v, v * divisor)
                } else {
                    (v / divisor, v)
                };
                ensure!(
                    trial["huber"]["delta"] == delta && trial["huber"]["cutoff"] == cutoff,
                    "wrong Huber threshold or units"
                );
            } else {
                ensure!(trial.get("huber").is_none(), "expected squared error");
            }
            for (k, seed) in SEEDS.into_iter().enumerate() {
                let run = &trial["runs"][k];
                let path = Path::new(run["model"].as_str().context("missing model path")?);
                let meta = invoke(Command::new(self.cli).arg("inspect").arg(path))?;
                ensure!(
                    run["seed"] == seed && meta["profile"] == *profile,
                    "different seed or preprocessing"
                );
                let model = Model {
                    worker: &self.rust,
                    path,
                    seed,
                    method: self.losses.names[j],
                    fit_seconds: run["elapsed_seconds"]
                        .as_f64()
                        .context("missing fit time")?,
                    tree_fit_peak_bytes: None,
                    epoch: run["best_epoch"].as_u64().context("missing epoch")? as usize,
                    hash: meta["content_sha256"]
                        .as_str()
                        .context("missing model digest")?
                        .into(),
                };
                let fit = model.response(&dir, width, &v, raw)?;
                ensure!(
                    run["score"] == fit.summary.rmse
                        && run["metrics"]["mae"] == fit.summary.mae
                        && (run["metrics"]["r2"].as_f64().context("missing R²")? - fit.summary.r2)
                            .abs()
                            < 1e-10,
                    "encoded scoring disagrees with validation: {name} {} seed {seed}, RMSE {} vs {}",
                    self.losses.names[j],
                    run["score"],
                    fit.summary.rmse
                );
                fits.push(fit);
            }
        }
        // A label transform belongs to the neural network only. Both scales
        // have the same encoded matrices and raw labels for the tree worker.
        if mode == Scale::Standard
            && let Some(worker) = &self.trees
        {
            for seed in SEEDS {
                let job = timed(
                    worker.command().arg("fit").arg(&dir).args([
                        width.to_string(),
                        "0".into(),
                        seed.to_string(),
                    ]),
                    None,
                    0,
                )?;
                let result = &job["result"];
                let path = dir.join(format!("trees-{seed}.ubj"));
                fs::rename(dir.join("trees.ubj"), &path)?;
                let model = Model {
                    worker,
                    path: &path,
                    seed,
                    method: "XGBoost",
                    fit_seconds: job["wall_seconds"].as_f64().context("missing fit time")?,
                    tree_fit_peak_bytes: job["peak_rss_bytes"]
                        .as_u64()
                        .or_else(|| result["fit_peak_rss_bytes"].as_u64()),
                    hash: digest(&path)?,
                    epoch: result["rounds"].as_u64().context("missing trees")? as usize,
                };
                let fit = model.response(&dir, width, &v, raw)?;
                let scores = super::fixtures::score(
                    &v,
                    &serde_json::from_value::<Vec<f64>>(result["validation"].clone())?,
                    0,
                )?;
                ensure!(
                    scores["rmse"] == fit.summary.rmse && scores["mae"] == fit.summary.mae,
                    "tree scores changed after load"
                );
                fits.push(fit);
            }
        }
        Ok(Case {
            dataset: name.into(),
            changed: if changed { n / 20 } else { 0 },
            recipe_sha256: digest(&recipe)?,
            train_sha256,
            validation_sha256,
            matrix_sha256,
            target_scaling: mode,
            center: scale("mean")?,
            divisor,
            quartiles,
            grid_wall_seconds: job["wall_seconds"].as_f64().context("missing grid time")?,
            grid_peak_bytes: job["peak_rss_bytes"].as_u64(),
            selected,
            fits,
        })
    }
}

pub(super) fn run(library: Option<&Path>, protocol: &Protocol) -> Result<std::path::PathBuf> {
    let cli = crate::build("tabrivet", true)?;
    let workers = Workers {
        losses: protocol.grid,
        cli: &cli,
        rust: Worker::rust(
            "TabRivet",
            crate::artifact("response", &["--release", "--no-default-features"])?,
        ),
        trees: library.map(Worker::trees).transpose()?,
    };
    let hashes = || -> Result<_> {
        Ok((
            digest(&cli)?,
            digest(&workers.rust.bin)?,
            digest(Path::new(protocol.grid.path))?,
            library.map(digest).transpose()?,
        ))
    };
    let initial = hashes()?;
    let dir = crate::output_dir(protocol.prefix)?;
    println!(
        "Saving grids, input matrices and response samples in {}",
        dir.display()
    );
    let mut raw = GzEncoder::new(
        BufWriter::new(fs::File::create_new(dir.join(protocol.raw))?),
        Compression::fast(),
    );
    let mut cases = vec![];
    for set in 0..SETS.len() {
        for altered in [false, true] {
            for &mode in protocol.scales {
                cases.push(workers.case(&dir, set, altered, mode, &mut raw)?);
            }
        }
    }
    raw.finish()?.flush()?;
    ensure!(hashes()? == initial, "changed worker, grid or library");
    let (cli_sha256, response_sha256, grid_sha256, xgboost_3_4_1_sha256) = initial;
    let study = Study {
        cli_sha256,
        response_sha256,
        grid_sha256,
        xgboost_3_4_1_sha256,
        samples_sha256: digest(&dir.join(protocol.raw))?,
        cases,
    };
    save(&dir.join(protocol.file), &serde_json::to_value(study)?)?;
    Ok(dir)
}
