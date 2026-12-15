use super::{
    Case, Dataset, FILE, Fit, MODES, RAW, SEEDS, SETS, Sample, Study, Training, digest, evaluate,
    fixtures, hash_row, trials, winner,
};
use crate::{
    compare::{Worker, classifier_recipe, invoke, save},
    replay::timed,
};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, write::GzEncoder};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
};

// Every request writes a new file. Validate its entire ordered output outside
// the timed process; neither the tree library nor these buffers affect its RSS.
fn prediction_hash(path: &Path, set: Dataset) -> Result<String> {
    let values = fixtures::csv_predictions(path)?;
    let mut hash = Sha256::new();
    ensure!(values.len() == set.queries * (set.classes + 1));
    for row in values.chunks_exact(set.classes + 1) {
        ensure!(row[0] == winner(&row[1..]) as f64);
        hash_row(&mut hash, row[0] as usize, &row[1..]);
    }
    Ok(hex::encode(hash.finalize()))
}

fn training(job: &Value, epoch: &Value, sha256: String) -> Result<Training> {
    Ok(Training {
        epoch: epoch.as_u64().context("missing stopping point")?,
        sha256,
        wall_seconds: job["wall_seconds"].as_f64().context("missing fit time")?,
        peak_bytes: job["peak_rss_bytes"]
            .as_u64()
            .or_else(|| job["result"]["fit_peak_rss_bytes"].as_u64()),
    })
}

pub(super) struct Run<'a> {
    pub cli: &'a Path,
    pub worker: &'a Path,
    pub trees: Option<&'a Worker>,
    pub set: Dataset,
    pub dir: PathBuf,
}

impl Run<'_> {
    fn query(&self) -> PathBuf {
        self.dir.join(format!("{}.csv", self.set.split))
    }

    pub(super) fn sample(
        &self,
        seed: u64,
        mode: &str,
        prefix: &str,
        round: usize,
        model: &str,
    ) -> Result<Sample> {
        let run = self.dir.join(seed.to_string());
        let output = run.join(format!("{prefix}-{mode}.csv"));
        // The precision comparison always asks three neighbors on every row.
        let (rule, precision) = match mode {
            "f32" | "int8" => ("all", mode),
            _ => (mode, "f32"),
        };
        let job = self.worker_job(&run, &output, rule, precision, model)?;
        let time = |key: &str| {
            job["result"][key]
                .as_f64()
                .with_context(|| format!("missing {key}"))
        };
        Ok(Sample {
            trial: trials::Trial::new(round, mode, &job)?,
            load_seconds: time("load_seconds")?,
            index_seconds: time("index_seconds")?,
            predict_seconds: time("predict_seconds")?,
            predictions_sha256: prediction_hash(&output, self.set)?,
        })
    }

    pub(super) fn worker_job(
        &self,
        run: &Path,
        output: &Path,
        rule: &str,
        precision: &str,
        model: &str,
    ) -> Result<Value> {
        let job = timed(
            Command::new(self.worker)
                .arg(run.join("best.safetensors"))
                .arg(self.dir.join("train.csv"))
                .arg(self.query())
                .arg(output)
                .arg(rule)
                .args(["--index-precision", precision]),
            None,
            0,
        )?;
        let result = &job["result"];
        let n = if rule == "network" { 0 } else { self.set.train };
        ensure!(
            result["mode"] == rule
                && result["rows"] == self.set.queries
                && result["model_content_sha256"] == model
                && result["batch_size"] == 512
                && result["threads"] == 4
                && result["reference_rows"] == n
                && result["index_bytes"] == n * if precision == "int8" { 105 } else { 393 }
                && if n == 0 {
                    result["reference_sha256"].is_null() && result["index_precision"].is_null()
                } else {
                    result["index_precision"] == precision
                        && result["reference_sha256"] == digest(&self.dir.join("train.csv"))?
                },
            "inconsistent {rule} worker"
        );
        Ok(job)
    }

    fn tree(&self, seed: u64, worker: &Worker) -> Result<(Training, Vec<f64>)> {
        let mut job = timed(
            worker.command().arg("fit").arg(&self.dir).args([
                self.set.width.to_string(),
                self.set.classes.to_string(),
                seed.to_string(),
            ]),
            None,
            0,
        )?;
        let path = self.dir.join(format!("trees-{seed}.ubj"));
        fs::rename(self.dir.join("trees.ubj"), &path)?;
        let fit = training(&job, &job["result"]["rounds"], digest(&path)?)?;
        let values: Vec<f64> = serde_json::from_value(job["result"][self.set.split].take())?;
        ensure!(values.len() == self.set.queries * (self.set.classes + 1));
        Ok((fit, values))
    }

    pub(super) fn export_hits(
        &self,
        run: &Path,
        path: &Path,
        k: usize,
        precision: &str,
        model: &str,
    ) -> Result<()> {
        let report = invoke(
            Command::new(self.cli)
                .arg("neighbors-batch")
                .arg(run.join("best.safetensors"))
                .arg(self.dir.join("train.csv"))
                .arg("--query")
                .arg(self.query())
                .args([
                    "--threads",
                    "4",
                    "--top-k",
                    &k.to_string(),
                    "--index-precision",
                    precision,
                    "--batch-size",
                    "512",
                    "-o",
                ])
                .arg(path),
        )?;
        ensure!(
            report["rows"] == self.set.queries * k
                && report["model_content_sha256"] == model
                && report["catalog_rows"] == self.set.train
                && report["query_rows"] == self.set.queries
                && report["index_precision"] == precision
                && report["index_bytes"]
                    == self.set.train * if precision == "int8" { 104 } else { 392 }
        );
        Ok(())
    }

    pub(super) fn fit(&self, seed: u64, inputs: &[String]) -> Result<(Training, Value)> {
        let recipe = self.dir.join(format!("classifier-{seed}.yaml"));
        fs::write(&recipe, classifier_recipe(&self.set.source(), seed)?)?;
        let run = self.dir.join(seed.to_string());
        let job = timed(
            Command::new(self.cli)
                .arg("train")
                .arg(recipe)
                .arg("--run")
                .arg(&run)
                .arg("--quiet"),
            None,
            0,
        )?;
        let result = &job["result"];
        save(&run.join("training.json"), result)?;
        ensure!(
            result["inputs"]["train"]["sha256"] == inputs[1]
                && result["inputs"]["validation"]["sha256"] == inputs[2]
        );
        let mut meta = invoke(
            Command::new(self.cli)
                .arg("inspect")
                .arg(run.join("best.safetensors")),
        )?;
        let hash = meta["content_sha256"]
            .as_str()
            .context("missing model digest")?;
        let network = training(&job, &result["best"]["epoch"], hash.to_owned())?;
        ensure!(
            meta["profile"]["model"]["width"] == 96,
            "unexpected embedding width"
        );
        Ok((network, meta["profile"].take()))
    }

    pub(super) fn timings(
        &self,
        modes: &'static [&'static str],
        model: &str,
        digests: &[&str],
    ) -> Result<Vec<Sample>> {
        ensure!(modes.len() == digests.len());
        let mut timings = vec![];
        for (round, mode) in trials::schedule(modes) {
            let sample = self.sample(SEEDS[0], mode, &format!("round-{round}"), round, model)?;
            let i = modes
                .iter()
                .position(|&m| m == mode)
                .context("unknown mode")?;
            ensure!(
                sample.predictions_sha256 == digests[i],
                "different {mode} prediction in round {round}"
            );
            if round > 0 {
                timings.push(sample);
            }
        }
        Ok(timings)
    }

    fn measure(&self, trace: &mut impl Write) -> Result<Case> {
        let set = self.set;
        let inputs = set.inputs()?;
        fs::create_dir(&self.dir)?;
        let mut splits = vec![("train", "train"), ("validation", "input")];
        if set.split == "test" {
            splits.push(("test", "test"));
        }
        for &(split, _) in &splits {
            let name = format!("{split}.csv");
            fs::copy(set.source().join(&name), self.dir.join(&name))?;
        }
        let mut matrices = vec![];
        let mut profile = Value::Null;
        let mut fits = vec![];
        for seed in SEEDS {
            let run = self.dir.join(seed.to_string());
            let model = run.join("best.safetensors");
            let (network, fitted) = self.fit(seed, &inputs)?;
            let hash = &network.sha256;
            if seed == SEEDS[0] {
                profile = fitted.clone();
                if self.trees.is_some() {
                    for &(split, name) in &splits {
                        let input = self.dir.join(format!("{split}.csv"));
                        let y = fixtures::labels(&fs::read(&input)?, "class")?;
                        ensure!(y.len() == set.labels(split)?.len());
                        matrices.push(fixtures::matrix(
                            self.cli,
                            &model,
                            &input,
                            &self.dir.join(format!("{name}.f32")),
                            set.width,
                            &y,
                        )?);
                    }
                }
            }
            ensure!(
                !profile.is_null() && fitted == profile,
                "different fitted features"
            );
            let trees = self.trees.map(|w| self.tree(seed, w)).transpose()?;
            let samples = MODES.map(|mode| self.sample(seed, mode, "quality", 0, hash));
            let mut observed = vec![];
            for sample in samples {
                observed.push(sample?.predictions_sha256);
            }
            let hits = run.join("hits.csv");
            self.export_hits(&run, &hits, 3, "f32", hash)?;
            let rows = super::observations(
                set,
                &run.join("quality-network.csv"),
                &hits,
                trees.as_ref().map(|(_, values)| values.as_slice()),
            )?;
            let results = evaluate(set, trees.is_some(), &rows)?;
            for (r, sha) in results.iter().zip(observed) {
                ensure!(
                    r.predictions_sha256 == sha,
                    "{} seed {seed}: rule differs from export",
                    set.name
                );
            }
            for row in rows {
                serde_json::to_writer(&mut *trace, &row)?;
                trace.write_all(b"\n")?;
            }
            fits.push(Fit {
                seed,
                network,
                tree: trees.map(|(t, _)| t),
                results,
            });
        }
        let digests = fits[0].results[..3]
            .iter()
            .map(|r| r.predictions_sha256.as_str())
            .collect::<Vec<_>>();
        let timings = self.timings(&MODES, &fits[0].network.sha256, &digests)?;
        for (i, &(split, _)) in splits.iter().enumerate() {
            ensure!(digest(&self.dir.join(format!("{split}.csv")))? == inputs[i + 1]);
        }
        Ok(Case {
            dataset: set.name.into(),
            split: set.split.into(),
            queries: set.queries,
            index_bytes: set.train * 393,
            inputs_sha256: inputs,
            matrices_sha256: matrices,
            fits,
            timings,
        })
    }
}

pub(super) fn run(library: Option<&Path>) -> Result<PathBuf> {
    let cli = crate::build("tabrivet", true)?;
    let worker = crate::artifact("neighbor_votes", &["--release", "--no-default-features"])?;
    let trees = library.map(Worker::trees).transpose()?;
    let hashes = || -> Result<_> {
        Ok((
            digest(&cli)?,
            digest(&worker)?,
            trees.as_ref().map(|w| digest(&w.bin)).transpose()?,
            library.map(digest).transpose()?,
        ))
    };
    let initial = hashes()?;
    let dir = crate::output_dir("neighbor-votes.")?;
    println!(
        "Saving fits, matches and predictions under {}",
        dir.display()
    );
    let mut trace = GzEncoder::new(
        BufWriter::new(fs::File::create_new(dir.join(RAW))?),
        Compression::fast(),
    );
    let mut cases = vec![];
    for set in SETS {
        let run = Run {
            cli: &cli,
            worker: &worker,
            trees: trees.as_ref(),
            set,
            dir: dir.join(set.name),
        };
        cases.push(run.measure(&mut trace)?);
    }
    trace.finish()?.flush()?;
    ensure!(
        hashes()? == initial,
        "worker or library changed during measurement"
    );
    let (trainer_sha256, worker_sha256, tree_worker_sha256, xgboost_3_4_1_sha256) = initial;
    let study = Study {
        trainer_sha256,
        worker_sha256,
        tree_worker_sha256,
        xgboost_3_4_1_sha256,
        trace_sha256: digest(&dir.join(RAW))?,
        cases,
    };
    save(&dir.join(FILE), &serde_json::to_value(study)?)?;
    Ok(dir)
}
