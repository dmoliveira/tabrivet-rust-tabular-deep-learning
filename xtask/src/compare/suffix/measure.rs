use super::{
    CLASSES, DATA, Data, FILE, Fit, MODES, Probabilities, QUERIES, Rule, SEEDS, Size, Stream,
    Study, TRACE, TRAIN, Timing, Trace, Training, WEIGHTS, digest, quality, trials,
};
use crate::{
    compare::{Worker, fixtures, invoke, save, seeded_recipe},
    replay::timed,
};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, write::GzEncoder};
use serde_json::Value;
use std::{
    collections::HashMap,
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
};

impl Stream {
    fn pack(scores: &[Probabilities]) -> Self {
        let mut index = HashMap::new();
        let mut values = vec![];
        let rows = scores
            .iter()
            .map(|&p| {
                *index.entry(p.map(f64::to_bits)).or_insert_with(|| {
                    values.push(p);
                    values.len() - 1
                })
            })
            .collect();
        Self { values, rows }
    }
}

fn predictions(values: &[f64]) -> Result<Vec<Probabilities>> {
    ensure!(values.len() == QUERIES * (CLASSES + 1));
    values
        .as_chunks::<{ CLASSES + 1 }>()
        .0
        .iter()
        .map(|row| {
            let p: Probabilities = row[1..].try_into()?;
            ensure!(
                p.iter().all(|v| (0.0..=1.0).contains(v))
                    && (p.iter().sum::<f64>() - 1.).abs() < 1e-5,
                "invalid probability vector"
            );
            let winner = (1..CLASSES).fold(0, |i, j| if p[j] > p[i] { j } else { i });
            ensure!(
                row[0] == winner as f64,
                "exported class disagrees with probabilities"
            );
            Ok(p)
        })
        .collect()
}

fn number(value: &Value, key: &str) -> Result<f64> {
    value[key]
        .as_f64()
        .with_context(|| format!("missing {key}"))
}

fn training(job: &Value, selected: Option<u64>, model: &Path, sha256: String) -> Result<Training> {
    let result = &job["result"];
    Ok(Training {
        selected,
        sha256,
        artifact_bytes: model.metadata()?.len(),
        wall_seconds: number(job, "wall_seconds")?,
        fit_peak_bytes: result["peak_rss_bytes"]
            .as_u64()
            .or_else(|| result["fit_peak_rss_bytes"].as_u64()),
        peak_at_exit_bytes: job["peak_rss_bytes"].as_u64(),
    })
}

pub(super) struct Run {
    pub cli: PathBuf,
    trees: Option<Worker>,
    pub dir: PathBuf,
}

impl Run {
    pub fn new(prefix: &str, cli: PathBuf, trees: Option<Worker>) -> Result<Self> {
        let dir = crate::output_dir(prefix)?;
        println!(
            "Saving fits and validation predictions under {}",
            dir.display()
        );
        for name in ["next.yaml", "train.csv", "validation.csv"] {
            fs::copy(Path::new(DATA).join(name), dir.join(name))?;
        }
        Ok(Self { dir, cli, trees })
    }

    pub fn check_inputs(&self, inputs: &[String]) -> Result<()> {
        ensure!(quality::inputs()? == inputs);
        for (i, name) in ["next.yaml", "train.csv", "validation.csv"]
            .iter()
            .enumerate()
        {
            ensure!(digest(&self.dir.join(name))? == inputs[i]);
        }
        Ok(())
    }

    fn history(&self) -> PathBuf {
        self.dir.join("history.safetensors")
    }

    fn model(&self, seed: u64) -> PathBuf {
        self.dir.join(seed.to_string()).join("best.safetensors")
    }

    pub fn fit_history(&self, size: &Size, rule: &Rule, train_sha: &str) -> Result<Training> {
        let job = timed(
            Command::new(&self.cli)
                .arg("fit-history")
                .arg(self.dir.join("next.yaml"))
                .args([
                    "--order",
                    &rule.order.to_string(),
                    "--max-index-mib",
                    "1",
                    "-o",
                ])
                .arg(self.history()),
            None,
            0,
        )?;
        let r = &job["result"];
        let sha = r["content_sha256"]
            .as_str()
            .context("missing history hash")?;
        let fit = training(&job, None, &self.history(), sha.into())?;
        ensure!(
            r["source"]["training"]["sha256"] == train_sha
                && r["source"]["training"]["rows"] == TRAIN
                && r["order"] == rule.order
                && r["states"] == CLASSES
                && r["contexts"] == size.contexts[..=rule.order].iter().sum::<usize>()
                && r["nonzeros"] == size.nonzeros[..=rule.order].iter().sum::<usize>()
                && r["index_bytes"] == size.packed_bytes(rule.order)
                && r["artifact_bytes"] == fit.artifact_bytes
        );
        save(&self.dir.join("counts.json"), r)?;
        Ok(fit)
    }

    pub fn fit_network(&self, seed: u64, inputs: &[String]) -> Result<(Training, Value)> {
        let recipe = self.dir.join(format!("next-{seed}.yaml"));
        fs::write(&recipe, seeded_recipe(&self.dir.join("next.yaml"), seed)?)?;
        let dir = self.dir.join(seed.to_string());
        let job = timed(
            Command::new(&self.cli)
                .arg("train")
                .arg(recipe)
                .arg("--run")
                .arg(&dir)
                .arg("--quiet"),
            None,
            0,
        )?;
        let r = &job["result"];
        ensure!(
            r["inputs"]["train"]["sha256"] == inputs[1]
                && r["inputs"]["validation"]["sha256"] == inputs[2]
        );
        save(&dir.join("training.json"), r)?;
        let model = self.model(seed);
        let mut info = invoke(Command::new(&self.cli).arg("inspect").arg(&model))?;
        let sha = info["content_sha256"]
            .as_str()
            .context("missing model hash")?;
        let fit = training(&job, r["best"]["epoch"].as_u64(), &model, sha.into())?;
        Ok((fit, info["profile"].take()))
    }

    fn matrices(&self, seed: u64) -> Result<Vec<String>> {
        let mut hashes = vec![];
        for (split, name, n) in [("train", "train", TRAIN), ("validation", "input", QUERIES)] {
            let input = self.dir.join(format!("{split}.csv"));
            let labels = fixtures::labels(&fs::read(&input)?, "next")?;
            ensure!(labels.len() == n);
            hashes.push(fixtures::matrix(
                &self.cli,
                &self.model(seed),
                &input,
                &self.dir.join(format!("{name}.f32")),
                103,
                &labels,
            )?);
        }
        Ok(hashes)
    }

    fn fit_trees(&self, worker: &Worker, seed: u64) -> Result<(Training, Vec<Probabilities>)> {
        let mut job = timed(
            worker
                .command()
                .arg("fit")
                .arg(&self.dir)
                .args(["103", "17", &seed.to_string()]),
            None,
            0,
        )?;
        let model = self.dir.join(format!("trees-{seed}.ubj"));
        fs::rename(self.dir.join("trees.ubj"), &model)?;
        let fit = training(
            &job,
            job["result"]["rounds"].as_u64(),
            &model,
            digest(&model)?,
        )?;
        let scores: Vec<f64> = serde_json::from_value(job["result"]["validation"].take())?;
        Ok((fit, predictions(&scores)?))
    }

    fn score(
        &self,
        seed: u64,
        mode: &str,
        round: Option<usize>,
        study: &Study,
        network: &Training,
    ) -> Result<(Timing, Vec<Probabilities>)> {
        let dir = self.dir.join(seed.to_string());
        let tag = round.map_or_else(|| "quality".into(), |r| format!("round-{r}"));
        let output = dir.join(format!("{mode}-{tag}.csv"));
        self.export(
            seed,
            mode,
            (round.unwrap_or(0), mode),
            &output,
            study,
            network,
        )
    }

    pub fn export(
        &self,
        seed: u64,
        mode: &str,
        (round, side): (usize, &str),
        output: &Path,
        study: &Study,
        network: &Training,
    ) -> Result<(Timing, Vec<Probabilities>)> {
        let query = self.dir.join("validation.csv");
        let mut cmd = Command::new(&self.cli);
        let rule = &study.grid[study.rule];
        if mode == "network" {
            cmd.arg("predict").arg(self.model(seed)).arg(query);
        } else {
            cmd.arg("predict-history")
                .arg(self.history())
                .arg(query)
                .arg("--strength")
                .arg(rule.strength.to_string());
            if mode == "blend" {
                cmd.arg("--network")
                    .arg(self.model(seed))
                    .arg("--weight")
                    .arg(WEIGHTS[study.weight].to_string());
            }
        }
        cmd.arg("--threads")
            .arg(study.threads.to_string())
            .arg("--batch-size")
            .arg(study.batch_size.to_string())
            .arg("-o")
            .arg(output);
        let job = timed(&cmd, None, 0)?;
        let r = &job["result"];
        ensure!(
            r["rows"] == QUERIES
                && r["threads"] == study.threads
                && r["batch_size"] == study.batch_size
        );
        if mode == "network" {
            ensure!(r["model_content_sha256"] == network.sha256);
        } else {
            ensure!(
                r["history_content_sha256"] == study.history.sha256
                    && r["order"] == rule.order
                    && r["strength"] == rule.strength
                    && r["index_bytes"] == study.index_bytes
                    && if mode == "blend" {
                        r["weight"] == WEIGHTS[study.weight]
                            && r["network_content_sha256"] == network.sha256
                    } else {
                        r["weight"] == 1. && r["network_content_sha256"].is_null()
                    }
            );
        }
        // Parsing all exported values and checking every winner is outside the clock.
        let header = std::iter::once("prediction".to_owned())
            .chain((0..CLASSES).map(|i| format!("probability_{i}")));
        ensure!(
            csv::Reader::from_path(output)?.headers()?.iter().eq(header),
            "wrong CSV header"
        );
        let scores = predictions(&fixtures::csv_predictions(output)?)?;
        Ok((
            Timing {
                trial: trials::Trial::new(round, side, &job)?,
                load_seconds: number(r, "load_seconds")?,
                predict_seconds: number(r, "predict_seconds")?,
                probabilities_sha256: quality::hash(&scores),
            },
            scores,
        ))
    }

    fn measure(&self, study: &mut Study, data: &Data, history: &[Probabilities]) -> Result<()> {
        let file = self.dir.join(TRACE);
        let mut trace = GzEncoder::new(
            BufWriter::new(fs::File::create_new(&file)?),
            Compression::fast(),
        );
        let mut profile = None;
        for seed in SEEDS {
            println!("Seed {seed} · fitting and checking validation predictions");
            let (network, fitted) = self.fit_network(seed, &study.inputs_sha256)?;
            ensure!(
                fitted["model"]["width"] == 32
                    && *profile.get_or_insert_with(|| fitted.clone()) == fitted
            );
            let (_, net) = self.score(seed, "network", None, study, &network)?;
            let sweep = data.sweep(&net, history)?;
            let mut fit = Fit {
                seed,
                network,
                sweep,
                tree: None,
                tree_quality: None,
            };
            let mut record = Trace {
                seed,
                network: Stream::pack(&net),
                tree: None,
            };
            if let Some(worker) = &self.trees {
                if study.matrices_sha256.is_empty() {
                    study.matrices_sha256 = self.matrices(seed)?;
                }
                let (tree, scores) = self.fit_trees(worker, seed)?;
                fit.tree_quality = Some(data.score(&scores, Some(&net), 1e-5)?);
                fit.tree = Some(tree);
                record.tree = Some(Stream::pack(&scores));
            }
            serde_json::to_writer(&mut trace, &record)?;
            trace.write_all(b"\n")?;
            study.fits.push(fit);
        }
        trace.finish()?.flush()?;
        study.trace_sha256 = digest(&file)?;
        study.weight = study.choose_weight()?;
        for fit in &study.fits {
            let (mixed, _) = self.score(fit.seed, "blend", None, study, &fit.network)?;
            ensure!(
                mixed.probabilities_sha256 == fit.sweep[study.weight].probabilities_sha256,
                "blend differs from independent prediction for seed {}",
                fit.seed
            );
        }
        println!("Timing three modes · one excluded warm-up each and six balanced rounds");
        for (round, mode) in trials::schedule(&MODES) {
            // Separate the excluded warm-ups from the untimed quality exports.
            let (sample, _) =
                self.score(SEEDS[0], mode, Some(round), study, &study.fits[0].network)?;
            ensure!(
                sample.probabilities_sha256 == study.timing_hash(mode)?,
                "unexpected {mode} output in round {round}"
            );
            if round > 0 {
                study.timings.push(sample);
            }
        }
        Ok(())
    }
}

pub(super) fn run(library: Option<&Path>) -> Result<PathBuf> {
    let run = Run::new(
        "suffix.",
        crate::build("tabrivet", true)?,
        library.map(Worker::trees).transpose()?,
    )?;
    let dir = &run.dir;
    let hashes = || -> Result<_> {
        Ok((
            digest(&run.cli)?,
            run.trees.as_ref().map(|w| digest(&w.bin)).transpose()?,
            library.map(digest).transpose()?,
        ))
    };
    let initial = hashes()?;
    let inputs = quality::inputs()?;
    let data = Data::read()?;
    let (grid, rule, predictions) = data.grid()?;
    let history = run.fit_history(&data.size, &grid[rule], &inputs[1])?;
    let mut study = Study {
        cli_sha256: initial.0.clone(),
        tree_worker_sha256: initial.1.clone(),
        xgboost_3_4_1_sha256: initial.2.clone(),
        inputs_sha256: inputs,
        matrices_sha256: vec![],
        trace_sha256: String::new(),
        index_bytes: data.size.packed_bytes(grid[rule].order),
        size: data.size.clone(),
        history,
        grid,
        rule,
        fits: vec![],
        weights: WEIGHTS,
        weight: 0,
        batch_size: 512,
        threads: 4,
        timings: vec![],
    };
    run.measure(&mut study, &data, &predictions)?;
    ensure!(
        initial == hashes()?,
        "worker or library changed during the run"
    );
    run.check_inputs(&study.inputs_sha256)?;
    save(&dir.join(FILE), &serde_json::to_value(study)?)?;
    Ok(run.dir)
}
