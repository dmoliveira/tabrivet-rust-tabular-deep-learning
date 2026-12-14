use super::{
    Calibration, Dataset, Model, REPLAYS, Report, SEEDS, Sample, Study, TASKS, Trial,
    artifacts::{replay, sidecar},
    digest, inputs, schedule,
};
use crate::{
    compare::{classifier_recipe, invoke, save},
    replay::timed,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
};

fn sample(job: &Value, stats: &Value, key: &str) -> Result<Sample> {
    let s = Sample {
        elapsed_seconds: stats[key].as_f64().context("missing operation time")?,
        wall_seconds: job["wall_seconds"]
            .as_f64()
            .context("missing process time")?,
        peak_rss_bytes: stats["peak_rss_bytes"].as_u64(),
        peak_at_exit_bytes: if cfg!(any(target_os = "macos", target_os = "linux")) {
            job["peak_rss_bytes"].as_u64()
        } else {
            None
        },
    };
    s.check()?;
    Ok(s)
}

struct Worker<'a> {
    bin: &'a Path,
    previous: Option<&'a Path>,
    dir: &'a Path,
    data: &'a Path,
    classes: usize,
}

impl Worker<'_> {
    fn model(&self) -> PathBuf {
        self.dir.join("best.safetensors")
    }
    fn sidecar(&self) -> PathBuf {
        sidecar(self.dir, 0)
    }

    fn fit(
        &self,
        csv: &Path,
        repeats: usize,
        rounds: usize,
        model_sha: &str,
    ) -> Result<Calibration> {
        let mut samples = Vec::new();
        let mut reference = None;
        let split = digest(csv)?;
        for i in 0..rounds {
            let sidecar = sidecar(self.dir, repeats * rounds + i);
            let mut cmd = Command::new(self.bin);
            cmd.arg("temperature")
                .arg(self.model())
                .arg(csv)
                .arg("-o")
                .arg(&sidecar);
            let job = timed(&cmd, None, 0)?;
            let r = &job["result"];
            let p = &r["temperature"]["parameters"];
            ensure!(
                p["model_sha256"] == model_sha
                    && p["calibration_sha256"] == split
                    && p["rows"] == r["fit"]["rows"],
                "calibration input or model mismatch"
            );
            let mut fit = r["fit"].clone();
            fit["temperature"] = p["temperature"].clone();
            fit["sidecar_sha256"] = digest(&sidecar)?.into();
            ensure!(
                reference.get_or_insert_with(|| fit.clone()) == &fit,
                "fit changed across trials"
            );
            samples.push(sample(&job, r, "elapsed_seconds")?);
        }
        let mut fit = reference.context("no temperature fits")?;
        fit["samples"] = json!(samples);
        Ok(serde_json::from_value(fit)?)
    }

    fn score(&self, method: &str) -> Result<()> {
        let command = |verb: &str| -> Result<Command> {
            let bin = if method == "previous" {
                self.previous.context("missing control CLI")?
            } else {
                self.bin
            };
            let mut cmd = Command::new(bin);
            cmd.arg(verb)
                .arg(self.model())
                .arg(self.data.join("test.csv"));
            if method == "scaled" {
                cmd.arg("--temperature").arg(self.sidecar());
            }
            Ok(cmd)
        };
        let report = invoke(command("evaluate")?.arg("--detailed"))?;
        save(&self.dir.join(format!("{method}.json")), &report)?;
        let path = self.dir.join(format!("{method}.csv"));
        let result = invoke(
            command("predict")?
                .arg("--top-k")
                .arg(self.classes.to_string())
                .arg("-o")
                .arg(&path),
        )?;
        ensure!(
            result["rows"] == report["rows"],
            "inconsistent prediction count"
        );
        Ok(())
    }

    fn quality(&self, seed: u64, train: &Value) -> Result<Model> {
        let metadata = invoke(Command::new(self.bin).arg("inspect").arg(self.model()))?;
        let content_sha256 = metadata["content_sha256"]
            .as_str()
            .context("model digest")?;
        let primary = seed == SEEDS[0];
        let calibration = self.fit(
            &self.data.join("calibration.csv"),
            0,
            if primary { 6 } else { 1 },
            content_sha256,
        )?;
        self.score("original")?;
        self.score("scaled")?;
        if self.previous.is_some() {
            self.score("previous")?;
        }
        let (original, scaled, example) = super::artifacts::scores(
            self.dir,
            self.previous.is_some(),
            calibration.temperature,
            primary,
        )?;
        Ok(Model {
            seed,
            content_sha256: content_sha256.into(),
            calibration,
            original,
            scaled,
            example,
            epoch: train["best"]["epoch"]
                .as_u64()
                .context("missing best epoch")? as usize,
        })
    }

    fn trials(&self, passes: usize) -> Result<Vec<Trial>> {
        let mut trials = Vec::new();
        for (round, batch, method) in schedule(self.previous.is_some()) {
            let bin = if method == "previous" {
                self.previous.context("missing control CLI")?
            } else {
                self.bin
            };
            let mut cmd = Command::new(bin);
            cmd.arg("benchmark")
                .arg(self.model())
                .arg(self.data.join("test.csv"))
                .arg("--batch-size")
                .arg(batch.to_string())
                .arg("--passes")
                .arg(passes.to_string());
            if method == "scaled" {
                cmd.arg("--temperature").arg(self.sidecar());
            }
            let job = timed(&cmd, None, 0)?;
            let r = &job["result"];
            ensure!(
                r["engine"] == "rust"
                    && r["threads"] == 1
                    && r["device"] == "cpu"
                    && r["temperature"].is_number() == (method == "scaled"),
                "unexpected inference settings"
            );
            let mut trial = r["timings"].clone();
            trial["round"] = round.into();
            trial["method"] = method.into();
            trial["temperature"] = r["temperature"].as_f64().unwrap_or(1.).into();
            trial["sample"] = json!(sample(&job, &trial, "seconds")?);
            trials.push(serde_json::from_value(trial)?);
        }
        Ok(trials)
    }

    // Synthetic stress input, used only to exercise spill, never as evidence of quality.
    fn replays(&self, hash: &str) -> Result<Vec<Calibration>> {
        let bytes = fs::read(self.data.join("calibration.csv"))?;
        let mut fits = Vec::new();
        for times in REPLAYS {
            let path = self.dir.join(format!("replay-{times}.csv"));
            let mut file = BufWriter::new(File::create_new(&path)?);
            for chunk in replay(&bytes, times)? {
                file.write_all(chunk)?;
            }
            file.flush()?;
            drop(file);
            fits.push(self.fit(&path, times, 3, hash)?);
        }
        Ok(fits)
    }
}

// Independent probability-space identity for these finite, positive CSVs:
// softmax(z/T) = normalize(softmax(z)^(1/T)). Compare all classes in order.
pub(super) fn compare(
    raw: &Path,
    adjusted: &Path,
    report: &Report,
    t: f64,
    primary: bool,
) -> Result<Option<Vec<f64>>> {
    let mut left = csv::Reader::from_path(raw)?.into_records();
    let mut right = csv::Reader::from_path(adjusted)?.into_records();
    let n = report.hits.len();
    let mut example = None;
    let mut p = vec![0.0_f64; n];
    let mut expected = Vec::with_capacity(n);
    for i in 0..*report.hits.last().context("missing hits")? {
        let a = left.next().context("missing original row")??;
        let b = right.next().context("missing adjusted row")??;
        ensure!(
            a.len() == 2 * n && b.len() == 2 * n,
            "wrong number of ranks"
        );
        p.fill(0.);
        expected.clear();
        let mut last = 1.;
        for j in (0..2 * n).step_by(2) {
            let class: usize = a[j].parse()?;
            ensure!(
                class < n && a[j] == b[j] && p[class] == 0.,
                "changed or repeated class ID"
            );
            p[class] = a[j + 1].parse()?;
            ensure!(
                p[class] > 0. && p[class] <= last,
                "expected ranked positive probabilities on row {}",
                i + 1
            );
            last = p[class];
            expected.push(p[class].powf(t.recip()));
        }
        let sum = expected.iter().sum::<f64>();
        ensure!(
            (p.iter().sum::<f64>() - 1.).abs() < 1e-12,
            "unnormalized probabilities"
        );
        for (rank, value) in expected.iter().enumerate() {
            let observed = b[rank * 2 + 1].parse::<f64>()?;
            ensure!(
                (0.0..=1.).contains(&observed) && (observed - value / sum).abs() < 1e-12,
                "probability mismatch on row {}",
                i + 1
            );
        }
        if n == 26 && primary && i == 11 {
            example = Some(p.clone());
        }
    }
    ensure!(
        left.next().is_none() && right.next().is_none(),
        "extra predictions"
    );
    Ok(example)
}

pub(super) fn study(bin: &Path, previous: Option<&Path>) -> Result<PathBuf> {
    let out = crate::output_dir("confidence.")?;
    println!("Confidence study: {}", out.display());
    let mut study = Study {
        worker_sha256: digest(bin)?,
        previous_sha256: previous.map(digest).transpose()?,
        datasets: vec![],
    };
    for (name, classes, _, passes) in TASKS {
        let data = Path::new("examples").join(name);
        let dir = out.join(name);
        fs::create_dir(&dir)?;
        let hashes = inputs(&data)?;
        for file in ["train.csv", "validation.csv"] {
            fs::copy(data.join(file), dir.join(file))?;
        }
        let mut models = Vec::new();
        for seed in SEEDS {
            let config = dir.join(format!("classifier-{seed}.yaml"));
            fs::write(&config, classifier_recipe(&data, seed)?)?;
            let run = dir.join(seed.to_string());
            let train = invoke(
                Command::new(bin)
                    .arg("train")
                    .arg(config)
                    .arg("--run")
                    .arg(&run)
                    .arg("--quiet"),
            )?;
            save(&run.join("training.json"), &train)?;
            let worker = Worker {
                bin,
                previous,
                classes,
                dir: &run,
                data: &data,
            };
            models.push(worker.quality(seed, &train)?);
        }
        let run = dir.join(SEEDS[0].to_string());
        let worker = Worker {
            bin,
            previous,
            classes,
            dir: &run,
            data: &data,
        };
        let trials = worker.trials(passes)?;
        let replays = if name == "letters" {
            worker.replays(&models[0].content_sha256)?
        } else {
            vec![]
        };
        study.datasets.push(Dataset {
            name: name.into(),
            inputs: hashes,
            models,
            trials,
            replays,
        });
    }
    ensure!(
        digest(bin)? == study.worker_sha256
            && previous.map(digest).transpose()? == study.previous_sha256,
        "worker changed during study"
    );
    let path = out.join("study.json");
    serde_json::to_writer_pretty(File::create_new(&path)?, &study)?;
    Ok(path)
}
