//! Keep the complete raw and adjusted output CSVs. At collection and when
//! replaying a run directory also verify all three constituent predictions.
use super::{
    Case, Data, Engine, Fit, Output, Plan, Record, Run, Temperature, collect, digest, predictions,
    sha256, valid_hash,
};
use crate::compare::{Worker, atlas::worker, invoke};
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path, process::Command};

struct Export<'a> {
    cli: &'a Worker,
    fit: &'a Fit,
    dir: &'a Path,
    input: &'a Path,
    split: &'static str,
    rows: usize,
}

impl Export<'_> {
    fn command(&self, action: &str, scaled: bool) -> Command {
        let mut cmd = self.cli.command();
        cmd.arg(action)
            .arg(self.dir.join("best.safetensors"))
            .arg(self.input)
            .args(["--threads", "1", "--batch-size", "512", "--device", "cpu"]);
        if scaled {
            cmd.arg("--temperature")
                .arg(self.dir.join("temperature.json"));
        }
        cmd
    }

    fn predict(
        &self,
        name: &str,
        scaled: bool,
        top: bool,
        member: Option<usize>,
    ) -> Result<String> {
        let path = self.dir.join(format!("{}-{name}.csv", self.split));
        let mut cmd = self.command("predict", scaled);
        if top {
            cmd.arg("--top-k")
                .arg(self.fit.case.dataset.classes().to_string());
        }
        if let Some(j) = member {
            cmd.arg("--member").arg(j.to_string());
        }
        let result = invoke(cmd.arg("-o").arg(&path))?;
        ensure!(
            result["rows"] == self.rows
                && result["threads"] == 1
                && result["batch_size"] == 512
                && result["shared_members"] == 3
                && result["member"] == serde_json::json!(member)
                && result["model_content_sha256"] == serde_json::json!(self.fit.content_sha256),
            "wrong export for {}",
            path.display()
        );
        Ok(fs::read_to_string(path)?)
    }

    fn pair(&self) -> Result<Output> {
        let raw = self.predict("raw", false, false, None)?;
        let scaled = self.predict("scaled", true, false, None)?;
        let mut heads = [const { String::new() }; 3];
        for (j, hash) in heads.iter_mut().enumerate() {
            let one = self.predict(&format!("head-{j}"), false, false, Some(j))?;
            *hash = sha256(one.as_bytes())?;
        }
        let mut ranks = [const { String::new() }; 2];
        let mut reports = [const { serde_json::Value::Null }; 2];
        for (i, name) in ["raw", "scaled"].into_iter().enumerate() {
            let ranked = self.predict(&format!("{name}-top"), i == 1, true, None)?;
            ranks[i] = sha256(ranked.as_bytes())?;
            // Evaluation rejects the same split used to fit T. The scaled
            // calibration loss comes from the fit and direct CSV replay.
            if i == 1 && self.split == "calibration" {
                continue;
            }
            let mut cmd = self.command("evaluate", i == 1);
            if self.fit.case.dataset.classes() == 2 {
                cmd.args(["--review-percent", "10,25,50"]);
            }
            reports[i] = invoke(cmd.arg("--detailed"))?;
        }
        Ok(Output {
            raw,
            scaled,
            ranks,
            reports,
            heads,
        })
    }
}

impl Output {
    pub fn check_files(
        &self,
        dir: Option<&Path>,
        name: &str,
        rows: usize,
        classes: usize,
    ) -> Result<()> {
        ensure!(self.heads.iter().all(|id| valid_hash(id)));
        let Some(dir) = dir else { return Ok(()) };
        let file = |suffix: &str| dir.join(format!("{name}-{suffix}.csv"));
        ensure!(
            fs::read_to_string(file("raw"))? == self.raw
                && fs::read_to_string(file("scaled"))? == self.scaled
                && digest(&file("raw-top"))? == self.ranks[0]
                && digest(&file("scaled-top"))? == self.ranks[1],
            "changed {name} CSV exports"
        );
        let mut heads = [const { Vec::new() }; 3];
        for (i, head) in heads.iter_mut().enumerate() {
            let data = fs::read(file(&format!("head-{i}")))?;
            ensure!(sha256(&data[..])? == self.heads[i], "changed {name} member");
            *head = predictions::predictions(&data, rows, classes)?;
            super::scores::check_raw(head, classes)?;
        }
        let raw = predictions::predictions(self.raw.as_bytes(), rows, classes)?;
        let mean = predictions::mean_predictions(classes, &heads);
        ensure!(
            mean.iter()
                .zip(raw)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name} means differ from individual heads"
        );
        Ok(())
    }
}

impl Record {
    pub fn train(run: &Run, root: &Path, data: &Data, seed: u64) -> Result<Self> {
        let dataset = data.dataset;
        let spec = Case {
            dataset,
            seed,
            engine: Engine::TabRivet,
            shared: true,
        };
        let base = root.join(seed.to_string());
        let dir = spec.folder(&base);
        let source = base.join(dataset.key());
        data.write(&source)?;
        let training = collect::native_inputs(run, &base, spec, &data.profile, &data.inputs)?;
        training.check_selection(Some(&base))?;
        let selection = Export {
            cli: &run.cli,
            fit: &training,
            dir: &dir,
            input: &source.join("validation.csv"),
            split: "selection",
            rows: data.selected.len(),
        }
        .predict("raw", false, false, None)?;
        let input = source.join("calibration.csv");
        let export = Export {
            cli: &run.cli,
            fit: &training,
            dir: &dir,
            input: &input,
            split: "calibration",
            rows: data.labels.len(),
        };
        let sidecar = dir.join("temperature.json");
        let (process, mut report) =
            worker(export.command("temperature", false).arg("-o").arg(&sidecar))?;
        let fields = report.as_object_mut().context("temperature reply")?;
        ensure!(fields.remove("output") == Some(serde_json::json!(sidecar)));
        let temperature: Temperature = serde_json::from_value(
            fields
                .remove("temperature")
                .context("missing temperature")?,
        )?;
        let fit = serde_json::from_value(fields.remove("fit").context("missing fit")?)?;
        ensure!(fs::read(&sidecar)? == serde_json::to_vec_pretty(&temperature)?);
        let calibration = export.pair()?;
        Ok(Self {
            dataset,
            seed,
            training,
            selection,
            temperature,
            fit,
            process,
            cost: report,
            calibration,
            test: None,
        })
    }

    pub fn held_out(&mut self, run: &Run, root: &Path, data: &Data) -> Result<()> {
        let dir = self.folder(root);
        let input = self.dataset.source().join("test.csv");
        let export = Export {
            cli: &run.cli,
            fit: &self.training,
            dir: &dir,
            input: &input,
            split: "test",
            rows: data.test()?.len(),
        };
        self.test = Some(export.pair()?);
        Ok(())
    }
}
