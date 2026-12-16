//! Audit complete score and recommendation exports before starting the timer.
use super::{
    AUDITED, Archive, Dataset, Experiment, Exports, FILE, MODES, Method, PLAN, Plan, Record, Study,
    TRACE, digest, json, mean, save, serving, trace, visit,
};
use crate::compare::{atlas, invoke, trials};
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

struct Job<'a> {
    cli: &'a Path,
    dir: &'a Path,
    ex: &'a Experiment,
    split: &'a str,
}

impl Job<'_> {
    fn input(&self) -> PathBuf {
        self.dir
            .join(self.ex.dataset.key())
            .join(format!("{}.csv", self.split))
    }

    fn command(&self, mode: &str) -> Result<Command> {
        let mut cmd = Command::new(self.cli);
        cmd.arg("ensemble")
            .arg(self.input())
            .args(["--batch-size", "512"]);
        for fit in self.ex.paired(self.ex.selected)? {
            cmd.arg("--model").arg(fit.case.model(self.dir));
            if mode == MODES[0] {
                break;
            }
        }
        if mode == MODES[2] {
            cmd.arg("--stream");
        }
        Ok(cmd)
    }

    fn item(&self) -> &'static str {
        match self.ex.dataset {
            Dataset::Retail => "item",
            Dataset::Msweb => "area",
            Dataset::Restaurants => "venue",
        }
    }

    fn export(&self, root: &Path, mode: &str, file: &str, top: bool) -> Result<PathBuf> {
        let mut cmd = self.command(mode)?;
        let path = root.join(file);
        if top {
            cmd.args(["--item", self.item(), "--top-k", "3"]);
        }
        let report = invoke(cmd.arg("-o").arg(&path))?;
        ensure!(
            report["member_sha256"] == json!(serving::members(self.ex, mode)?)
                && report["stream"] == (mode == MODES[2])
                && report["batch_size"] == 512
                && report["threads"] == 1
                && report["output"] == json!(path),
            "changed export recipe"
        );
        Ok(path)
    }

    fn check_exports(
        &self,
        out: &Path,
        record: &Record,
        grades: &[Vec<u8>],
        scores: &[f64],
    ) -> Result<Exports> {
        let root = out.join(record.dataset.key()).join(self.split);
        fs::create_dir_all(&root)?;
        let a = self.export(&root, MODES[1], "resident.csv", false)?;
        let b = self.export(&root, MODES[2], "stream.csv", false)?;
        let scores_sha256 = digest(&a)?;
        ensure!(scores_sha256 == digest(&b)?, "streamed scores changed");
        let mut predicted = score_reader(&a)?;
        let top = self.export(&root, MODES[1], "top3.csv", true)?;
        let mut shortlist = csv::Reader::from_path(&top)?;
        ensure!(
            shortlist
                .headers()?
                .iter()
                .eq(["group", "rank", "item", "score"])
        );
        let mut rows = shortlist.deserialize::<(String, usize, String, f64)>();
        let mut input = csv::Reader::from_path(self.input())?;
        let header = input.headers()?;
        let column = |name: &str| {
            header
                .iter()
                .position(|s| s == name)
                .context("missing ID column")
        };
        let group = column(self.ex.dataset.columns().0)?;
        let item = column(self.item())?;
        let mut row = csv::StringRecord::new();
        let mut value = csv::StringRecord::new();
        let mut top3_rows = 0;
        let mut start = 0;
        for (blocks, y) in record.orders.iter().zip(grades) {
            // Keep only three strings while scanning the full query, including
            // candidates in groups without a positive grade.
            let indices = blocks
                .iter()
                .flatten()
                .take(3)
                .map(|&v| usize::from(v))
                .collect::<Vec<_>>();
            let mut ids = [String::new(), String::new(), String::new()];
            for i in 0..y.len() {
                ensure!(input.read_record(&mut row)? && predicted.read_record(&mut value)?);
                ensure!(
                    value[0].parse::<f64>()? == scores[start + i],
                    "different mean at {:?} {} row {}",
                    record.dataset,
                    self.split,
                    start + i + 1
                );
                if let Some(rank) = indices.iter().position(|&index| index == i) {
                    row[item].trim().clone_into(&mut ids[rank]);
                }
            }
            for (r, index) in indices.into_iter().enumerate() {
                let (id, rank, venue, score) = rows.next().context("missing recommendation")??;
                ensure!(
                    id == row[group].trim()
                        && rank == r + 1
                        && venue == ids[r]
                        && score == scores[start + index],
                    "different shortlist at row {}",
                    top3_rows + 1
                );
                top3_rows += 1;
            }
            start += y.len();
        }
        ensure!(
            start == scores.len()
                && !input.read_record(&mut row)?
                && !predicted.read_record(&mut value)?
                && rows.next().is_none(),
            "extra rows"
        );
        Ok(Exports {
            scores_sha256,
            top3_sha256: digest(&top)?,
            top3_rows,
        })
    }

    fn record(&self, out: &Path, labels: &trace::Labels, first: &trace::Lists) -> Result<Record> {
        let method = first.case.method;
        let fits = self.ex.paired(method)?;
        let input = &self.ex.inputs[self.split];
        let mut record = Record {
            dataset: self.ex.dataset,
            method,
            split: self.split.to_owned(),
            input_sha256: input.csv_sha256.clone(),
            scores_sha256: fits.map(|f| f.exports[self.split].csv_sha256.clone()),
            orders: Vec::with_capacity(input.groups),
            exports: None,
            example: vec![],
        };
        let mut readers = fits
            .iter()
            .map(|f| {
                let path = f.case.folder(self.dir).join(format!("{}.csv", self.split));
                score_reader(&path)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut row = csv::StringRecord::new();
        let mut means = Vec::with_capacity(input.rows);
        let example = record.dataset == Dataset::Restaurants
            && method != Method::XGBoost
            && self.split == "validation";
        for y in &labels.grades {
            let start = means.len();
            for _ in y {
                let mut scores = [0.; 3];
                for (value, reader) in scores.iter_mut().zip(&mut readers) {
                    ensure!(reader.read_record(&mut row)?, "short export");
                    *value = row[0].parse::<f64>()?;
                }
                means.push(mean(scores));
                if example {
                    record.example.push(scores);
                }
            }
            record.orders.push(trace::order(&means[start..])?);
        }
        for (reader, fit) in readers.iter_mut().zip(fits) {
            let path = fit
                .case
                .folder(self.dir)
                .join(format!("{}.csv", self.split));
            ensure!(
                !reader.read_record(&mut row)?
                    && digest(&path)? == fit.exports[self.split].csv_sha256,
                "changed score file"
            );
        }
        if method != Method::XGBoost {
            record.exports = Some(self.check_exports(out, &record, &labels.grades, &means)?);
        }
        record.check(self.ex, labels, first)?;
        Ok(record)
    }
}

fn score_reader(path: &Path) -> Result<csv::Reader<fs::File>> {
    let mut csv = csv::Reader::from_path(path)?;
    ensure!(csv.headers()?.iter().eq(["score"]));
    Ok(csv)
}

fn check_inputs(dir: &Path, study: &Study, cli: &Path) -> Result<()> {
    for ex in &study.experiments {
        for (split, input) in &ex.inputs {
            let path = dir.join(ex.dataset.key()).join(format!("{split}.csv"));
            ensure!(
                digest(&path)? == input.csv_sha256,
                "changed {}",
                path.display()
            );
        }
        for fit in ex.paired(ex.selected)? {
            let inspection = invoke(Command::new(cli).arg("inspect").arg(fit.case.model(dir)))?;
            ensure!(
                inspection["content_sha256"] == json!(fit.content_sha256),
                "changed native model"
            );
        }
    }
    Ok(())
}

pub(super) fn run(dir: &Path, study: &Study) -> Result<PathBuf> {
    ensure!(
        digest(&dir.join(super::super::FILE))? == AUDITED,
        "use the original ranking run"
    );
    let cli = crate::artifact("tabrivet", &["--release", "--no-default-features"])?;
    let cli_sha256 = digest(&cli)?;
    for ex in &study.experiments {
        ex.check(Some(dir), true, true)?;
    }
    check_inputs(dir, study, &cli)?;
    let out = crate::output_dir("rank-ensemble.")?;
    println!("Saving ranking ensemble comparison in {}", out.display());
    let path = out.join(TRACE);
    let mut writer = trace::Writer::new(&path)?;
    let mut records = vec![];
    visit(study, Some(dir), |ex, labels, first| {
        let job = Job {
            cli: &cli,
            dir,
            ex,
            split: &labels.split,
        };
        let record = job.record(&out, labels, first)?;
        records.push(writer.line(&record)?);
        Ok(())
    })?;
    let mut archive = Archive {
        version: 1,
        protocol_sha256: PLAN.into(),
        ranking_sha256: AUDITED.into(),
        cli_sha256,
        trace_sha256: writer.finish(&path)?,
        records,
        serving: vec![],
    };
    for ex in &study.experiments {
        let job = Job {
            cli: &cli,
            dir,
            ex,
            split: "validation",
        };
        let mut runs = vec![];
        for (round, mode) in trials::schedule(&MODES) {
            let (mut process, report) =
                atlas::worker(job.command(mode)?.args(["--top-k", "1,3,5,10"]))?;
            if !cfg!(any(target_os = "linux", target_os = "macos")) {
                process.peak_rss_bytes = None;
            }
            runs.push(serving::Run {
                round,
                mode: mode.into(),
                process,
                report,
            });
        }
        archive
            .serving
            .push(serving::Series::new(&archive, ex, runs)?);
    }
    ensure!(digest(&cli)? == archive.cli_sha256, "changed CLI");
    check_inputs(dir, study, &cli)?;
    save(&out.join(FILE), &serde_json::to_value(archive)?)?;
    Ok(out)
}
