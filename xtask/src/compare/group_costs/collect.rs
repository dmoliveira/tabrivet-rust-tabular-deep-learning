use super::{BANK, CASES, Case, FILE, MODES, Study, Trial, Workload, digest, trials};
use crate::{
    artifact, build,
    compare::{invoke, save},
    install::sha256,
    output_dir,
    replay::timed,
};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    collections::{BTreeMap, btree_map::Entry},
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
};

pub(super) fn fingerprint(scores: &Value) -> Result<String> {
    sha256(serde_json::to_vec(scores)?.as_slice())
}

pub(super) fn repeated(dir: &Path, copies: usize) -> Result<PathBuf> {
    let path = dir.join("repeated.csv");
    let data = fs::read_to_string(BANK.input)?;
    let (header, rows) = data.split_once('\n').context("missing Bank rows")?;
    let mut csv = BufWriter::new(fs::File::create_new(&path)?);
    writeln!(csv, "{header}")?;
    for _ in 0..copies {
        writeln!(csv, "{}", rows.trim_end_matches('\n'))?;
    }
    csv.flush()?;
    Ok(path)
}

struct Job<'a> {
    previous: &'a Path,
    current: &'a Path,
    case: Case,
    model: PathBuf,
}

impl Case {
    pub(super) fn score(
        self,
        cli: &Path,
        model: &Path,
        path: &Path,
        batch: usize,
        grouped: bool,
    ) -> Result<Value> {
        let mut cmd = Command::new(cli);
        cmd.env("RAYON_NUM_THREADS", "1");
        if self.text() {
            cmd.arg("text");
        }
        cmd.arg("evaluate").arg(model).arg(path);
        if !self.text() {
            cmd.arg("--detailed");
        }
        if self.binary {
            cmd.args(["--review-percent", "10,25,50"]);
        }
        if grouped {
            cmd.args(["--group-by", self.key]);
        }
        cmd.arg("--batch-size").arg(batch.to_string());
        let mut job = timed(&cmd, None, 0)?;
        if self.text() {
            let mut meta = job["result"].take();
            let fields = meta.as_object_mut().context("expected a text report")?;
            job["result"] = fields.remove("scores").context("missing text scores")?;
            for key in ["elapsed_seconds", "peak_rss_bytes", "peak_rss_mib"] {
                fields.remove(key);
            }
            job["text"] = meta;
        }
        Ok(job)
    }
}

impl Job<'_> {
    fn score(&self, mode: &str, path: &Path, batch: usize) -> Result<Value> {
        let cli = if mode == "previous" {
            self.previous
        } else {
            self.current
        };
        self.case
            .score(cli, &self.model, path, batch, mode == "grouped")
    }

    // Row-at-a-time on both sides: filtering must not change batch shape.
    fn filtered(&self, path: &Path, dir: &Path) -> Result<()> {
        let mut reader = csv::Reader::from_path(path)?;
        let header = reader.headers()?.clone();
        let key = header
            .iter()
            .position(|x| x == self.case.key)
            .context("missing group column")?;
        let mut parts = BTreeMap::new();
        for record in reader.records() {
            let record = record?;
            let writer = match parts.entry(record[key].to_owned()) {
                Entry::Occupied(e) => e.into_mut(),
                Entry::Vacant(e) => {
                    let mut w = csv::Writer::from_writer(Vec::new());
                    w.write_record(&header)?;
                    e.insert(w)
                }
            };
            writer.write_record(&record)?;
        }
        let report = &self.score("grouped", path, 1)?["result"];
        let groups = report["groups"].as_array().context("missing groups")?;
        ensure!(
            groups.len() == self.case.groups
                && groups.len() == parts.len()
                && self.score("previous", path, 1)?["result"] == report["overall"],
            "different pooled scores or group count"
        );
        for (i, (group, (name, data))) in groups.iter().zip(parts).enumerate() {
            let file = dir.join(format!("{}-{i}.csv", self.case.name));
            fs::write(&file, data.into_inner()?)?;
            ensure!(
                group["group"] == name
                    && self.score("previous", &file, 1)?["result"] == group["scores"],
                "different scores for {name}"
            );
        }
        Ok(())
    }

    fn run(&self, dir: &Path) -> Result<Workload> {
        let c = self.case;
        let mut cmd = Command::new(self.current);
        if c.text() {
            cmd.arg("text");
        }
        let identity = invoke(cmd.arg("inspect").arg(&self.model))?;
        let model = digest(&self.model)?;
        let path = if c.repeated() {
            repeated(dir, c.rows / BANK.rows)?
        } else {
            self.filtered(Path::new(c.input), dir)?;
            c.input.into()
        };
        let input_sha256 = digest(&path)?;
        let mut trials = vec![];
        let mut reference = Value::Null;
        let mut grouped = Value::Null;
        for (round, mode) in trials::schedule(&MODES) {
            let mut job = self.score(mode, &path, c.batch())?;
            let report = job["result"].take();
            if mode == "grouped" {
                ensure!(
                    report["groups"].as_array().map(Vec::len) == Some(c.groups)
                        && report["overall"] == reference,
                    "changed group count or pooled scores"
                );
                if round == 0 {
                    grouped = report;
                } else {
                    ensure!(report == grouped, "changed group scores");
                }
            } else if round == 0 && mode == "previous" {
                ensure!(report["rows"] == c.rows);
                reference = report;
            } else {
                ensure!(report == reference, "changed overall scores");
            }
            trials.push(Trial::new(round, mode, &job)?);
        }
        ensure!(model == digest(&self.model)? && input_sha256 == digest(&path)?);
        let out = dir.join(format!("{}.json", c.name));
        save(&out, &grouped)?;
        Ok(Workload {
            name: c.name.into(),
            group_by: c.key.into(),
            groups: c.groups,
            rows: c.rows,
            batch_size: c.batch(),
            input_sha256,
            recipe_sha256: digest(Path::new(c.recipe))?,
            content_sha256: serde_json::from_value(identity["content_sha256"].clone())?,
            overall_sha256: fingerprint(&reference)?,
            grouped_sha256: digest(&out)?,
            trials,
        })
    }
}

pub(super) fn measure(previous: &Path) -> Result<PathBuf> {
    let previous_sha256 = digest(previous)?;
    let trainer = build("tabrivet", true)?;
    let current = artifact(
        "tabrivet",
        &["--profile", "inference", "--no-default-features"],
    )?;
    let current_sha256 = digest(&current)?;
    ensure!(previous_sha256 == digest(previous)? && previous_sha256 != current_sha256);
    let dir = output_dir("group-costs.")?;
    println!(
        "Models, filtered checks, reports and observations: {}",
        dir.display()
    );
    let mut workloads = Vec::new();
    for case in CASES {
        let run = dir.join(if case.repeated() {
            BANK.name
        } else {
            case.name
        });
        let model = if case.text() {
            let model = run.with_extension("safetensors");
            invoke(
                Command::new(&trainer)
                    .args(["text", "train", case.recipe, "-o"])
                    .arg(&model),
            )?;
            model
        } else {
            if !case.repeated() {
                invoke(
                    Command::new(&trainer)
                        .args(["train", case.recipe, "--quiet", "--run"])
                        .arg(&run),
                )?;
            }
            run.join("best.safetensors")
        };
        let job = Job {
            previous,
            current: &current,
            case,
            model,
        };
        workloads.push(job.run(&dir).with_context(|| case.name)?);
    }
    ensure!(previous_sha256 == digest(previous)? && current_sha256 == digest(&current)?);
    let study = Study {
        previous_sha256,
        current_sha256,
        workloads,
    };
    save(&dir.join(FILE), &serde_json::to_value(study)?)?;
    Ok(dir)
}
