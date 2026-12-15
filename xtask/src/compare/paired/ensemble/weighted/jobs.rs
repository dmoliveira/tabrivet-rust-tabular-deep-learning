//! Rebuild input bytes, predictions and the process order for both collection
//! and offline replay. Only a fresh run needs to materialize the CSV files.
use super::{
    super::{Experiment, engines, exports, scoring_splits, service::repeat, sha256, visit},
    COPIES, Dataset, Engine, Job, MODES, PROTOCOL, RESULTS, Reference, SEEDS, Source, digest,
    reference::Population,
    trials,
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

pub(super) fn input_path(root: &Path, d: Dataset, split: &str, copies: usize) -> PathBuf {
    root.join(format!("{}-{split}-{copies}.csv", d.key()))
}

pub(super) fn scores_path(root: &Path, hash: &str) -> PathBuf {
    root.join(format!("{hash}.csv"))
}

fn save_scores(out: Option<&Path>, bytes: &[u8]) -> Result<String> {
    let hash = sha256(bytes)?;
    if let Some(root) = out {
        let path = scores_path(root, &hash);
        if !path.exists() {
            fs::write(path, bytes)?;
        }
    }
    Ok(hash)
}

// Only the XGBoost mean needs a new decimal export. Preserve every f64
// bit, including rounding from the addition and division of identical fits.
fn export_mean(classes: usize, values: &[f64]) -> Result<Vec<u8>> {
    let mut writer = csv::Writer::from_writer(Vec::new());
    writer.write_record(
        std::iter::once("prediction".to_string())
            .chain((0..classes).map(|i| format!("probability_{i}"))),
    )?;
    for row in values.chunks_exact(classes + 1) {
        writer.write_record(row.iter().map(f64::to_string))?;
    }
    let bytes = writer.into_inner()?;
    let read = exports::predictions(&bytes, values.len() / (classes + 1), classes)?;
    ensure!(
        read.iter()
            .map(|v| v.to_bits())
            .eq(values.iter().map(|v| v.to_bits()))
    );
    Ok(bytes)
}

impl Job {
    fn score(&self, population: &Population<'_>, values: &[f64]) -> Result<Reference> {
        let mut expected = population.expected(values, self.source, self.equal, self.copies)?;
        match self.source {
            Source::Csv => {
                expected["input_sha256"] = json!(self.input_sha256);
                expected["scores_sha256"] = json!(self.source_sha256);
            }
            Source::Model if self.equal => {
                expected["model_content_sha256"] = json!(self.source_sha256)
            }
            Source::Model => {}
        }
        Ok(Reference {
            job: self.clone(),
            expected,
        })
    }
}

#[derive(Default)]
struct Schedule {
    quality: Vec<Reference>,
    timing: Vec<Reference>,
}

impl Schedule {
    fn split(
        &mut self,
        ex: &Experiment,
        data: &BTreeMap<&str, Vec<u8>>,
        labels: &crate::compare::paired::Targets,
        split: &str,
        out: Option<&Path>,
    ) -> Result<()> {
        let d = ex.dataset;
        let groups = Population::new(d, labels)?;
        let bytes = fs::read(d.source().join(format!("{split}.csv")))?;
        ensure!(sha256(&bytes[..])? == ex.design.splits[split].csv_sha256);
        let labeled = groups.annotate(&bytes)?;
        let input = |copies, csv: &[u8]| -> Result<String> {
            if let Some(dir) = out {
                fs::write(input_path(dir, d, split, copies), csv)?;
            }
            sha256(csv)
        };
        let input_sha256 = input(1, &labeled)?;
        for engine in engines(true) {
            let fits = ex.members(engine)?;
            let files = fits.map(|f| data[f.exports[split].csv_sha256.as_str()].as_slice());
            let [a, b, c] =
                files.map(|file| exports::predictions(file, labels.values.len(), d.classes()));
            let members = [a?, b?, c?];
            let mean = exports::mean_predictions(d.classes(), &members);
            let tree;
            let averaged = match engine {
                // visit() already checked exact equality with this export.
                Engine::TabRivet => data[ex.means[split].csv_sha256.as_str()].as_slice(),
                Engine::XGBoost => {
                    tree = export_mean(d.classes(), &mean)?;
                    &tree
                }
            };
            for (i, (scores, values)) in files
                .into_iter()
                .zip(&members)
                .chain([(averaged, &mean)])
                .enumerate()
            {
                let mut job = Job {
                    dataset: d,
                    split: split.into(),
                    engine,
                    seed: SEEDS.get(i).copied(),
                    source: Source::Csv,
                    equal: false,
                    copies: 1,
                    round: None,
                    input_sha256: input_sha256.clone(),
                    source_sha256: save_scores(out, scores)?,
                };
                for equal in [false, true] {
                    job.equal = equal;
                    self.quality.push(job.score(&groups, values)?);
                }
                if engine != Engine::TabRivet || job.seed.is_none() {
                    continue;
                }
                job.source = Source::Model;
                job.equal = true;
                job.source_sha256 = fits[i]
                    .content_sha256
                    .clone()
                    .context("missing member identity")?;
                self.quality.push(job.score(&groups, values)?);
                if i == 0 && split == "validation" {
                    job.input_sha256 = input(COPIES, &repeat(&labeled, COPIES)?)?;
                    let csv = save_scores(out, &repeat(scores, COPIES)?)?;
                    self.pairs(job, &groups, values, csv)?;
                }
            }
        }
        Ok(())
    }

    fn pairs(
        &mut self,
        mut job: Job,
        groups: &Population<'_>,
        values: &[f64],
        csv: String,
    ) -> Result<()> {
        job.copies = COPIES;
        for (source, hash) in [
            (Source::Model, job.source_sha256.clone()),
            (Source::Csv, csv),
        ] {
            job.source = source;
            job.source_sha256 = hash;
            for (round, mode) in trials::schedule(&MODES) {
                job.round = Some(round);
                job.equal = mode == MODES[1];
                self.timing.push(job.score(groups, values)?);
            }
        }
        Ok(())
    }
}

pub(super) fn prepare(out: Option<&Path>) -> Result<Vec<Reference>> {
    ensure!(
        digest(Path::new("benchmarks/weighted-evaluation-protocol.md"))? == PROTOCOL,
        "changed weighted evaluation protocol"
    );
    let mut schedule = Schedule::default();
    visit(Path::new(RESULTS), |ex, data, labels| {
        for split in scoring_splits(true) {
            schedule.split(ex, data, &labels[split], split, out)?;
        }
        Ok(())
    })?;
    ensure!(schedule.quality.len() == 96 + 18 && schedule.timing.len() == 84);
    schedule.quality.extend(schedule.timing);
    Ok(schedule.quality)
}
