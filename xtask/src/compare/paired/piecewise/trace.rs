//! Score every exported prediction against the pinned original labels.
use super::{
    super::{Targets, binary, exports, fixtures, inputs},
    Dataset, Experiment, Export, Fit, Plan, Score, Study, TRACE, Timing, digest, scoring_splits,
};
use crate::install::sha256;
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, fs, path::Path};

fn scores(d: Dataset, y: &Targets, p: &[f64]) -> Result<(Score, f64)> {
    let mut metrics = fixtures::score(&y.values, p, d.classes())?;
    if d == Dataset::Bank {
        binary::diagnostics(&y.values, p, &mut metrics)?;
    }
    // Epoch selection uses float32 labels. For Airfoil the published score
    // instead compares against the source decimal dB readings.
    let objective = metrics[d.metrics()[0]].as_f64().context("missing loss")?;
    if let Some(sweeps) = &y.sweeps {
        metrics = sweeps.score(p)?;
    }
    let score = d
        .metrics()
        .iter()
        .map(|&k| Ok((k.to_owned(), metrics[k].as_f64().context("missing metric")?)))
        .collect::<Result<_>>()?;
    Ok((score, objective))
}

pub(super) fn export(
    f: &mut Fit,
    split: &str,
    y: &Targets,
    path: &Path,
    process: Timing,
) -> Result<()> {
    let bytes = fs::read(path)?;
    let p = exports::predictions(&bytes, y.values.len(), f.case.dataset.classes())?;
    let (score, loss) = scores(f.case.dataset, y, &p)?;
    if split == "validation" {
        f.check_loss(loss)?;
    }
    let export = Export {
        process,
        csv_sha256: sha256(&bytes[..])?,
        csv_bytes: bytes.len(),
        score,
    };
    ensure!(f.exports.insert(split.to_owned(), export).is_none());
    Ok(())
}

pub(super) fn write(root: &Path, experiments: &[Experiment], test: bool) -> Result<String> {
    let files = experiments.iter().flat_map(|ex| &ex.fits).flat_map(|f| {
        scoring_splits(test).map(move |split| {
            (
                f.case.folder(root).join(format!("{split}.csv")),
                f.exports[split].csv_sha256.as_str(),
            )
        })
    });
    exports::write(&root.join(TRACE), files)
}

pub(super) fn verify(
    root: &Path,
    study: &Study,
    local: bool,
) -> Result<BTreeMap<String, Vec<f64>>> {
    let mut stream = exports::Reader::open(&root.join(TRACE), &study.trace_sha256)?;
    let mut seen = BTreeMap::new();
    let mut validation = BTreeMap::new();
    for ex in &study.experiments {
        let d = ex.dataset;
        let (_, labels) = inputs(
            &Path::new("examples").join(d.key()),
            study.include_test,
            d.target(),
        )?;
        for f in &ex.fits {
            for split in scoring_splits(study.include_test) {
                let e = &f.exports[split];
                let id = &e.csv_sha256;
                let target = &labels[split];
                if local {
                    let path = f.case.folder(root).join(format!("{split}.csv"));
                    ensure!(digest(&path)? == *id, "changed {}", path.display());
                }
                if !seen.contains_key(id) {
                    let p = stream.next(id, e.csv_bytes, target.values.len(), d.classes())?;
                    let (actual, loss) = scores(d, target, &p)?;
                    seen.insert(id.clone(), (d, split, e.csv_bytes, actual, loss));
                    if split == "validation" && f.case.seed == 42 {
                        validation.insert(id.clone(), p);
                    }
                }
                let (data, kind, bytes, actual, loss) = &seen[id];
                ensure!(
                    (*data, *kind, *bytes) == (d, split, e.csv_bytes)
                        && actual
                            .iter()
                            .all(|(k, value)| (e.score[k] - value).abs() < 1e-12),
                    "score mismatch: {:?} {split}",
                    f.case
                );
                if split == "validation" {
                    f.check_loss(*loss)?;
                }
            }
        }
    }
    stream.finish()?;
    Ok(validation)
}
