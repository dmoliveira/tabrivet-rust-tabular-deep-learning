//! Keep the exact prediction CSVs, writing identical outputs only once.
//! On replay use the original labels and recheck all four reported metrics.
use super::{
    super::{binary, exports, fixtures},
    Design, Plan, Score, Study, TRACE, digest, scoring_splits, serve,
};
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, path::Path};

pub(super) type Prefix = BTreeMap<String, Vec<f64>>;

fn score(y: &[f32], values: &[f64]) -> Result<Score> {
    let mut scores = fixtures::score(y, values, 2)?;
    binary::diagnostics(y, values, &mut scores)?;
    let metric = |key: &str| {
        scores[key]
            .as_f64()
            .with_context(|| format!("missing {key}"))
    };
    Ok(Score {
        log_loss: metric("log_loss")?,
        average_precision: metric("average_precision")?,
        roc_auc: metric("roc_auc")?,
        brier_score: metric("brier_score")?,
    })
}

pub(super) fn read(y: &[f32], bytes: &[u8]) -> Result<Score> {
    score(y, &exports::predictions(bytes, y.len(), 2)?)
}

pub(super) fn write(root: &Path, study: &Study) -> Result<String> {
    let files = study.fits.iter().flat_map(|f| {
        scoring_splits(study.include_test).map(move |split| {
            (
                f.case.folder(root).join(format!("{split}.csv")),
                f.exports[split].csv_sha256.as_str(),
            )
        })
    });
    exports::write(&root.join(TRACE), files)
}

pub(super) fn verify(root: &Path, design: &Design, study: &Study, local: bool) -> Result<Prefix> {
    let mut stream = exports::Reader::open(&root.join(TRACE), &study.trace_sha256)?;
    let mut seen = BTreeMap::new();
    let mut prefix = Prefix::new();
    for f in &study.fits {
        for split in scoring_splits(study.include_test) {
            let y = &design.labels[split];
            let export = f.exports.get(split).context("missing export")?;
            let id = &export.csv_sha256;
            export.process.check()?;
            if local {
                let path = f.case.folder(root).join(format!("{split}.csv"));
                ensure!(&digest(&path)? == id, "changed {}", path.display());
            }
            if !seen.contains_key(id) {
                let mut values = stream.next(id, export.csv_bytes, y.len(), 2)?;
                let actual = score(y, &values)?;
                seen.insert(id, (split, export.csv_bytes, actual));
                if split == "validation" {
                    values.truncate(serve::ROWS * 3);
                    values.shrink_to_fit();
                    prefix.insert(id.clone(), values);
                }
            }
            let (kind, len, expected) = seen[id];
            ensure!(
                kind == split
                    && len == export.csv_bytes
                    && expected
                        .values()
                        .iter()
                        .zip(export.score.values())
                        .all(|(a, b)| (a - b).abs() < 1e-12),
                "score mismatch for {:?} {split}",
                f.case
            );
            if split == "validation" {
                f.check_loss(expected.log_loss)?;
            }
        }
    }
    stream.finish()?;
    Ok(prefix)
}
