//! Keep the exact prediction CSVs, writing identical outputs only once.
//! On replay use the original labels and recheck all four reported metrics.
use super::{
    super::{binary, fixtures},
    Design, Plan, Score, Study, TRACE, digest, scoring_splits, serve, sha, valid_hash,
};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, bufread::GzDecoder, write::GzEncoder};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};

pub(super) type Prefix = BTreeMap<String, Vec<f64>>;

fn predictions(bytes: &[u8], rows: usize) -> Result<Vec<f64>> {
    let mut csv = csv::Reader::from_reader(bytes);
    ensure!(
        csv.headers()?
            .iter()
            .eq(["prediction", "probability_0", "probability_1"])
    );
    let mut values = Vec::with_capacity(rows * 3);
    let mut record = csv::StringRecord::new();
    while csv.read_record(&mut record)? {
        ensure!(values.len() < rows * 3, "too many prediction rows");
        for field in &record {
            values.push(field.parse()?);
        }
    }
    Ok(values)
}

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
    score(y, &predictions(bytes, y.len())?)
}

pub(super) fn write(root: &Path, study: &Study) -> Result<String> {
    let file = root.join(TRACE);
    let mut out = GzEncoder::new(
        BufWriter::new(fs::File::create_new(&file)?),
        Compression::fast(),
    );
    let mut seen = BTreeSet::new();
    for f in &study.fits {
        for split in scoring_splits(study.include_test) {
            let id = &f.exports[split].csv_sha256;
            if seen.insert(id) {
                let bytes = fs::read(f.case.folder(root).join(format!("{split}.csv")))?;
                ensure!(&sha(&bytes) == id);
                out.write_all(&bytes)?;
            }
        }
    }
    out.finish()?.flush()?;
    digest(&file)
}

pub(super) fn verify(root: &Path, design: &Design, study: &Study, local: bool) -> Result<Prefix> {
    let file = root.join(TRACE);
    ensure!(
        digest(&file)? == study.trace_sha256,
        "changed prediction archive"
    );
    let mut stream = GzDecoder::new(BufReader::new(fs::File::open(file)?));
    let mut seen = BTreeMap::new();
    let mut prefix = Prefix::new();
    for f in &study.fits {
        for split in scoring_splits(study.include_test) {
            let y = &design.labels[split];
            let export = f.exports.get(split).context("missing export")?;
            let id = &export.csv_sha256;
            export.process.check()?;
            ensure!(valid_hash(id) && export.csv_bytes <= 128 + 96 * y.len());
            if local {
                let path = f.case.folder(root).join(format!("{split}.csv"));
                ensure!(&digest(&path)? == id, "changed {}", path.display());
            }
            if !seen.contains_key(id) {
                let mut bytes = vec![0; export.csv_bytes];
                stream.read_exact(&mut bytes)?;
                ensure!(&sha(&bytes) == id, "prediction trace mismatch");
                let mut values = predictions(&bytes, y.len())?;
                let actual = score(y, &values)?;
                seen.insert(id, (split, bytes.len(), actual));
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
    ensure!(
        stream.read(&mut [0])? == 0 && stream.into_inner().fill_buf()?.is_empty(),
        "extra prediction data"
    );
    Ok(prefix)
}
