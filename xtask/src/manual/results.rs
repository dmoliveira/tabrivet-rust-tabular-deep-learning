//! Export public chart measurements without reading datasets or private runs.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Deserialize)]
struct Dashboard {
    splits: Vec<Split>,
    passes: Vec<Pass>,
}

#[derive(Deserialize)]
struct Split {
    id: String,
    name: String,
    metric: String,
}

#[derive(Deserialize)]
struct Pass {
    id: String,
    revision: String,
    cpu: bool,
    results: BTreeMap<String, Engines>,
}

#[derive(Deserialize)]
struct Engines {
    native: Measurement,
    tree: Measurement,
    linear: Measurement,
}

#[derive(Deserialize)]
struct Measurement {
    score: f64,
    fit: f64,
    cpu: Option<f64>,
    train: f64,
    single: f64,
    batch: f64,
    serve: f64,
    probe: bool,
}

fn export(data: Dashboard) -> Result<Vec<u8>> {
    ensure!(
        !data.passes.is_empty() && !data.splits.is_empty(),
        "empty benchmark archive"
    );
    let mut out = csv::WriterBuilder::new()
        .terminator(csv::Terminator::CRLF)
        .from_writer(Vec::new());
    out.write_record([
        "pass",
        "revision",
        "split",
        "engine",
        "metric",
        "mean_score",
        "fit_s",
        "cpu_s",
        "fit_mib",
        "single_p95_us",
        "batch64_p95_us",
        "serve_mib",
        "probe_outside_tolerance",
    ])?;
    for (index, mut pass) in data.passes.into_iter().enumerate() {
        ensure!(
            pass.id == format!("{:03}", index + 1),
            "unexpected pass {}",
            pass.id
        );
        // Consuming each split exactly once also catches repeated split IDs.
        for split in &data.splits {
            let row = pass.results.remove(&split.id).with_context(|| {
                format!("pass {}: missing or repeated split {}", pass.id, split.id)
            })?;
            for (engine, m) in [
                ("TabRivet", row.native),
                ("XGBoost", row.tree),
                ("scikit-learn", row.linear),
            ] {
                ensure!(
                    m.cpu.is_some() == pass.cpu,
                    "pass {}: inconsistent CPU clock",
                    pass.id
                );
                out.serialize((
                    &pass.id,
                    &pass.revision,
                    &split.name,
                    engine,
                    &split.metric,
                    m.score,
                    m.fit,
                    m.cpu,
                    m.train,
                    m.single,
                    m.batch,
                    m.serve,
                    m.probe,
                ))?;
            }
        }
        ensure!(
            pass.results.is_empty(),
            "pass {}: unexpected split",
            pass.id
        );
    }
    Ok(out.into_inner()?)
}

pub(super) fn publish(dir: &Path) -> Result<()> {
    let data = serde_json::from_slice(&fs::read(dir.join("progress.json"))?)?;
    fs::write(dir.join("tabrivet-main-splits.csv"), export(data)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dashboard() -> Dashboard {
        serde_json::from_slice(include_bytes!("../../../docs/benchmarks/progress.json")).unwrap()
    }

    #[test]
    fn results_keep_scores_units_and_missing_clocks() -> Result<()> {
        let mut data = dashboard();
        let expected = data.passes.len() * data.splits.len() * 3;
        data.splits[0].name = "Example, with \"quotes\"".into();
        let bytes = export(data)?;
        let mut reader = csv::Reader::from_reader(bytes.as_slice());
        let rows = reader.records().collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), expected);
        assert_eq!(reader.headers()?.len(), 13);
        assert_eq!(&rows[0][2], "Example, with \"quotes\"");
        assert_eq!(&rows[0][3], "TabRivet");
        assert_eq!(&rows[1][3], "XGBoost");
        assert_eq!(&rows[2][3], "scikit-learn");
        assert_eq!(rows[0][5].parse::<f64>()?, 0.996031746031746);
        assert_eq!(&rows[0][7], "");
        assert_eq!(&rows[0][9], "0.792");
        assert_eq!(&rows[0][12], "false");
        assert!(rows.last().unwrap()[7].parse::<f64>()? > 0.);
        Ok(())
    }

    #[test]
    fn results_reject_incomplete_or_mixed_passes() {
        let mut data = dashboard();
        data.passes[0].results.remove(&data.splits[0].id);
        assert!(export(data).is_err());
        let mut data = dashboard();
        data.passes[0].cpu = true;
        assert!(export(data).is_err());
    }
}
