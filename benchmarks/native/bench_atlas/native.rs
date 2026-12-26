//! Bench Atlas reference exporter, sparse classifier and native serving worker.
mod common;
mod sparse;
use anyhow::{Context, Result, ensure};
use clap::Parser;
use common::{Args, Matrix, peak};
use serde_json::json;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};
use tabrivet::{
    Backend, Prediction, Predictor, Row,
    matrix::{
        CsrMatrix, DenseMatrix,
        classifier::{Architecture, Classifier, Config},
    },
};

const BUDGET: usize = 128 << 20;

#[derive(Parser)]
struct Native {
    #[command(flatten)]
    args: Args,
    /// Read CSR pairs into their final buffer during sparse training.
    #[arg(long)]
    direct_csr: bool,
    /// Sparse classifier epoch limit (default 16).
    #[arg(long)]
    epochs: Option<usize>,
}

fn encode(model: &Predictor, input: &Path, out: &Path) -> Result<()> {
    let mut csv = csv::Reader::from_path(input)?;
    let headers = csv.headers()?;
    let positions = |names: &[String]| {
        names
            .iter()
            .map(|name| {
                headers
                    .iter()
                    .position(|h| h == name)
                    .context("missing column")
            })
            .collect::<Result<Vec<_>>>()
    };
    let schema = &model.profile().schema;
    let numbers = positions(&schema.features)?;
    let levels = positions(&schema.categorical)?;
    let file = |ext| File::create_new(out.with_extension(ext)).map(BufWriter::new);
    let mut values = file("f32")?;
    // The user/film table is two-hot. Never materialize its full dense array.
    let mut sparse = if numbers.is_empty() {
        let mut offsets = file("ptr")?;
        offsets.write_all(&0u32.to_le_bytes())?;
        Some((file("col")?, offsets, 0u32))
    } else {
        None
    };
    let mut rows = 0;
    for row in csv.records() {
        let row = row?;
        let x = numbers
            .iter()
            .map(|&i| {
                let v = row[i].trim();
                if v.is_empty() {
                    Ok(None)
                } else {
                    v.parse::<f32>().map(Some)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let c = levels.iter().map(|&i| Some(&row[i])).collect::<Vec<_>>();
        let batch = [Row::new(&x, &c)];
        if let Some((cols, ptr, count)) = &mut sparse {
            for &(j, v) in model.transform_sparse(&batch, BUDGET)?.row(0)? {
                cols.write_all(&j.to_le_bytes())?;
                values.write_all(&v.to_le_bytes())?;
                *count = count.checked_add(1).context("too many entries")?;
            }
            ptr.write_all(&count.to_le_bytes())?;
        } else {
            for value in model.transform_batch(&batch)?.as_flat() {
                values.write_all(&value.to_le_bytes())?;
            }
        }
        rows += 1;
    }
    if let Some((mut cols, mut ptr, _)) = sparse {
        cols.flush()?;
        ptr.flush()?;
    }
    values.flush()?;
    println!(
        "{}",
        json!({"rows":rows, "width":model.profile().inputs(), "peak_rss_bytes":peak()})
    );
    Ok(())
}

fn csr(m: Matrix) -> Result<CsrMatrix> {
    let pairs = m.columns.into_iter().map(|j| j as u32).zip(m.x).collect();
    CsrMatrix::from_csr_parts(m.width, m.offsets, pairs)
}

fn fit(args: &Args, direct: bool, epochs: usize) -> Result<()> {
    let labels = |part| -> Result<Vec<usize>> {
        args.labels(part)?
            .into_iter()
            .map(|v| {
                ensure!(v >= 0. && v.fract() == 0. && v < args.classes as f32);
                Ok(v as usize)
            })
            .collect()
    };
    let matrix = |part: &str| {
        if direct {
            sparse::read(&args.data.join(part), args.width, BUDGET)
        } else {
            csr(args.matrix(part)?)
        }
    };
    let train = matrix("fit")?;
    let valid = matrix("valid")?;
    let mut config = Config::new(Architecture::Logistic, args.classes);
    config.epochs = epochs;
    config.seed = args.seed;
    let fit = config.fit(
        (&train, &labels("fit")?),
        (&valid, &labels("valid")?),
        BUDGET,
    )?;
    let names = |n| (0..n).map(|i: usize| i.to_string()).collect::<Vec<_>>();
    let digest = fit
        .model
        .save(&args.model, &names(args.width), &names(args.classes))?;
    println!(
        "{}",
        json!({"selected":fit.best_epoch, "epochs":fit.history.len(),
        "validation_loss":fit.history.iter().map(|e| e.validation_loss).collect::<Vec<_>>(),
        "content_sha256":digest, "peak_rss_bytes":peak()})
    );
    Ok(())
}

fn main() -> Result<()> {
    let Native {
        args,
        direct_csr,
        epochs,
    } = Native::parse();
    ensure!(
        args.action == "fit" || (!direct_csr && epochs.is_none()),
        "CSR reader and epoch options require fit"
    );
    if args.action == "fit" {
        ensure!((2..=256).contains(&args.classes), "invalid class count");
        return fit(&args, direct_csr, epochs.unwrap_or(16));
    }
    let start = Instant::now();
    if args.action != "encode" && args.data.join("probe.ptr").exists() && args.classes > 0 {
        let classifier = Classifier::load(&args.model, BUDGET)?.model;
        return args.predict(start, csr, |m| {
            Ok(classifier
                .predict_proba(m, BUDGET)?
                .as_flat()
                .iter()
                .copied()
                .map(f64::from)
                .collect())
        });
    }
    let model = Predictor::load(&args.model, Backend::Cpu)?;
    if args.action == "encode" {
        return encode(
            &model,
            &args.data,
            args.output.as_deref().context("missing destination")?,
        );
    }
    let score = |rows: Vec<Prediction>| -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(rows.len() * args.classes.max(1));
        for row in rows {
            match row {
                Prediction::Regression { prediction } => out.push(prediction),
                Prediction::Classification { probabilities, .. } => out.extend(probabilities),
                _ => anyhow::bail!("ranking is a different track"),
            }
        }
        Ok(out)
    };
    if args.data.join("probe.ptr").exists() {
        args.predict(start, csr, |m| score(model.predict_sparse(m)?))
    } else {
        args.predict(
            start,
            |m| DenseMatrix::from_flat(m.width, m.x),
            |m| score(model.predict_transformed(m)?),
        )
    }
}
