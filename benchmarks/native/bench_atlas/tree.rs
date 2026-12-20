//! Same encoded inputs and output layout, with an isolated CPU XGBoost runtime.
mod common;
use anyhow::{Context, Result, ensure};
use clap::Parser;
use common::{Args, Matrix, peak};
use serde_json::json;
use std::{env, time::Instant};
use xgb::{Booster, DMatrix};

fn matrix(m: &Matrix) -> Result<DMatrix> {
    let result = if m.offsets.is_empty() {
        DMatrix::from_dense(&m.x, m.rows())?
    } else {
        DMatrix::from_csr(&m.offsets, &m.columns, &m.x, Some(m.width))?
    };
    ensure!(
        result.shape() == (m.rows(), m.width),
        "XGBoost shape mismatch"
    );
    Ok(result)
}

fn fit(args: &Args) -> Result<()> {
    ensure!(!args.model.try_exists()?);
    let mut probe = Booster::new(&Default::default())?;
    probe.set_param("num_feature", "1")?;
    let version = serde_json::from_slice::<serde_json::Value>(&probe.save_buffer(false)?)?;
    // The original study stays pinned. Only the refit study opts into 3.2.0.
    let expected = match env::var_os("ATLAS_XGBOOST_VERSION").as_deref() {
        None => [3, 4, 1],
        Some(v) if v == "3.2.0" => [3, 2, 0],
        Some(v) if v == "3.4.1" => [3, 4, 1],
        _ => anyhow::bail!("unsupported ATLAS_XGBOOST_VERSION"),
    };
    ensure!(
        version["version"] == json!(expected),
        "expected XGBoost {expected:?}"
    );
    let labeled = |part| -> Result<DMatrix> {
        let mut d = matrix(&args.matrix(part)?)?;
        let labels = args.labels(part)?;
        ensure!(d.num_rows() == labels.len());
        d.set_labels(&labels)?;
        Ok(d)
    };
    let train = labeled("fit")?;
    let valid = labeled("valid")?;
    let (objective, metric) = match args.classes {
        0 => ("reg:squarederror", "rmse"),
        2 => ("binary:logistic", "logloss"),
        _ => ("multi:softprob", "mlogloss"),
    };
    let mut tree = Booster::new_with_cached_dmats(&Default::default(), &[&train, &valid])?;
    for (k, v) in [
        ("device", "cpu"),
        ("nthread", "1"),
        ("tree_method", "hist"),
        ("max_depth", "6"),
        ("eta", "0.1"),
        ("subsample", "0.9"),
        ("colsample_bytree", "0.9"),
        ("seed", &args.seed.to_string()),
        ("objective", objective),
        ("eval_metric", metric),
    ] {
        tree.set_param(k, v)?;
    }
    if args.classes > 2 {
        tree.set_param("num_class", &args.classes.to_string())?;
    }
    let limit = match args.data.file_name().and_then(|name| name.to_str()) {
        Some("news" | "imdb") => 60,
        Some("arxiv") => 40,
        Some("cifar" | "taxi" | "rossmann") => 60,
        Some("cover" | "fashion") => 100,
        _ => 200,
    };
    let (mut best, mut selected) = (f32::INFINITY, 0);
    let mut curve = Vec::new();
    for i in 1..=limit {
        tree.update(&train, i - 1)?;
        let loss = *tree
            .evaluate(&valid)?
            .get(metric)
            .context("missing validation metric")?;
        ensure!(loss.is_finite());
        curve.push(loss);
        if loss < best {
            best = loss;
            selected = i;
        }
        if i - selected == 20 {
            break;
        }
    }
    let model = tree.slice(0, selected)?;
    model.save(&args.model)?;
    println!(
        "{}",
        json!({"selected":selected, "epochs":curve.len(), "validation_loss":curve,
                         "version":version["version"], "peak_rss_bytes":peak()})
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();
    let lib = env::var_os("ATLAS_XGBOOST").context("set ATLAS_XGBOOST to the runtime library")?;
    xgb::load_library(lib).map_err(anyhow::Error::msg)?;
    if args.action == "fit" {
        return fit(&args);
    }
    let mut model = Booster::load(&args.model)?;
    model.set_param("device", "cpu")?;
    model.set_param("nthread", "1")?;
    args.predict(start, Ok, |m| {
        // A new handle per prediction prevents result-cache hits.
        let raw = model.predict(&matrix(m)?)?;
        if args.classes == 2 {
            Ok(raw
                .into_iter()
                .map(f64::from)
                .flat_map(|p| [1. - p, p])
                .collect())
        } else {
            Ok(raw.into_iter().map(f64::from).collect())
        }
    })
}
