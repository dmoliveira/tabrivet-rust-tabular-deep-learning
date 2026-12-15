//! Four-class News reference. The dispatcher loads XGBoost before entry.
use super::news_data::{Probabilities, WIDTH, read_rows};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fs::File, io::Write, path::Path, time::Instant};
use xgb::{Booster, DMatrix};

fn matrix(data: &Path, split: &str) -> Result<DMatrix> {
    let mut indices = Vec::new();
    let mut offsets = vec![0];
    let labels = read_rows(data, split, |row| {
        indices.extend_from_slice(row);
        offsets.push(indices.len());
        Ok(())
    })?;
    let mut m = DMatrix::from_csr(&offsets, &indices, &vec![1.; indices.len()], Some(WIDTH))?;
    ensure!(m.shape() == (labels.len(), WIDTH), "wrong {split} shape");
    m.set_labels(&labels.into_iter().map(f32::from).collect::<Vec<_>>())?;
    Ok(m)
}

pub fn fit(data: &Path, dir: &Path, seed: u64) -> Result<()> {
    let start = Instant::now();
    let path = dir.join("trees.ubj");
    ensure!(!path.try_exists()?, "trees.ubj already exists");
    let train = matrix(data, "train")?;
    let validation = matrix(data, "validation")?;
    ensure!(
        train.num_cols() == validation.num_cols(),
        "validation width mismatch"
    );
    let mut booster = Booster::new_with_cached_dmats(&Default::default(), &[&train, &validation])?;
    for (key, value) in [
        ("booster", "gbtree"),
        ("device", "cpu"),
        ("tree_method", "hist"),
        ("objective", "multi:softprob"),
        ("num_class", "4"),
        ("eval_metric", "mlogloss"),
        ("boost_from_average", "1"),
        ("nthread", "1"),
        ("eta", "0.2"),
        ("max_depth", "6"),
        ("seed", &seed.to_string()),
    ] {
        booster.set_param(key, value)?;
    }
    let mut losses = Vec::new();
    let (mut best, mut selected) = (f32::INFINITY, 0);
    for epoch in 1..=300 {
        booster.update(&train, epoch - 1)?;
        let scores = booster.evaluate(&validation)?;
        let loss = *scores
            .get("mlogloss")
            .context("missing validation mlogloss")?;
        ensure!(loss.is_finite(), "invalid validation mlogloss");
        losses.push(loss);
        if loss < best {
            best = loss;
            selected = epoch;
        }
        if epoch - selected == 25 {
            break;
        }
    }
    let mut model = booster.slice(0, selected)?;
    model.set_param("nthread", "1")?;
    // Default multiclass gbtree grows one tree per class per round.
    ensure!(
        model.dump_model_vec(false)?.len() == selected as usize * 4,
        "wrong slice length"
    );
    model.set_attribute("news_columns", &train.num_cols().to_string())?;
    let bytes = model.save_buffer(true)?;
    File::create_new(path)?.write_all(&bytes)?;
    println!(
        "{}",
        json!({
            "best_epoch": selected, "validation_loss": losses,
            "fit_seconds": start.elapsed().as_secs_f64(),
            "peak_rss_bytes": proc_memstat::snapshot().peak_rss.filter(|&n| n > 0),
        })
    );
    Ok(())
}

pub fn predict(data: &Path, dir: &Path, split: &str) -> Result<()> {
    let start = Instant::now();
    ensure!(
        matches!(split, "validation" | "test"),
        "invalid prediction split"
    );
    ensure!(
        !dir.join(format!("{split}.csv")).try_exists()?,
        "CSV already exists"
    );
    let mut model = Booster::load(dir.join("trees.ubj"))?;
    model.set_param("nthread", "1")?;
    model.set_param("device", "cpu")?;
    let m = matrix(data, split)?;
    ensure!(
        model.get_attribute("news_columns")? == Some(m.num_cols().to_string()),
        "wrong {split} width"
    );
    let scores = model.predict(&m)?;
    ensure!(scores.len() == m.num_rows() * 4, "wrong prediction shape");
    let mut output = Probabilities::new(dir, split)?;
    for row in scores.as_chunks::<4>().0 {
        output.push(row)?;
    }
    output.finish(m.num_rows())?;
    println!(
        "{}",
        json!({
            "rows": m.num_rows(), "predict_seconds": start.elapsed().as_secs_f64(),
            "peak_rss_bytes": proc_memstat::snapshot().peak_rss.filter(|&n| n > 0),
        })
    );
    Ok(())
}
