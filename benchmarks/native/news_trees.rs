//! Sparse text references. The dispatcher loads XGBoost before entry.
use super::news_data::{Probabilities, Task, read_rows};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{fs::File, io::Write, path::Path, time::Instant};
use xgb::{Booster, DMatrix};

impl Task {
    fn columns_key(self) -> &'static str {
        match self {
            Self::News => "news_columns",
            Self::Sentiment => "sentiment_columns",
        }
    }

    fn outputs(self) -> usize {
        match self {
            Self::News => 4,
            Self::Sentiment => 1, // binary:logistic returns only P(positive).
        }
    }
}

fn matrix(task: Task, data: &Path, split: &str) -> Result<DMatrix> {
    let mut indices = Vec::new();
    let mut offsets = vec![0];
    let (labels, width) = read_rows(task, data, split, |row| {
        indices.extend_from_slice(row);
        offsets.push(indices.len());
        Ok(())
    })?;
    let mut m = DMatrix::from_csr(&offsets, &indices, &vec![1.; indices.len()], Some(width))?;
    ensure!(m.shape() == (labels.len(), width), "wrong {split} shape");
    m.set_labels(&labels.into_iter().map(f32::from).collect::<Vec<_>>())?;
    Ok(m)
}

pub fn fit(task: Task, data: &Path, dir: &Path, seed: u64) -> Result<()> {
    let start = Instant::now();
    let path = dir.join("trees.ubj");
    ensure!(!path.try_exists()?, "trees.ubj already exists");
    let train = matrix(task, data, "train")?;
    let validation = matrix(task, data, "validation")?;
    ensure!(
        train.num_cols() == validation.num_cols(),
        "validation width mismatch"
    );
    let mut booster = Booster::new_with_cached_dmats(&Default::default(), &[&train, &validation])?;
    for (key, value) in [
        ("booster", "gbtree"),
        ("device", "cpu"),
        ("tree_method", "hist"),
    ] {
        booster.set_param(key, value)?;
    }
    let (metric, rounds) = match task {
        Task::News => {
            booster.set_param("objective", "multi:softprob")?;
            booster.set_param("num_class", "4")?;
            ("mlogloss", 300)
        }
        Task::Sentiment => {
            booster.set_param("objective", "binary:logistic")?;
            booster.set_param("subsample", "1")?;
            ("logloss", 200)
        }
    };
    for (key, value) in [
        ("eval_metric", metric),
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
    for epoch in 1..=rounds {
        booster.update(&train, epoch - 1)?;
        let scores = booster.evaluate(&validation)?;
        let loss = *scores
            .get(metric)
            .with_context(|| format!("missing validation {metric}"))?;
        ensure!(loss.is_finite(), "invalid validation {metric}");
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
    // Default gbtree grows one tree per output per round.
    ensure!(
        model.dump_model_vec(false)?.len() == selected as usize * task.outputs(),
        "wrong slice length"
    );
    model.set_attribute(task.columns_key(), &train.num_cols().to_string())?;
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

pub fn predict(task: Task, data: &Path, dir: &Path, split: &str) -> Result<()> {
    let start = Instant::now();
    task.dimensions(split)?;
    ensure!(
        task != Task::News || split != "train",
        "invalid prediction split"
    );
    ensure!(
        !dir.join(format!("{split}.csv")).try_exists()?,
        "CSV already exists"
    );
    let mut model = Booster::load(dir.join("trees.ubj"))?;
    model.set_param("nthread", "1")?;
    model.set_param("device", "cpu")?;
    let m = matrix(task, data, split)?;
    ensure!(
        model.get_attribute(task.columns_key())? == Some(m.num_cols().to_string()),
        "wrong {split} width"
    );
    let scores = model.predict(&m)?;
    ensure!(
        scores.len() == m.num_rows() * task.outputs(),
        "wrong prediction shape"
    );
    let mut output = Probabilities::new(task, dir, split)?;
    for row in scores.chunks_exact(task.outputs()) {
        match task {
            Task::News => output.push(row)?,
            Task::Sentiment => output.push(&[1. - row[0], row[0]])?,
        }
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
