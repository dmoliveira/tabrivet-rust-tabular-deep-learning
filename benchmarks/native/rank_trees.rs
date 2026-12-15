//! Supply group boundaries to XGBoost and select the earliest minimum of
//! 1 − NDCG@10. The built-in evaluation need not use our zero-gain rule.
use super::{floats, matrix, worker};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{fs, path::Path, time::Instant};
use xgb::{Booster, DMatrix};

fn grouped(dir: &Path, split: &str, features: usize) -> Result<(DMatrix, Vec<u32>)> {
    let mut data = matrix(dir, split, features)?;
    let counts = worker::groups(&dir.join(format!("{split}.groups")))?;
    let mut ptr = vec![0u32];
    for &count in &counts {
        ptr.push(
            ptr.last()
                .unwrap()
                .checked_add(count)
                .ok_or_else(|| anyhow::anyhow!("too many rows"))?,
        );
    }
    ensure!(ptr.last().copied() == Some(u32::try_from(data.num_rows())?));
    data.set_group(&counts)?;
    ensure!(data.get_group()? == ptr, "DMatrix query boundaries changed");
    ensure!(
        data.get_labels()?
            .iter()
            .all(|&y| (0.0..=31.0).contains(&y) && y.fract() == 0.)
    );
    Ok((data, ptr))
}

fn dcg(y: &[f32], top: &[usize]) -> f64 {
    top.iter()
        .enumerate()
        .map(|(r, &i)| f64::from((1u32 << y[i] as u32) - 1) / ((r + 2) as f64).log2())
        .sum()
}

pub(super) fn fit(dir: &Path, features: usize, seed: u64, path: &Path) -> Result<()> {
    ensure!(!path.try_exists()? && features > 0);
    let (train, _) = grouped(dir, "train", features)?;
    let (valid, ptr) = grouped(dir, "validation", features)?;
    let y = valid.get_labels()?;
    let mut eligible = Vec::new();
    for pair in ptr.windows(2) {
        let rows = pair[0] as usize..pair[1] as usize;
        let labels = &y[rows.clone()];
        let ideal = dcg(labels, &worker::first_ten(labels)?);
        if ideal > 0. {
            eligible.push((rows, ideal));
        }
    }
    ensure!(!eligible.is_empty());
    let mut booster = Booster::new_with_cached_dmats(&Default::default(), &[&train, &valid])?;
    for (key, value) in [
        ("booster", "gbtree"),
        ("device", "cpu"),
        ("tree_method", "hist"),
        ("objective", "rank:ndcg"),
        ("ndcg_exp_gain", "1"),
        ("nthread", "1"),
        ("eta", "0.05"),
        ("seed", &seed.to_string()),
    ] {
        booster.set_param(key, value)?;
    }
    let (mut best, mut selected) = (f64::INFINITY, 0);
    let mut history = Vec::new();
    for i in 0..500 {
        booster.update(&train, i)?;
        let scores = booster.predict(&valid)?;
        ensure!(scores.len() == y.len() && scores.iter().all(|s| s.is_finite()));
        let mut sum = 0.;
        for (rows, ideal) in &eligible {
            let top = worker::first_ten(&scores[rows.clone()])?;
            sum += (dcg(&y[rows.clone()], &top) / ideal).min(1.);
        }
        let loss = 1. - sum / eligible.len() as f64;
        history.push(loss);
        if loss < best {
            best = loss;
            selected = i + 1;
        }
        if i + 1 == selected + 25 {
            break;
        }
    }
    let mut model = booster.slice(0, selected)?;
    model.set_param("nthread", "1")?;
    model.save(path)?;
    println!(
        "{}",
        json!({
            "selected": selected, "validation_loss": history,
            "peak_rss_bytes":proc_memstat::snapshot().peak_rss.filter(|&n| n > 0)
        })
    );
    Ok(())
}

fn load(path: &Path) -> Result<Booster> {
    let mut model = Booster::load(path)?;
    model.set_param("device", "cpu")?;
    model.set_param("nthread", "1")?;
    Ok(model)
}

pub(super) fn predict(path: &Path, input: &Path, features: usize, output: &Path) -> Result<()> {
    let model = load(path)?;
    let x = floats(input)?;
    ensure!(features > 0 && x.len().is_multiple_of(features));
    let rows = x.len() / features;
    let matrix = DMatrix::from_dense(&x, rows)?;
    drop(x);
    let scores = model.predict(&matrix)?;
    ensure!(scores.len() == rows);
    let mut out = csv::Writer::from_writer(fs::File::create_new(output)?);
    out.write_record(["score"])?;
    for score in scores {
        ensure!(score.is_finite());
        out.serialize(f64::from(score))?;
    }
    out.flush()?;
    println!(
        "{}",
        json!({"rows":rows, "peak_rss_bytes":proc_memstat::snapshot().peak_rss.filter(|&n| n > 0)})
    );
    Ok(())
}

pub(super) fn time(args: worker::Args) -> Result<()> {
    let queries = args.queries(Ok)?;
    let start = Instant::now();
    let model = load(&args.model)?;
    args.rank(start.elapsed(), |i| {
        let x = &queries[i];
        let batch = DMatrix::from_dense(x, x.len() / args.features)?;
        Ok(model.predict(&batch)?)
    })
}
