//! Enumerate edits in Rust, after recording lesson time and memory.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tabrivet::text::Predictor;

#[derive(Serialize, Deserialize)]
struct Review {
    words: Vec<String>,
    // Known features for each word considered in isolation.
    features: Vec<Vec<String>>,
    // Bit i means keep word i. Each model stores [negative, positive].
    probabilities: Vec<[[f32; 2]; 2]>,
}

fn edits(text: &str, models: &[Predictor; 2]) -> Result<Review> {
    let words: Vec<_> = text.split_whitespace().map(str::to_owned).collect();
    ensure!(
        (1..=5).contains(&words.len()) && words.iter().all(|s| s.chars().all(char::is_alphabetic))
    );
    let rich = models[1].vocabulary();
    let rows = rich.transform(&words, 1 << 20)?;
    let terms = rich.terms().collect::<Vec<_>>();
    let mut features = Vec::new();
    for i in 0..words.len() {
        features.push(
            rows.row(i)?
                .iter()
                .map(|&(j, _)| terms[j as usize].to_owned())
                .collect(),
        );
    }
    let mut probabilities: Vec<[[f32; 2]; 2]> = Vec::new();
    for mask in 0..1usize << words.len() {
        let edit = words
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (mask & (1 << i) != 0).then_some(s.as_str()))
            .collect::<Vec<_>>()
            .join(" ");
        probabilities.push([
            models[0].predict_one(&edit)?.try_into().unwrap(),
            models[1].predict_one(&edit)?.try_into().unwrap(),
        ]);
    }
    // The probes contain no repeated words. Removing one known word must
    // match disabling exactly its column in the words-only model.
    let plain = &models[0];
    let x = plain.vocabulary().transform([text], 1 << 20)?;
    let model = plain.classifier();
    let cost = model.shape().ablation_cost(x.row(0)?.len())?;
    let all = probabilities.len() - 1;
    for class in 0..2 {
        let base = model.ablate_row(&x, 0, class, cost, |e| {
            let i = words
                .iter()
                .position(|w| plain.vocabulary().column(&w.to_lowercase()) == Some(e.feature))
                .unwrap();
            ensure!(e.masked == probabilities[all ^ (1 << i)][0][class]);
            Ok(())
        })?;
        ensure!(base == probabilities[all][0][class]);
    }
    Ok(Review {
        words,
        features,
        probabilities,
    })
}

pub fn export(dir: &Path, expected: Option<PathBuf>) -> Result<()> {
    let load = |name: &str| Predictor::load(&dir.join(name).join("best.safetensors"));
    let models = [load("words")?, load("triples")?];
    ensure!(
        models
            .iter()
            .all(|m| m.labels() == ["negative", "positive"])
    );
    let mut csv = csv::Reader::from_path("../examples/reviews/new.csv")?;
    let mut guide = Vec::new();
    for record in csv.deserialize::<(String, String)>() {
        guide.push(edits(&record?.1, &models)?);
    }
    fs::write(dir.join("reviews.json"), serde_json::to_vec(&guide)?)?;
    if let Some(path) = expected {
        let published: Vec<Review> = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(published.len() == guide.len());
        let mut edits = 0;
        for (a, b) in guide.iter().zip(&published) {
            ensure!(
                a.words == b.words
                    && a.features == b.features
                    && a.probabilities.len() == b.probabilities.len()
            );
            for (p, q) in a.probabilities.iter().zip(&b.probabilities) {
                ensure!(
                    p.iter()
                        .flatten()
                        .zip(q.iter().flatten())
                        .all(|(x, y)| (x - y).abs() < 1e-5),
                    "review edit {edits} differs from the manual"
                );
                edits += 1;
            }
        }
        println!("Checked {edits} edits across both review models.");
    }
    Ok(())
}
