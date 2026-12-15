//! Export every state of the small word editor, outside the lesson timer.
//! The manual only looks up predictions from the two saved Rust models.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tabrivet::{features::BinaryVocabulary, matrix::classifier::Classifier};

const WORDS: [&str; 6] = ["robot", "band", "stage", "chip", "sales", "clinic"];
const BUDGET: usize = 1 << 20;

#[derive(Serialize, Deserialize)]
struct State {
    logistic: [f32; 4],
    relu: [f32; 4],
    hidden: [f32; 6],
}

impl State {
    fn numbers(&self) -> impl Iterator<Item = &f32> {
        self.logistic.iter().chain(&self.relu).chain(&self.hidden)
    }
}

#[derive(Serialize, Deserialize)]
struct Guide {
    words: Vec<String>,
    topics: Vec<String>,
    states: Vec<State>,
}

pub fn export(dir: &Path, expected: Option<PathBuf>) -> Result<()> {
    let load = |name: &str| Classifier::load(&dir.join(name).join("best.safetensors"), BUDGET);
    let a = load("logistic")?;
    let b = load("relu32")?;
    ensure!(a.features == b.features && a.labels == b.labels);
    let vocab = BinaryVocabulary::from_terms(a.features, Default::default())?;
    let mut states = Vec::new();
    for mask in 0usize..1 << WORDS.len() {
        let text = WORDS
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| (mask & (1 << i) != 0).then_some(w))
            .collect::<Vec<_>>()
            .join(" ");
        let x = vocab.transform([text], BUDGET)?;
        ensure!(x.row(0)?.len() == mask.count_ones() as usize);
        states.push(State {
            logistic: a.model.predict_proba(&x, BUDGET)?.row(0)?.try_into()?,
            relu: b.model.predict_proba(&x, BUDGET)?.row(0)?.try_into()?,
            hidden: b.model.embed(&x, BUDGET)?.row(0)?[..6].try_into()?,
        });
    }
    let guide = Guide {
        words: WORDS.map(String::from).into(),
        topics: b.labels,
        states,
    };
    fs::write(dir.join("headlines.json"), serde_json::to_vec(&guide)?)?;
    if let Some(path) = expected {
        let published: Guide = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(
            guide.words == published.words
                && guide.topics == published.topics
                && guide.states.len() == published.states.len()
        );
        for (mask, (a, b)) in guide.states.iter().zip(&published.states).enumerate() {
            ensure!(
                a.numbers()
                    .zip(b.numbers())
                    .all(|(x, y)| (x - y).abs() < 1e-5),
                "headline switch {mask} differs from the manual"
            );
        }
        println!(
            "Checked all {} word combinations against the manual.",
            guide.states.len()
        );
    }
    Ok(())
}
