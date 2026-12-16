//! Train `examples/reviews/hidden.yaml`, then pass its SafeTensors path.
//! Compare the tone of each new review with a sentence from training.
use anyhow::{Context, Result, ensure};
use std::path::PathBuf;
use tabrivet::{matrix::classifier::Architecture, ranking::CosineIndex, text::Predictor};

fn reviews(path: &str) -> Result<Vec<String>> {
    let mut csv = csv::Reader::from_path(path)?;
    ensure!(csv.headers()?.iter().eq(["label", "text"]));
    Ok(csv
        .records()
        .map(|record| record.map(|r| r[1].to_owned()))
        .collect::<csv::Result<_>>()?)
}

fn main() -> Result<()> {
    let path = PathBuf::from(std::env::args_os().nth(1).context("pass the model path")?);
    let model = Predictor::load(&path)?;
    ensure!(
        matches!(
            model.classifier().shape().architecture,
            Architecture::Relu { .. }
        ),
        "train examples/reviews/hidden.yaml to get hidden vectors"
    );
    let positive = model
        .labels()
        .iter()
        .position(|s| s == "positive")
        .context("missing positive label")?;
    let mut session = model.session()?;

    // Build the small catalog once. Never index the incoming queries.
    let mut titles = Vec::new();
    let mut vectors = Vec::new();
    for text in reviews("examples/reviews/train.csv")? {
        let vector = session.embed_one(&text)?;
        if vector.iter().any(|&v| v != 0.) {
            titles.push(text);
            vectors.push(vector.to_vec());
        }
    }
    let index = CosineIndex::new(vectors)?;
    let mut out = csv::Writer::from_writer(std::io::stdout().lock());
    out.write_record(["text", "p_positive", "closest_training_review", "cosine"])?;
    // ANCHOR: queries
    for text in reviews("examples/reviews/new.csv")? {
        let answer = session.predict_with_embedding(&text)?;
        let p = answer.probabilities[positive];
        // Cosine is undefined for a zero vector. Keep the prediction.
        if answer.embedding.iter().all(|&v| v == 0.) {
            out.serialize((&text, p, "", ""))?;
        } else {
            let (i, similarity) = index.search(answer.embedding, 1)?[0];
            out.serialize((&text, p, &titles[i], similarity))?;
        }
    }
    // ANCHOR_END: queries
    out.flush()?;
    Ok(())
}
