//! Fresh-process worker for `cargo xtask letter-neighbors`.
#[cfg(feature = "torch")]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("letter_neighbors requires the native CPU build")
}

#[cfg(not(feature = "torch"))]
fn main() -> anyhow::Result<()> {
    native::run()
}

#[cfg(not(feature = "torch"))]
mod native {
    use anyhow::{Result, bail, ensure};
    use clap::{Parser, ValueEnum};
    use serde::Serialize;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::{fs, path::PathBuf, time::Instant};
    use tabrivet::{Backend, Embeddings, Prediction, Predictor, Row, ranking::CosineIndex};

    const TRAIN: usize = 12_136;
    const VALIDATION: usize = 1_891;
    const K: usize = 10;

    #[derive(Clone, Copy, ValueEnum, Serialize)]
    #[serde(rename_all = "lowercase")]
    enum Space {
        Inputs,
        Embeddings,
    }

    #[derive(Clone, Copy, ValueEnum, Serialize)]
    #[serde(rename_all = "lowercase")]
    enum Mode {
        Single,
        Batch,
        Parallel,
    }

    #[derive(Clone, Copy, ValueEnum, Serialize)]
    #[serde(rename_all = "lowercase")]
    enum Preparation {
        Full,
        Chunked,
    }

    #[derive(Parser)]
    struct Args {
        model: PathBuf,
        #[arg(long, value_enum)]
        space: Space,
        #[arg(long, value_enum)]
        mode: Mode,
        #[arg(long, value_enum, default_value = "chunked")]
        prepare: Preparation,
    }

    struct Split {
        vectors: Embeddings,
        labels: Vec<usize>,
        csv_sha256: String,
        matrix_sha256: String,
    }

    fn load(
        model: &Predictor,
        space: Space,
        prepare: Preparation,
        path: &str,
        count: usize,
    ) -> Result<Split> {
        let bytes = fs::read(path)?;
        let mut csv = csv::Reader::from_reader(bytes.as_slice());
        let mut records = csv.deserialize::<(usize, [f32; 16])>();
        let batch = match prepare {
            Preparation::Full => count,
            Preparation::Chunked => 512,
        };
        let width = match space {
            Space::Inputs => 32,
            Space::Embeddings => 96,
        };
        let mut labels = Vec::with_capacity(count);
        let mut features = Vec::with_capacity(batch);
        let mut flat = Vec::new();
        for start in (0..count).step_by(batch) {
            features.clear();
            for record in records.by_ref().take(batch) {
                let (label, values) = record?;
                ensure!(label < 26, "invalid class in {path}");
                labels.push(label);
                features.push(values.map(Some));
            }
            ensure!(
                features.len() == batch.min(count - start),
                "unexpected row count in {path}"
            );
            let rows = features
                .iter()
                .map(|x| Row::new(x, &[]))
                .collect::<Vec<_>>();
            let part = match space {
                Space::Inputs => model.transform_batch(&rows)?,
                Space::Embeddings => model.embed_batch(&rows)?,
            };
            ensure!(part.shape() == (rows.len(), width));
            if batch == count {
                flat = part.into_flat();
            } else {
                if start == 0 {
                    flat.reserve_exact(count * width);
                }
                flat.extend_from_slice(part.as_flat());
            }
        }
        ensure!(records.next().is_none(), "extra rows in {path}");
        let vectors = Embeddings::from_flat(width, flat)?;
        let mut hash = Sha256::new();
        for value in vectors.as_flat() {
            hash.update(value.to_le_bytes());
        }
        Ok(Split {
            vectors,
            labels,
            csv_sha256: hex::encode(Sha256::digest(&bytes)),
            matrix_sha256: hex::encode(hash.finalize()),
        })
    }

    fn check_pairs(
        pairs: &[(usize, f64)],
        train: &[usize],
        validation: &[usize],
    ) -> Result<([usize; K], String)> {
        let (lists, remainder) = pairs.as_chunks::<K>();
        ensure!(remainder.is_empty() && lists.len() == validation.len());
        let mut counts = [0; K];
        let mut hash = Sha256::new();
        for (hits, &label) in lists.iter().zip(validation) {
            for (rank, &(id, score)) in hits.iter().enumerate() {
                ensure!(id < train.len() && (-1.0..=1.0).contains(&score));
                ensure!(!hits[..rank].iter().any(|&(other, _)| other == id));
                if rank > 0 {
                    let (prev_id, prev) = hits[rank - 1];
                    ensure!(prev > score || (prev == score && prev_id < id));
                }
                hash.update((id as u64).to_le_bytes());
                hash.update(score.to_le_bytes());
                counts[rank] += usize::from(train[id] == label);
            }
        }
        for rank in 1..K {
            counts[rank] += counts[rank - 1];
        }
        Ok((counts, hex::encode(hash.finalize())))
    }

    fn check_network(
        model: &Predictor,
        validation: &Split,
        pairs: &[(usize, f64)],
        train: &[usize],
    ) -> Result<(usize, usize, String)> {
        let predictions = model.predict_embeddings(&validation.vectors)?;
        ensure!(predictions.len() == VALIDATION);
        let mut hits = 0;
        let mut both = 0;
        let mut hash = Sha256::new();
        for (i, (result, &label)) in predictions.into_iter().zip(&validation.labels).enumerate() {
            let Prediction::Classification {
                prediction,
                probabilities,
            } = result
            else {
                bail!("expected letter probabilities")
            };
            ensure!(probabilities.len() == 26);
            hits += usize::from(prediction == label);
            both += usize::from(prediction == label && train[pairs[i * K].0] == label);
            for p in probabilities {
                ensure!(p.is_finite());
                hash.update(p.to_le_bytes());
            }
        }
        Ok((hits, both, hex::encode(hash.finalize())))
    }

    pub fn run() -> Result<()> {
        let Args {
            model,
            space,
            mode,
            prepare,
        } = Args::parse();
        let threads = if matches!(mode, Mode::Parallel) { 4 } else { 1 };
        let start = Instant::now();
        let model = Predictor::load(&model, Backend::Cpu)?.with_threads(1)?;
        let profile = model.profile();
        ensure!(
            profile.inputs() == 32
                && profile.model.width == 96
                && profile.schema.classes == Some(26)
        );
        let train = load(&model, space, prepare, "examples/letters/train.csv", TRAIN)?;
        let validation = load(
            &model,
            space,
            prepare,
            "examples/letters/validation.csv",
            VALIDATION,
        )?;
        let queries = &validation.vectors;
        let mut pairs = Vec::with_capacity(VALIDATION * K);
        let prepare_seconds = start.elapsed().as_secs_f64();

        let build = Instant::now();
        let index = CosineIndex::from_embeddings(train.vectors)?.with_threads(threads)?;
        let index_seconds = build.elapsed().as_secs_f64();

        let search = Instant::now();
        match mode {
            Mode::Single => {
                for query in queries.rows() {
                    pairs.extend_from_slice(&index.search(query, K)?);
                }
            }
            Mode::Batch | Mode::Parallel => index.search_each(queries, K, |_, hits| {
                pairs.extend_from_slice(hits);
                Ok(())
            })?,
        }
        let search_seconds = search.elapsed().as_secs_f64();

        let check = Instant::now();
        let (same_label_hits, pairs_sha256) =
            check_pairs(&pairs, &train.labels, &validation.labels)?;
        let (network_hits, both_correct, probabilities_sha256) = match space {
            Space::Inputs => (None, None, None),
            Space::Embeddings => {
                let (hits, both, hash) = check_network(&model, &validation, &pairs, &train.labels)?;
                (Some(hits), Some(both), Some(hash))
            }
        };
        let check_seconds = check.elapsed().as_secs_f64();
        let total_seconds = start.elapsed().as_secs_f64();
        println!(
            "{}",
            json!({
                "space": space, "mode": mode, "threads": threads, "prepare": prepare,
                "prepare_seconds": prepare_seconds, "index_seconds": index_seconds,
                "search_seconds": search_seconds, "check_seconds": check_seconds,
                "total_seconds": total_seconds,
                "report": {
                    "model_content_sha256": model.content_sha256(),
                    "train_sha256": train.csv_sha256, "validation_sha256": validation.csv_sha256,
                    "train_rows": TRAIN, "validation_rows": VALIDATION, "width": queries.width(), "k": K,
                    "catalog_sha256": train.matrix_sha256, "queries_sha256": validation.matrix_sha256,
                    "pairs_sha256": pairs_sha256, "same_label_hits": same_label_hits,
                    "network_hits": network_hits, "both_correct": both_correct, "probabilities_sha256": probabilities_sha256,
                }
            })
        );
        Ok(())
    }
}
