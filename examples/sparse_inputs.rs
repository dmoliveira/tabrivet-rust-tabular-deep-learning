//! Fresh lesson 10 validation pass for `xtask sparse-inputs` and `xtask embedding-reuse`.
#[cfg(feature = "torch")]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("sparse_inputs requires the native CPU build")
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
    use std::{
        fs::File,
        io::{self, Read},
        path::PathBuf,
        time::{Duration, Instant},
    };
    use tabrivet::{Backend, Embeddings, Prediction, Predictor, ProcessMemory, Row};

    const VISITORS: usize = 37_053;

    #[derive(Clone, Copy, ValueEnum, Serialize)]
    #[serde(rename_all = "lowercase")]
    enum Mode {
        Dense,
        Csr,
        Parallel,
    }

    #[derive(Clone, Copy, ValueEnum, Serialize)]
    #[serde(rename_all = "lowercase")]
    enum Pass {
        Separate,
        Reuse,
    }

    #[derive(Parser)]
    struct Args {
        model: PathBuf,
        #[arg(long, value_enum)]
        mode: Mode,
        #[arg(long)]
        batch: usize,
        /// Embed first for both arms of the reuse experiment. Without this
        /// flag, preserve the prediction-first order of the sparse study.
        #[arg(long, value_enum)]
        pass: Option<Pass>,
    }

    // Hash exactly the bytes consumed by the CSV reader, including the header.
    struct Validation(File, Sha256);

    impl Read for Validation {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.0.read(buf)?;
            self.1.update(&buf[..n]);
            Ok(n)
        }
    }

    struct Visitor<'a> {
        numeric: [Option<f32>; 4],
        categorical: [Option<&'a str>; 5],
        target: usize,
    }

    #[derive(Default)]
    struct Checks {
        inputs: Sha256,
        predictions: Sha256,
        embeddings: Sha256,
        examples: Vec<Vec<(u32, f32)>>,
        nonzero: usize,
        top1: usize,
        top3: usize,
        max_input_bytes: usize,
    }

    impl Checks {
        // Four normalized counts (none equals its fitted mean) and five one-hot
        // entries. Buffer just one canonical row so dense needs only one scan.
        fn input(&mut self, entries: impl Iterator<Item = (u32, f32)>) -> Result<()> {
            let mut row = [0_u8; 4 + 9 * 8];
            let mut n = 0;
            let mut example = (self.examples.len() < 10).then(|| Vec::with_capacity(9));
            for (channel, value) in entries {
                ensure!(n < 9 && value != 0., "unexpected encoded entry");
                if let Some(cells) = &mut example {
                    cells.push((channel, value));
                }
                let i = 4 + n * 8;
                row[i..i + 4].copy_from_slice(&channel.to_le_bytes());
                row[i + 4..i + 8].copy_from_slice(&value.to_le_bytes());
                n += 1;
            }
            ensure!(n == 9, "unexpected nonzero count");
            if let Some(cells) = example {
                self.examples.push(cells);
            }
            row[..4].copy_from_slice(&(n as u32).to_le_bytes());
            self.inputs.update(row);
            self.nonzero += n;
            Ok(())
        }

        fn outputs(
            &mut self,
            visitors: &[Visitor<'_>],
            predictions: &[Prediction],
            embeddings: &Embeddings,
        ) -> Result<()> {
            ensure!(
                predictions.len() == visitors.len() && embeddings.shape() == (visitors.len(), 32)
            );
            for (visitor, result) in visitors.iter().zip(predictions) {
                let Prediction::Classification {
                    prediction,
                    probabilities,
                } = result
                else {
                    bail!("expected next-section probabilities")
                };
                ensure!(probabilities.len() == 17);
                let y = visitor.target;
                let mut rank = 0;
                for (i, &p) in probabilities.iter().enumerate() {
                    self.predictions.update(p.to_le_bytes());
                    rank += usize::from(p > probabilities[y] || (p == probabilities[y] && i < y));
                }
                self.top1 += usize::from(*prediction == y);
                self.top3 += usize::from(rank < 3);
            }
            for value in embeddings.as_flat() {
                self.embeddings.update(value.to_le_bytes());
            }
            Ok(())
        }
    }

    fn measure<T>(total: &mut Duration, operation: impl FnOnce() -> Result<T>) -> Result<T> {
        let start = Instant::now();
        let result = operation();
        *total += start.elapsed();
        result
    }

    #[derive(Default)]
    struct Calls {
        predict: Duration,
        embed: Duration,
    }

    impl Calls {
        fn run(
            &mut self,
            model: &Predictor,
            pass: Option<Pass>,
            predict: impl FnOnce() -> Result<Vec<Prediction>>,
            embed: impl FnOnce() -> Result<Embeddings>,
        ) -> Result<(Vec<Prediction>, Embeddings)> {
            let Some(pass) = pass else {
                let scores = measure(&mut self.predict, predict)?;
                return Ok((scores, measure(&mut self.embed, embed)?));
            };
            let vectors = measure(&mut self.embed, embed)?;
            let scores = measure(&mut self.predict, || match pass {
                Pass::Separate => predict(),
                Pass::Reuse => model.predict_embeddings(&vectors),
            })?;
            Ok((scores, vectors))
        }
    }

    pub fn run() -> Result<()> {
        let Args {
            model,
            mode,
            batch,
            pass,
        } = Args::parse();
        ensure!(matches!(batch, 256 | 8192 | VISITORS));
        let start = Instant::now();
        let threads = if matches!(mode, Mode::Parallel) { 4 } else { 1 };
        let model = Predictor::load(&model, Backend::Cpu)?.with_threads(threads)?;
        let profile = model.profile();
        ensure!(
            profile.inputs() == 103
                && profile.model.width == 32
                && profile.model.blocks == 1
                && profile.schema.classes == Some(17)
                && profile.schema.features == ["distinct", "switches", "streak", "last_count"]
                && profile.schema.categorical == ["lag5", "lag4", "lag3", "lag2", "lag1"],
            "expected a lesson 10 next-section classifier"
        );
        let ids: [String; 17] = std::array::from_fn(|i| i.to_string());
        let mut csv = csv::Reader::from_reader(Validation(
            File::open("examples/msnbc/validation.csv")?,
            Sha256::new(),
        ));
        let mut records = csv.deserialize::<[u8; 10]>();
        let mut checks = Checks::default();
        let [mut transform, mut check] = [Duration::ZERO; 2];
        let mut calls = Calls::default();
        for first in (0..VISITORS).step_by(batch) {
            let len = batch.min(VISITORS - first);
            let mut visitors = Vec::with_capacity(len);
            for record in records.by_ref().take(len) {
                let [a, b, c, d, e, f, g, h, i, y] = record?;
                ensure!([a, b, c, d, e, y].into_iter().all(|v| v < 17));
                visitors.push(Visitor {
                    numeric: [f, g, h, i].map(|v| Some(f32::from(v))),
                    categorical: [a, b, c, d, e].map(|v| Some(ids[v as usize].as_str())),
                    target: y as usize,
                });
            }
            ensure!(visitors.len() == len, "short validation file");
            let rows = visitors
                .iter()
                .map(|v| Row::new(&v.numeric, &v.categorical))
                .collect::<Vec<_>>();

            // The check stage includes the dense nonzero scan, all three
            // canonical digests and hit counting. No checks enter kernel times.
            match mode {
                Mode::Dense => {
                    let x = measure(&mut transform, || model.transform_batch(&rows))?;
                    let (p, z) = calls.run(
                        &model,
                        pass,
                        || model.predict_transformed(&x),
                        || model.embed_transformed(&x),
                    )?;
                    measure(&mut check, || {
                        ensure!(x.shape() == (len, 103));
                        checks.max_input_bytes =
                            checks.max_input_bytes.max(size_of_val(x.as_flat()));
                        for row in x.rows() {
                            checks.input(
                                row.iter()
                                    .enumerate()
                                    .filter_map(|(i, &v)| (v != 0.).then_some((i as u32, v))),
                            )?;
                        }
                        checks.outputs(&visitors, &p, &z)
                    })?;
                }
                Mode::Csr | Mode::Parallel => {
                    let x = measure(&mut transform, || model.transform_sparse(&rows, 64 << 20))?;
                    let (p, z) = calls.run(
                        &model,
                        pass,
                        || model.predict_sparse(&x),
                        || model.embed_sparse(&x),
                    )?;
                    measure(&mut check, || {
                        ensure!(x.shape() == (len, 103));
                        checks.max_input_bytes =
                            checks.max_input_bytes.max(x.summary().sparse_bytes);
                        for i in 0..len {
                            checks.input(x.row(i)?.iter().copied())?;
                        }
                        checks.outputs(&visitors, &p, &z)
                    })?;
                }
            }
        }
        ensure!(records.next().is_none(), "extra validation rows");
        let report = json!({
            "model_content_sha256": model.content_sha256(),
            "validation_sha256": hex::encode(csv.into_inner().1.finalize()),
            "visitors": VISITORS, "inputs": 103, "width": 32,
            "nonzero": checks.nonzero, "top1": checks.top1, "top3": checks.top3,
            "examples": checks.examples,
            "inputs_sha256": hex::encode(checks.inputs.finalize()),
            "predictions_sha256": hex::encode(checks.predictions.finalize()),
            "embeddings_sha256": hex::encode(checks.embeddings.finalize()),
        });
        println!(
            "{}",
            json!({
                "report": report, "mode": mode, "threads": threads, "batch": batch, "pass": pass,
                "max_input_bytes": checks.max_input_bytes,
                "transform_seconds": transform.as_secs_f64(), "predict_seconds": calls.predict.as_secs_f64(),
                "embed_seconds": calls.embed.as_secs_f64(), "check_seconds": check.as_secs_f64(),
                "total_seconds": start.elapsed().as_secs_f64(),
                "peak_rss_bytes": ProcessMemory::capture().peak_rss_bytes,
            })
        );
        Ok(())
    }
}
