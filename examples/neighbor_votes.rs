//! Fresh-process worker for `cargo xtask neighbor-votes` and `compact-index`.
#[cfg(feature = "torch")]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("neighbor_votes requires the native CPU build")
}

#[cfg(not(feature = "torch"))]
fn main() -> anyhow::Result<()> {
    native::run()
}

#[cfg(not(feature = "torch"))]
mod native {
    use anyhow::Result;
    use clap::{Parser, ValueEnum};
    use serde::Serialize;
    use serde_json::json;
    use std::{
        fs::File,
        io::{BufWriter, Write},
        path::PathBuf,
        time::{Duration, Instant},
    };
    use tabrivet::{
        Backend, IndexPrecision, NeighborClassifier, NeighborOptions, Predictor, ProcessMemory,
    };

    const THREADS: usize = 4;
    const BATCH_SIZE: usize = 512;

    #[derive(Clone, Copy, ValueEnum, Serialize)]
    #[serde(rename_all = "lowercase")]
    enum Mode {
        Network,
        All,
        Selective,
        Search,
    }

    #[derive(Parser)]
    struct Args {
        model: PathBuf,
        reference: PathBuf,
        input: PathBuf,
        output: PathBuf,
        #[arg(value_enum)]
        mode: Mode,
        #[arg(long, value_enum, default_value = "f32")]
        index_precision: IndexPrecision,
    }

    // Keep query encoding and binary output outside the search timer.
    // The supervisor checks every rank and cosine after process exit.
    fn search(
        args: &Args,
        model: &Predictor,
        votes: &NeighborClassifier<'_>,
    ) -> Result<(u64, f64)> {
        let mut output = BufWriter::new(File::create_new(&args.output)?);
        let mut pairs = Vec::with_capacity(BATCH_SIZE * 10);
        let mut elapsed = Duration::ZERO;
        let rows = model.embed_csv_each(&args.input, BATCH_SIZE, |_, queries| {
            pairs.clear();
            let start = Instant::now();
            votes.index().search_each(&queries, 10, |_, hits| {
                pairs.extend_from_slice(hits);
                Ok(())
            })?;
            elapsed += start.elapsed();
            for &(id, cosine) in &pairs {
                output.write_all(&(id as u64).to_le_bytes())?;
                output.write_all(&cosine.to_le_bytes())?;
            }
            Ok(())
        })?;
        output.flush()?;
        Ok((rows, elapsed.as_secs_f64()))
    }

    pub fn run() -> Result<()> {
        let args = Args::parse();
        let load = Instant::now();
        let predictor = Predictor::load(&args.model, Backend::Cpu)?.with_threads(THREADS)?;
        let load_seconds = load.elapsed().as_secs_f64();

        let (classifier, index_seconds) = match args.mode {
            Mode::Network => (None, 0.0),
            Mode::All | Mode::Selective | Mode::Search => {
                let build = Instant::now();
                let mut classifier = predictor.neighbor_classifier_with_precision(
                    &args.reference,
                    NeighborOptions {
                        k: 3,
                        weight: 0.5,
                        batch_size: BATCH_SIZE,
                        ..Default::default()
                    },
                    args.index_precision,
                )?;
                if matches!(args.mode, Mode::Selective) {
                    classifier = classifier.with_search_below(0.95)?;
                }
                (Some(classifier), build.elapsed().as_secs_f64())
            }
        };

        let predict = Instant::now();
        let (rows, search_seconds) = match &classifier {
            Some(c) if matches!(args.mode, Mode::Search) => search(&args, &predictor, c)?,
            Some(c) => (c.predict_csv(&args.input, &args.output)?, 0.),
            None => (
                predictor.predict_csv(&args.input, &args.output, BATCH_SIZE)?,
                0.,
            ),
        };
        let predict_seconds = predict.elapsed().as_secs_f64();
        let peak_rss_bytes = ProcessMemory::capture().peak_rss_bytes;
        println!(
            "{}",
            json!({
                "mode": args.mode,
                "index_precision": classifier.as_ref().map(|c| c.index_precision()),
                "threads": THREADS,
                "batch_size": BATCH_SIZE,
                "rows": rows,
                "model_content_sha256": predictor.content_sha256(),
                "reference_sha256": classifier.as_ref().and_then(|c| c.reference_sha256()),
                "reference_rows": classifier.as_ref().map_or(0, |c| c.reference_rows()),
                "index_bytes": classifier.as_ref().map_or(0, |c| c.index_bytes()),
                "load_seconds": load_seconds,
                "index_seconds": index_seconds,
                "predict_seconds": if search_seconds == 0. { Some(predict_seconds) } else { None },
                "search_seconds": search_seconds,
                "peak_rss_bytes": peak_rss_bytes,
            })
        );
        Ok(())
    }
}
