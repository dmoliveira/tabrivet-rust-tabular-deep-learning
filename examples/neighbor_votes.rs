//! Fresh-process worker for `cargo xtask neighbor-votes`.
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
    use std::{path::PathBuf, time::Instant};
    use tabrivet::{Backend, NeighborOptions, Predictor, ProcessMemory};

    const THREADS: usize = 4;
    const BATCH_SIZE: usize = 512;

    #[derive(Clone, Copy, ValueEnum, Serialize)]
    #[serde(rename_all = "lowercase")]
    enum Mode {
        Network,
        All,
        Selective,
    }

    #[derive(Parser)]
    struct Args {
        model: PathBuf,
        reference: PathBuf,
        input: PathBuf,
        output: PathBuf,
        #[arg(value_enum)]
        mode: Mode,
    }

    pub fn run() -> Result<()> {
        let args = Args::parse();
        let load = Instant::now();
        let predictor = Predictor::load(&args.model, Backend::Cpu)?.with_threads(THREADS)?;
        let load_seconds = load.elapsed().as_secs_f64();

        let (classifier, index_seconds) = match args.mode {
            Mode::Network => (None, 0.0),
            Mode::All | Mode::Selective => {
                let build = Instant::now();
                let mut classifier = predictor.neighbor_classifier(
                    &args.reference,
                    NeighborOptions {
                        k: 3,
                        weight: 0.5,
                        batch_size: BATCH_SIZE,
                        ..Default::default()
                    },
                )?;
                if matches!(args.mode, Mode::Selective) {
                    classifier = classifier.with_search_below(0.95)?;
                }
                (Some(classifier), build.elapsed().as_secs_f64())
            }
        };

        let predict = Instant::now();
        let rows = match &classifier {
            Some(c) => c.predict_csv(&args.input, &args.output)?,
            None => predictor.predict_csv(&args.input, &args.output, BATCH_SIZE)?,
        };
        let predict_seconds = predict.elapsed().as_secs_f64();
        let peak_rss_bytes = ProcessMemory::capture().peak_rss_bytes;
        println!(
            "{}",
            json!({
                "mode": args.mode,
                "threads": THREADS,
                "batch_size": BATCH_SIZE,
                "rows": rows,
                "model_content_sha256": predictor.content_sha256(),
                "reference_sha256": classifier.as_ref().and_then(|c| c.reference_sha256()),
                "reference_rows": classifier.as_ref().map_or(0, |c| c.reference_rows()),
                "index_bytes": classifier.as_ref().map_or(0, |c| c.index_bytes()),
                "load_seconds": load_seconds,
                "index_seconds": index_seconds,
                "predict_seconds": predict_seconds,
                "peak_rss_bytes": peak_rss_bytes,
            })
        );
        Ok(())
    }
}
