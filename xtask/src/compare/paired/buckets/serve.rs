//! Alternate the two engines and include the manual hash controls.
use super::{
    super::{Worker, serve},
    CALLS, Case, Engine, Plan, Study, WIDTHS, matrix_path,
    trace::Prefix,
};
use anyhow::{Context, Result, ensure};
use std::{fs, io::Read, path::Path};

pub(in crate::compare) use serve::summary;
pub(in crate::compare) type Trial = serve::Trial<Case>;
pub(super) use serve::N;
pub(super) const ROWS: usize = 4096;

fn schedule<'a>(root: &Path, study: &'a Study) -> Result<Vec<serve::Request<'a, Case>>> {
    let mut order = Vec::new();
    for round in 1..=3 {
        for (i, n) in WIDTHS.into_iter().enumerate() {
            let native = Case::native(n, 42);
            let mut engines = [Engine::TabRivet, Engine::XGBoost];
            if (round + i).is_multiple_of(2) {
                engines.reverse();
            }
            let pair = engines
                .into_iter()
                .filter(|&e| study.trees() || e == Engine::TabRivet)
                .map(|engine| Case { engine, ..native });
            for case in pair.chain((n > 0).then_some(Case {
                manual: true,
                ..native
            })) {
                let fit = study.fit(case)?;
                order.push(serve::Request {
                    case,
                    round,
                    rows: ROWS,
                    input: case.matrices(root).join("prefix.f32"),
                    input_sha256: study.design["splits"]["validation"]["prefix_sha256"]
                        [native.design()]
                    .as_str()
                    .context("missing validation prefix")?,
                    model_sha256: &fit.model_sha256,
                    validation_sha256: &fit.exports["validation"].csv_sha256,
                });
            }
        }
    }
    Ok(order)
}

pub(super) fn run(
    root: &Path,
    study: &Study,
    native: &Worker,
    trees: Option<&Worker>,
) -> Result<String> {
    for n in WIDTHS {
        let case = Case::native(n, 42);
        let dir = case.matrices(root);
        let bytes = (ROWS * 4 * case.features()) as u64;
        let mut source = fs::File::open(matrix_path(&dir, "validation"))?.take(bytes);
        let mut file = fs::File::create_new(dir.join("prefix.f32"))?;
        ensure!(std::io::copy(&mut source, &mut file)? == bytes);
    }
    serve::run(
        root,
        &root.join(CALLS),
        schedule(root, study)?,
        native,
        trees,
    )
}

pub(super) fn verify(root: &Path, study: &Study, prefix: &Prefix) -> Result<Vec<Trial>> {
    serve::verify(
        &root.join(CALLS),
        &study.calls_sha256,
        schedule(root, study)?,
        prefix,
    )
}

pub(super) fn print(trials: &[Trial]) {
    println!("Encoded requests · p50 / p95 / p99 µs ↓ · calls/s ↑ · peak MiB ↓ · max error");
    for t in &trials[..trials.len() / 3] {
        let m = summary(trials, t.case);
        let peak = m
            .peak
            .map_or_else(|| "—".into(), |b| format!("{:.2}", b as f64 / 1048576.));
        println!(
            "  {}: {:.3} / {:.3} / {:.3} · {:.0} · {peak} · {:.2e}",
            m.case.name(),
            m.p50,
            m.p95,
            m.p99,
            m.rate,
            m.error
        );
    }
}
