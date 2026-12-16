//! Run the three Iris commands in `examples/iris/README.md`, then:
//! `cargo run --locked --no-default-features --example shared -- runs/petals`
#[cfg(feature = "torch")]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("run this native CPU example without the torch feature")
}

#[cfg(not(feature = "torch"))]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, Result, ensure};
    use std::path::PathBuf;
    use tabrivet::{Backend, Prediction, Predictor, Row};

    let run = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("pass the Iris run folder")?,
    );
    let model = Predictor::load(&run.join("best.safetensors"), Backend::Cpu)?;
    let profile = model.profile();
    ensure!(
        profile.model.shared_members == 3
            && profile.schema.target == "species"
            && profile.schema.classes == Some(3)
            && profile.schema.features
                == ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        "expected examples/iris/shared.yaml"
    );

    let mut source = csv::Reader::from_path("examples/iris/validation.csv")?;
    let flowers = source
        .deserialize()
        .map(|record| {
            let (length, width, petal, tip, _, _): (f32, f32, f32, f32, u8, u8) = record?;
            Ok([length, width, petal, tip].map(Some))
        })
        .collect::<Result<Vec<_>>>()?;
    let rows: Vec<_> = flowers.iter().map(|x| Row::new(x, &[])).collect();
    let mean = model.predict_mixed_batch(&rows)?;
    let heads = (0..3)
        .map(|j| model.predict_member_batch(j, &rows))
        .collect::<Result<Vec<_>>>()?;
    for (i, value) in mean.iter().enumerate() {
        let Prediction::Classification { probabilities, .. } = value else {
            anyhow::bail!("expected a classifier")
        };
        let mut sums = [0.; 3];
        for head in &heads {
            let Prediction::Classification { probabilities, .. } = &head[i] else {
                anyhow::bail!("expected a classifier")
            };
            for (sum, p) in sums.iter_mut().zip(probabilities) {
                *sum += p;
            }
        }
        ensure!(
            sums.map(|s| s / 3.) == probabilities[..],
            "mean differs on flower {}",
            i + 1
        );
        if i == 0 || i == 12 {
            println!("Flower {} · P(virginica) = {:.8}", i + 1, probabilities[2]);
        }
    }

    // Compare both CLI exports with predictions from the inference-only SDK.
    for (name, expected) in [("first.csv", &heads[0]), ("mean.csv", &mean)] {
        let mut csv = csv::Reader::from_path(run.join(name))?;
        let mut records = csv.deserialize::<(usize, f64, f64, f64)>();
        for value in expected {
            let (prediction, a, b, c) = records.next().context("missing CSV row")??;
            ensure!(
                value
                    == &Prediction::Classification {
                        prediction,
                        probabilities: vec![a, b, c]
                    },
                "prediction differs from {name}"
            );
        }
        ensure!(records.next().is_none(), "extra rows in {name}");
    }
    println!(
        "Checked {} flowers, all three probabilities and both CSVs.",
        rows.len()
    );
    Ok(())
}
