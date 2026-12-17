//! Run the Iris commands in `examples/iris/README.md`, then:
//! `cargo run --locked --no-default-features --example shared -- runs/petals`
#[cfg(feature = "torch")]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("run this native CPU example without the torch feature")
}

#[cfg(not(feature = "torch"))]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, Result, ensure};
    use std::path::PathBuf;
    use tabrivet::{Backend, GroupedClassificationScores, Prediction, Predictor, Row};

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

    let validation = std::path::Path::new("examples/iris/validation.csv");
    let mut source = csv::Reader::from_path(validation)?;
    let mut flowers = Vec::new();
    let mut labels = Vec::new();
    for record in source.deserialize() {
        let (length, width, petal, tip, species, _): (f32, f32, f32, String, usize, u8) = record?;
        flowers.push([length, width, petal, tip.parse()?].map(Some));
        // Group by the spelling in the CSV, not a reformatted float.
        labels.push((tip, species));
    }
    let rows: Vec<_> = flowers.iter().map(|x| Row::new(x, &[])).collect();
    let mean = model.predict_mixed_batch(&rows)?;
    let heads = (0..3)
        .map(|j| model.predict_member_batch(j, &rows))
        .collect::<Result<Vec<_>>>()?;
    let mut widths = GroupedClassificationScores::new(3)?;
    for (i, (value, (width, species))) in mean.iter().zip(labels).enumerate() {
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
        widths.push_probabilities_f64(&width, species, probabilities)?;
        if i == 0 || i == 12 {
            println!("Flower {} · P(virginica) = {:.8}", i + 1, probabilities[2]);
        }
    }
    let report = model.grouped_classification_report(validation, "petal_width", 7, &[])?;
    ensure!(report == widths.finish()?, "petal width scores differ");
    ensure!(
        report.overall == model.classification_report(validation, 16)?,
        "overall scores differ"
    );
    print!("{}", report.table()?);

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
