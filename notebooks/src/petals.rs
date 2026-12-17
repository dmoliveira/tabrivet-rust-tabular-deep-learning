pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🌺 38 · Can three guesses fit in one file?
    //
    // **[UCI Iris](../examples/iris/README.md) · `cargo notebooks petals`** · [Single](../examples/iris/multiclass.toml) · [Seeds](../examples/ensemble.yaml) · [Shared](../examples/iris/shared.yaml)
    //
    // ![A kingfisher watches three irises bloom on one stem.](../docs/assets/shared-ensemble.webp)
    //
    // One flower fooled three members of a network. Can averaging their guesses fix the mistake? Compare the probabilities, count correct guesses and check how many bytes you need to keep.

    // ## 🌱 1 · Grow three models
    // Fit three networks on the same 90 flowers, changing only the seed. Each keeps its own best validation epoch. **Single (S)** uses the first fit, seed 42. **Separate (I)** averages the probabilities from all three.

    use tabrivet::{Backend, Config, Ensemble, Grid, Prediction, Predictor, Row, train, tune};
    let cfg = Config::load("../examples/iris/multiclass.toml".as_ref())?;
    let grid = Grid::load("../examples/ensemble.yaml".as_ref())?;
    lab::settings!(cfg);
    let fits = {
        let mut search = lab::timed("I · three separate fits", || {
            tune(&cfg, &grid, run.join("fits"))
        })?;
        assert_eq!(search.leaderboard.len(), 1);
        search.leaderboard.remove(0).runs
    };
    let paths: Vec<_> = fits.iter().map(|fit| fit.model.clone()).collect();
    for fit in &fits {
        println!(
            "Seed {:3} · kept epoch {} · {} validation passes",
            fit.seed, fit.best_epoch, fit.completed_epochs
        );
    }

    // ## 🌿 2 · Share the middle
    // **Shared (H)** trains three members together. Each has its own input scales and output layer (a **head**). They share the middle layers. Validation scores their mean, so all three keep the same epoch.

    let shared = Config::load("../examples/iris/shared.yaml".as_ref())?;
    {
        let mut expected = cfg.clone();
        expected.model.shared_members = 3;
        assert_eq!(shared, expected);
    }
    lab::settings!(shared);
    let shared_path = {
        let report = lab::timed("H · one joint fit", || {
            train::train(
                &shared,
                &run.join("shared"),
                None,
                train::Options::default(),
            )
        })?;
        println!(
            "H · kept epoch {} · {} validation passes",
            report.best.expect("expected validation metrics").epoch,
            report.completed_epochs
        );
        report.best_model.expect("expected a best model")
    };

    // ## 🔬 3 · Collect the guesses
    // Give each model the same four measurements. Save `species` for scoring and skip the last column: it gives away whether the flower is virginica. We also ask for each member separately so we can check the averages.

    let (flowers, truth) = {
        let mut flowers = Vec::new();
        let mut truth = Vec::new();
        let mut csv = csv::Reader::from_path(&cfg.data.validation)?;
        for record in csv.deserialize() {
            let (sl, sw, pl, pw, species, _): (f32, f32, f32, f32, usize, u8) = record?;
            flowers.push([sl, sw, pl, pw].map(Some));
            truth.push(species);
        }
        (flowers, truth)
    };
    let (individuals, independent, heads, joint) = {
        let rows: Vec<_> = flowers.iter().map(|x| Row::new(x, &[])).collect();
        let mut individuals = Vec::new();
        for path in &paths {
            let model = Predictor::load(path, Backend::Cpu)?;
            individuals.push(model.predict_mixed_batch(&rows)?);
        }
        let independent = Ensemble::load(&paths)?.predict_mixed_batch(&rows)?;
        let model = Predictor::load(&shared_path, Backend::Cpu)?;
        let mut heads = Vec::new();
        for j in 0..model.profile().model.shared_members {
            heads.push(model.predict_member_batch(j, &rows)?);
        }
        let joint = model.predict_mixed_batch(&rows)?;
        (individuals, independent, heads, joint)
    };

    // ## 🧮 4 · Check both averages
    // For each species, add the probabilities in order (seeds 42, 7, 123 or heads 0, 1, 2), then divide once. Keep full `f64` precision. Do both means match the SDK on every validation flower?

    fn probabilities(value: &Prediction) -> &[f64] {
        match value {
            Prediction::Classification { probabilities, .. } => probabilities,
            _ => unreachable!("expected an Iris classifier"),
        }
    }
    let species = ["setosa", "versicolor", "virginica"];
    assert_eq!(truth.len(), 30);
    for (name, members, mean) in [("I", &individuals, &independent), ("H", &heads, &joint)] {
        assert_eq!(members.len(), 3);
        assert_eq!(mean.len(), truth.len());
        for (i, prediction) in mean.iter().enumerate() {
            for (c, &p) in probabilities(prediction).iter().enumerate() {
                let sum = members.iter().map(|m| probabilities(&m[i])[c]).sum::<f64>();
                assert_eq!(p, sum / 3., "{name} · flower {} · class {c}", i + 1);
            }
        }
        println!(
            "{name} · {} flowers × {} species matched",
            truth.len(),
            species.len()
        );
    }

    // ## 🔎 5 · Try another flower
    // Each bar shows the probability given to the **true species**. Change `row` from `1` to `13` and rerun just this cell. Which guesses were right? Which head gave the correct species the highest probability?

    let (title, guesses) = {
        let row = 1_usize;
        assert!((1..=truth.len()).contains(&row));
        let i = row - 1;
        let name = species[truth[i]];
        let mut bars = Vec::new();
        let mut show = |label: String, batch: &[Prediction]| {
            let Prediction::Classification {
                prediction,
                probabilities,
            } = &batch[i]
            else {
                unreachable!()
            };
            println!("{label} guessed {}", species[*prediction]);
            bars.push((label, probabilities[truth[i]]));
        };
        for (j, batch) in individuals.iter().enumerate() {
            let prefix = if j == 0 { "S · " } else { "" };
            show(format!("{prefix}Seed {}", fits[j].seed), batch);
        }
        show("I · mean".to_owned(), &independent);
        for (j, head) in heads.iter().enumerate() {
            show(format!("Head {j}"), head);
        }
        show("H · mean".to_owned(), &joint);
        (format!("Flower {row} · P({name}) ↑"), bars)
    };
    lab::bars(&run.join("flower.svg"), &title, &guesses, 6)?;

    // ## 📊 6 · Average before or after scoring?
    // **Accuracy ↑** is the fraction of first guesses that are correct. **Log loss ↓** charges more for a confident mistake. For each flower take `−ln(P(true species))`, with a floor of `1e-15` on the probability, then average across flowers.
    //
    // **Loss of mean** scores the probabilities you would serve. **Mean loss** scores each member first, then averages those losses. Which penalizes a very confident mistake more when the other two members get it right?

    let losses = {
        let loss = |batch: &[Prediction]| {
            assert_eq!(batch.len(), truth.len());
            let mut total = 0.;
            for (value, &class) in batch.iter().zip(&truth) {
                total -= probabilities(value)[class].max(1e-15).ln();
            }
            total / truth.len() as f64
        };
        let member_loss = |members: &[Vec<Prediction>]| {
            members.iter().map(|m| loss(m)).sum::<f64>() / members.len() as f64
        };
        let mut bars = Vec::new();
        for (name, batch, members) in [
            ("S", &individuals[0], None),
            ("I", &independent, Some(&individuals)),
            ("H", &joint, Some(&heads)),
        ] {
            let score = loss(batch);
            let mut hits = 0;
            for (value, &class) in batch.iter().zip(&truth) {
                if let Prediction::Classification { prediction, .. } = value {
                    hits += usize::from(*prediction == class);
                }
            }
            println!(
                "{name} · accuracy ↑ {hits}/{} ({:.2}%) · validation log loss ↓ {score:.6}",
                truth.len(),
                100. * hits as f64 / truth.len() as f64
            );
            if let Some(group) = members {
                bars.push((format!("{name} · loss of mean"), score));
                bars.push((format!("{name} · mean loss"), member_loss(group)));
            } else {
                bars.push((name.to_owned(), score));
            }
        }
        bars
    };
    lab::bars(&run.join("loss.svg"), "Validation · log loss ↓", &losses, 6)?;

    // ## 📦 7 · Pack the best files
    // Count only the `best.safetensors` files needed for each choice. I includes S. H stores the shared weights once and computes three member predictions per flower. [Measure prediction time separately](../docs/shared-ensemble.md#time-a-prediction).

    let sizes = {
        let mut sizes = Vec::new();
        for path in &paths {
            sizes.push(path.metadata()?.len());
        }
        let mut bars = Vec::new();
        for (name, files, members, bytes) in [
            ("S", 1, 1, sizes[0]),
            ("I", paths.len(), individuals.len(), sizes.iter().sum()),
            ("H", 1, heads.len(), shared_path.metadata()?.len()),
        ] {
            println!(
                "{name} · {files} file(s) · {bytes} bytes · {} member predictions per validation pass",
                members * truth.len()
            );
            bars.push((name, bytes as f64));
        }
        bars
    };
    lab::bars(
        &run.join("bytes.svg"),
        "Best model files · bytes ↓",
        &sizes,
        0,
    )?;

    // **Your call:** if you could keep just one file, would you choose S or H? We used these same validation flowers to choose the best epochs, so the scores are a guide, not an independent test. [Explore shared ensembles](../docs/shared-ensemble.md).
    Ok(())
}
