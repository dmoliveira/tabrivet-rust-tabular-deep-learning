pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🔢 20 · Should we ask three neighbors?
    //
    // **Handwritten digits · `cargo notebooks digits`** · [Recipe](../examples/digits/classifier.yaml) · [Follow a digit](../docs/digit-votes.md#follow-a-digit)
    //
    // ![A penciled eight becomes a grid. A network and three handwritten examples vote on its label.](../docs/assets/digit-votes.webp)
    //
    // The network sees an **8**. Two nearby training examples say **1**. Who wins? We’ll try three ways to read 769 handwritten digits.

    // ## 🧠 1 · Train once
    // Each CSV row holds 64 counts and a label. Read the counts as an 8 × 8 grid: 0 means blank paper, 16 means solid ink. Fit on 3,054 [UCI training examples](../examples/README.md#handwritten-digits). Validation guides early stopping. Leave the 13 test writers aside.

    use tabrivet::{Config, NeighborOptions, RetrievalOptions, fit};
    let config = Config::load(std::path::Path::new("../examples/digits/classifier.yaml"))?;
    lab::settings!(config);
    let predictor = lab::timed("Fit + load best epoch", || fit(&config, run.join("digits")))?;

    // ## 🗳️ 2 · Blend three votes
    // Give three training examples half the say. Two votes for 1 and a network probability of 36.48% give `0.5 × 36.48% + 0.5 × 2/3 ≈ 51.57%` for 1.
    //
    // **Full** searches for every digit. **Selective** searches only when the network's highest probability is strictly below `cutoff`. Try `cutoff = 0.8` or `weight = 0.25`, then rerun from here.

    let weight = 0.5;
    let cutoff = 0.95;
    let threads = 4usize;
    println!(
        "⚙ 3 votes · weight {weight} · cutoff {cutoff} · 512 rows/batch · {threads} search threads"
    );
    let (full, selective) = {
        let options = NeighborOptions {
            k: 3,
            weight,
            batch_size: 512,
            search_threads: Some(threads),
            ..Default::default()
        };
        let classifier = lab::timed("Build training index", || {
            predictor.neighbor_classifier(&config.data.train, options)
        })?;
        println!(
            "📦 {} training rows · {} logical index bytes · {}",
            classifier.reference_rows(),
            classifier.index_bytes(),
            tabrivet::ProcessMemory::capture()
        );
        let full = lab::timed("Full blend · validation", || {
            classifier.compare_csv(&config.data.validation)
        })?;
        let classifier = classifier.with_search_below(cutoff)?;
        let selective = lab::timed("Selective blend · validation", || {
            classifier.compare_csv(&config.data.validation)
        })?;
        (full, selective)
    };

    // ## 📊 3 · Count the mistakes
    // **Helped** means the network was wrong and the blend was right. **Hurt** is the reverse. A switch between two wrong answers also counts as a change. The index bytes above count stored vectors, norms and labels. Peak RAM includes the model and temporary buffers too.

    let losses = {
        let mut losses = Vec::new();
        for (name, scores) in [
            ("Network", full.network),
            ("Full blend", full.blended),
            ("Selective", selective.blended),
        ] {
            println!(
                "{name} · accuracy ↑ {:.2}% · Brier ↓ {:.5}",
                100. * scores.accuracy,
                scores.brier_score
            );
            if let Some(loss) = scores.log_loss {
                losses.push((name, loss));
            } else {
                println!(
                    "{name}: infinite log loss · {} true digits had no votes",
                    scores.zero_support
                );
            }
        }
        for (name, report) in [("Full blend", &full), ("Selective", &selective)] {
            println!(
                "{name} · helped {} · hurt {} · changed {} · searched {} / {}",
                report.helped, report.hurt, report.changed, report.searched, report.rows
            );
        }
        losses
    };
    lab::bars(
        &run.join("errors.svg"),
        "Validation · errors ↓",
        &[
            ("Network", (full.rows - full.network.correct) as f64),
            ("Full blend", (full.rows - full.blended.correct) as f64),
            (
                "Selective",
                (selective.rows - selective.blended.correct) as f64,
            ),
        ],
        0,
    )?;

    // ## 🎯 4 · Compare probabilities and work
    // At the defaults both blends make nine mistakes. Which gives the true digits more probability? **Log loss ↓** penalizes confident misses. If you try votes alone (`weight = 1.0`), one zero-probability truth makes the mean infinite. Only finite values get bars.

    lab::bars(
        &run.join("loss.svg"),
        "Validation · finite log loss ↓",
        &losses,
        5,
    )?;

    // Fewer lookups save search work. Both rules still need the same training index.

    lab::bars(
        &run.join("searched.svg"),
        "Validation · search count ↓",
        &[
            ("Network", 0.),
            ("Full blend", full.searched as f64),
            ("Selective", selective.searched as f64),
        ],
        0,
    )?;

    // ## 🗂️ 5 · Save the evidence
    // Predict with the network alone. Separately, retrieve three nearby training rows for **every** validation digit so we can inspect any one of them. Higher cosine ↑ means closer in the learned space. Earlier training rows break ties.

    let export = tempfile::Builder::new()
        .prefix("evidence.")
        .tempdir_in(run.as_os_str())?
        .keep();
    let network = export.join("network.csv");
    let matches = export.join("matches.csv");
    predictor.predict_csv(&config.data.validation, &network, 512)?;
    let report = lab::timed("Export validation neighbors", || {
        predictor.neighbors_batch_csv(
            &config.data.validation,
            &config.data.train,
            &matches,
            None,
            RetrievalOptions {
                k: 3,
                search_threads: Some(threads),
                ..Default::default()
            },
        )
    })?;
    println!(
        "{} matches · {} · model {}",
        report.rows,
        export.display(),
        predictor.content_sha256()
    );

    // ## 🔎 6 · Follow a digit
    // Start at row **205**. Try **337** for a lost answer or **34** for two wrong guesses. Rerun just this cell. We count rows starting at 1 after the header. The exported indices start at 0.

    let example = 205usize;
    let (labels, pixels) = {
        assert!(
            (1..=769).contains(&example),
            "choose a validation row from 1 to 769"
        );
        let i = example - 1;
        let (guess, probabilities) = csv::Reader::from_path(&network)?
            .deserialize::<(usize, [f64; 10])>()
            .nth(i)
            .unwrap()?;
        let mut rows = vec![(&config.data.validation, i)];
        for hit in csv::Reader::from_path(&matches)?
            .records()
            .skip(i * 3)
            .take(3)
        {
            let hit = hit?;
            let index = hit[3].parse::<usize>()?;
            println!(
                "#{} · training row {} · cosine {:.6}",
                &hit[2],
                index + 1,
                hit[5].parse::<f64>()?
            );
            rows.push((&config.data.train, index));
        }
        let mut votes = [0usize; 10];
        let mut labels = Vec::new();
        let mut pixels = [[0u8; 64]; 4];
        for (i, (path, row)) in rows.into_iter().enumerate() {
            let record = csv::Reader::from_path(path)?.records().nth(row).unwrap()?;
            let label = record[64].parse::<usize>()?;
            if i == 0 {
                labels.push(format!("Query · {label}"));
            } else {
                votes[label] += 1;
                labels.push(format!("#{i} · {label}"));
            }
            for (j, pixel) in pixels[i].iter_mut().enumerate() {
                *pixel = record[j].parse()?;
            }
        }
        let p = |d: usize| (1. - weight) * probabilities[d] + weight * (votes[d] as f64 / 3.);
        let best = (1..10).fold(0, |a, b| if p(b) > p(a) { b } else { a });
        let selective = if probabilities[guess] < cutoff {
            best
        } else {
            guess
        };
        println!(
            "Network {guess} ({:.2}%) → full {best} ({:.2}%) · selective {selective}",
            probabilities[guess] * 100.,
            p(best) * 100.
        );
        (labels, pixels)
    };
    lab::digit_strip(
        &run.join("digit.svg"),
        [&labels[0], &labels[1], &labels[2], &labels[3]],
        &pixels,
    )?;
    Ok(())
}
