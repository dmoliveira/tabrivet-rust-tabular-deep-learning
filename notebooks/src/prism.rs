pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🔎 43 · Can the first two guesses both gain probability?
    //
    // **[UCI Digits](../examples/README.md#handwritten-digits) · `cargo notebooks prism`** · [Recipe](../examples/digits/classifier.yaml) · [Try the dial](../docs/shared-temperature.md#try-the-same-guess-twice)
    //
    // ![Three beams pass through a prism and light up a handwritten eight beside a wren.](../docs/assets/prism.webp)
    //
    // A classifier guesses **4**. The answer is **5**. Can it grow more confident in the 4 *and* pay a smaller penalty for missing the 5? Fit one shared network and follow the probability across all ten digits.

    // ## ✂️ 1 · Give each row one job
    // Start with the 769 validation digits from [lesson 20](digits.ipynb). Split by the 64 ink counts, leaving the answer out of the hash. Identical grids always stay together. The first eight digest bytes choose a [bucket](../benchmarks/shared-temperature-protocol.md#four-disjoint-roles).
    //
    // | Learn weights | Pick epoch | Fit temperature | Test on other writers |
    // | ---: | ---: | ---: | ---: |
    // | 3,054 | 364 · buckets 80–89 | 405 · buckets 90–99 | 1,797 |

    use sha2::{Digest, Sha256};
    use tabrivet::{Config, Temperature, fit};
    let source = std::path::PathBuf::from("../examples/digits");
    let mut cfg = Config::load(&source.join("classifier.yaml"))?;
    let selection = run.join("selection.csv");
    let calibration = run.join("calibration.csv");
    {
        let mut input = csv::Reader::from_path(&cfg.data.validation)?;
        let mut select = csv::Writer::from_path(&selection)?;
        let mut adjust = csv::Writer::from_path(&calibration)?;
        select.write_record(input.headers()?)?;
        adjust.write_record(input.headers()?)?;
        let mut counts = [0; 2];
        for record in input.records() {
            let row = record?;
            let ink = row
                .iter()
                .take(64)
                .map(str::parse)
                .collect::<Result<Vec<u8>, _>>()?;
            let hash = Sha256::digest(&ink);
            let bucket = u64::from_be_bytes(hash[..8].try_into()?) % 100;
            assert!((80..100).contains(&bucket));
            let side = usize::from(bucket >= 90);
            counts[side] += 1;
            [&mut select, &mut adjust][side].write_record(&row)?;
        }
        select.flush()?;
        adjust.flush()?;
        assert_eq!(counts, [364, 405]);
        println!("Pick epoch: {} · Fit temperature: {}", counts[0], counts[1]);
    }

    // ## 🧠 2 · Train three members together
    // **Raw** is the average of three probability distributions. Choose one epoch by its Raw log loss on `selection.csv`. Save an editable `shared.yaml` with the local paths so you can repeat this fit from the CLI.

    cfg.data.validation = selection.canonicalize()?;
    cfg.model.shared_members = 3;
    let recipe = run.join("shared.yaml");
    cfg.write_new(&recipe)?;
    assert_eq!(Config::load(&recipe)?, cfg);
    lab::settings!(cfg);
    let model = lab::timed("Shared · fit and load", || fit(&cfg, run.join("digits")))?;
    println!("Model: {}", model.content_sha256());

    // ## 🌡️ 3 · Fit one temperature
    // Keep the network fixed. **Scaled** raises each Raw probability to `1/T` and divides by the sum of all ten powers. Below 1 the favorite gets stronger; above 1 it gets weaker. Fit T using only `calibration.csv`, then reload the saved adjustment.

    let batch = 512;
    let (temperature, report) = lab::timed("Fit T", || model.fit_temperature(&calibration, batch))?;
    let sidecar = run.join("temperature.json");
    temperature.save(&sidecar)?;
    let saved = Temperature::load(&sidecar)?;
    assert_eq!(saved, temperature);
    println!(
        "T = {:.6} · {} bytes on disk",
        saved.value(),
        sidecar.metadata()?.len()
    );
    println!(
        "{} cached rows · {} score passes · {} bytes spilled",
        report.rows, report.evaluations, report.spill_bytes
    );

    // ## 📝 4 · Open the test file
    // Compare **log loss ↓** on the rows that fitted T and on unseen writers. Lower is better. Check accuracy ↑ and save the full ranking of every test grid, including very unlikely digits.

    let test = source.join("test.csv");
    let (raw, scaled) = {
        let view = model.temperature_scaled(&saved)?;
        let a = lab::timed("Raw report", || model.classification_report(&test, batch))?;
        let b = lab::timed("Scaled report", || view.classification_report(&test, batch))?;
        assert_eq!(a.confusion_matrix, b.confusion_matrix);
        assert_eq!(a.top_k_accuracy, b.top_k_accuracy);
        assert_eq!(
            model.top_classes_csv(&test, &run.join("raw.csv"), batch, 10)?,
            1797
        );
        assert_eq!(
            view.top_classes_csv(&test, &run.join("scaled.csv"), batch, 10)?,
            1797
        );
        (a, b)
    };
    for (name, scores) in [("Raw", &raw), ("Scaled", &scaled)] {
        println!(
            "{name} · accuracy ↑ {:.2}% · Brier ↓ {:.6} · calibration error ↓ {:.4}%",
            100. * scores.top_k_accuracy[0].accuracy,
            scores.brier_score,
            100. * scores.expected_calibration_error
        );
    }
    lab::bars(
        &run.join("loss.svg"),
        "Mean log loss ↓",
        &[
            ("Fit T · Raw", report.log_loss_before),
            ("Fit T · Scaled", report.log_loss_after),
            ("Test · Raw", raw.metrics.score()),
            ("Test · Scaled", scaled.metrics.score()),
        ],
        6,
    )?;

    // With seed 42 the calibration loss falls slightly, but test loss **rises**. The ten confidence bands get closer to accuracy overall. Why do these measures disagree?

    // ## 🧮 5 · Separate correct guesses from mistakes
    // A row costs `−ln(P(true digit))` with a probability floor of `1e-15`. Add the penalties for each group. Divide both sums by **all 1,797 rows** so the contributions add up to the report. Read one pair of ranked lists at a time.

    type Ranking = [(usize, f64); 10];
    fn penalty(p: f64) -> f64 {
        -p.max(1e-15).ln()
    }
    let parts = {
        let mut before = csv::Reader::from_path(run.join("raw.csv"))?.into_deserialize::<Ranking>();
        let mut after =
            csv::Reader::from_path(run.join("scaled.csv"))?.into_deserialize::<Ranking>();
        let mut csv = csv::Writer::from_path(run.join("penalties.csv"))?;
        csv.write_record([
            "row",
            "actual",
            "guess",
            "rank",
            "raw_p",
            "scaled_p",
            "raw_loss",
            "scaled_loss",
        ])?;
        let mut sums = [[0.; 2]; 2];
        let mut errors = 0;
        for (i, record) in csv::Reader::from_path(&test)?.records().enumerate() {
            let actual = record?[64].parse::<usize>()?;
            let a = before.next().unwrap()?;
            let b = after.next().unwrap()?;
            assert_eq!(a.map(|pair| pair.0), b.map(|pair| pair.0));
            let guess = a[0].0;
            let rank = a.iter().position(|pair| pair.0 == actual).unwrap();
            let (p, q) = (a[rank].1, b[rank].1);
            let missed = usize::from(guess != actual);
            errors += missed;
            sums[missed][0] += penalty(p);
            sums[missed][1] += penalty(q);
            csv.serialize((i + 1, actual, guess, rank + 1, p, q, penalty(p), penalty(q)))?;
            if missed == 1 && q > p && b[0].1 > a[0].1 {
                println!(
                    "Row {} · both {guess} and {actual} gained probability",
                    i + 1
                );
            }
        }
        assert!(before.next().is_none() && after.next().is_none());
        csv.flush()?;
        let n = raw.metrics.rows() as usize;
        println!(
            "{} correct · {errors} mistakes · {} ranks checked",
            n - errors,
            n * 10
        );
        sums.map(|pair| pair.map(|v| v / n as f64))
    };
    for (i, scores) in [&raw, &scaled].into_iter().enumerate() {
        assert!((parts[0][i] + parts[1][i] - scores.metrics.score()).abs() < 1e-12);
    }
    lab::bars(
        &run.join("parts.svg"),
        "Contribution to test log loss ↓",
        &[
            ("Right · Raw", parts[0][0]),
            ("Right · Scaled", parts[0][1]),
            ("Wrong · Raw", parts[1][0]),
            ("Wrong · Scaled", parts[1][1]),
        ],
        6,
    )?;

    // The 1,737 correct guesses save about **0.00091** in mean loss. Just 60 mistakes cost an extra **0.00400**. Open `penalties.csv` and look at the **rank of the true digit** for the mistakes that got cheaper.

    // ## 🔍 6 · Where did the extra probability come from?
    // Start at test row **679** (count from 1 after the header). Which digit gives up the most probability? Change `example` to **6**, then **10**, and rerun only this cell. The model and T stay fixed.

    let example = 679_usize;
    assert!((1..=1797).contains(&example));
    let (ink, answer, a, b) = {
        let row = csv::Reader::from_path(&test)?
            .deserialize::<Vec<u8>>()
            .nth(example - 1)
            .unwrap()?;
        let read = |file: &str| -> csv::Result<Ranking> {
            csv::Reader::from_path(run.join(file))?
                .deserialize()
                .nth(example - 1)
                .unwrap()
        };
        let pixels: [u8; 64] = row[..64].try_into()?;
        (
            pixels,
            row[64] as usize,
            read("raw.csv")?,
            read("scaled.csv")?,
        )
    };
    let rank = a.iter().position(|pair| pair.0 == answer).unwrap();
    let weights = a.map(|(_, p)| p.powf(1. / saved.value()));
    let total = weights.iter().sum::<f64>();
    for (w, (_, p)) in weights.into_iter().zip(b) {
        assert!((w / total - p).abs() < 1e-12);
    }
    println!(
        "True digit {answer} · rank {} · log loss ↓ {:.9} → {:.9}",
        rank + 1,
        penalty(a[rank].1),
        penalty(b[rank].1)
    );
    lab::digit_scores(&run.join("digit.svg"), example, &ink, answer, &a, &b)?;

    // **Row 679:** the 4 rises from 44.04% to 44.42%. The true 5 also rises, from 41.12% to 41.36%. The 6 falls from 14.39% to 13.86%. Sharpening increases the favorite’s *lead* over the runner-up, but both can take probability from the rest.
    //
    // Try rows **404** and **1606**. Can you find a fourth such mistake? [Compare the other two seeds](../docs/shared-temperature.md#does-the-gain-carry-over) before drawing a conclusion from this one fit.
    Ok(())
}
