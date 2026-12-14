pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🐚 17 · What if 8 rings becomes 80?
    //
    // **Abalone or Auto MPG · `cargo notebooks robust`** · [Regression YAML](../examples/abalone/regression.yaml) · [Loss grid](../examples/mpg/losses.yaml)
    //
    // ![A car and an abalone shell flank a row of points with one large miss.](../docs/assets/robust.webp)
    //
    // Imagine a decimal-place error in one out of twenty training labels. Can we reduce the damage? Compare squared error and Huber loss on **the same validation rows**.

    // ## 🧪 1 · Choose the table
    // Start with `"abalone"` (rings) and `TargetScaling::Standard`. To repeat the experiment, start a fresh output folder and change just one setting: `"mpg"` for cars or `TargetScaling::Robust` for the median and interquartile range. We use only training and validation.

    use tabrivet::{Config, Grid, Metrics, TargetScaling, data, tune};
    let dataset = "abalone";
    let scaling = TargetScaling::Standard;
    assert!(matches!(dataset, "abalone" | "mpg"));
    let mut base = Config::load(format!("../examples/{dataset}/regression.yaml").as_ref())?;
    base.schema.target_scaling = scaling;
    let grid = Grid::load("../examples/mpg/losses.yaml".as_ref())?;
    lab::settings!(base);
    let original = data::inspect(&base)?;
    println!(
        "{} train · {} validation · {} input channels",
        original.inputs.train.rows,
        original.inputs.validation.rows,
        original.profile.inputs()
    );

    // ## ✍️ 2 · Change only a copy
    // Count data rows from 1, skipping the header. Multiply the target on rows 20, 40, 60, … by ten. Row 20 changes from **8 to 80** rings or from **26 to 260** mpg.

    let mut altered = base.clone();
    altered.data.train = run.canonicalize()?.join("altered.csv");
    {
        let mut reader = csv::Reader::from_path(&base.data.train)?;
        let mut writer = csv::Writer::from_path(&altered.data.train)?;
        let names = reader.headers()?;
        let col = names.iter().position(|n| n == base.schema.target).unwrap();
        writer.write_record(names)?;
        for (i, row) in reader.records().enumerate() {
            let row = row?;
            if (i + 1) % 20 == 0 {
                let mut fields = row.iter().collect::<Vec<_>>();
                let slip = format!("{:.0}", 10. * fields[col].parse::<f64>()?);
                fields[col] = &slip;
                writer.write_record(fields)?;
            } else {
                writer.write_record(&row)?;
            }
        }
        writer.flush()?;
    }
    let edited = data::inspect(&altered)?;
    assert_eq!(original.inputs.validation, edited.inputs.validation);
    assert_eq!(original.profile.columns, edited.profile.columns);
    assert_eq!(original.profile.vocabularies, edited.profile.vocabularies);
    println!("Changed {} training labels", edited.inputs.train.rows / 20);

    // ## 📏 3 · Translate δ into real units
    // The Huber slope stops growing at **δ × fitted divisor**. Standard scaling uses the training standard deviation. Robust scaling uses the span from Q1 to Q3 divided by 1.349. Compare the thresholds before fitting a single model. A longer bar means a larger miss is needed to reach the limit.

    let unit = base.schema.target.clone();
    let threshold = 0.25;
    let mut limits = Vec::new();
    for mode in [TargetScaling::Standard, TargetScaling::Robust] {
        for (name, config) in [("clean", &base), ("edited", &altered)] {
            let mut check = config.clone();
            check.schema.target_scaling = mode;
            let scan = data::inspect(&check)?;
            let s = scan.profile.target;
            let label = format!("{mode:?} {name}");
            println!(
                "{label}: center {:.2} · divisor {:.2} {unit}",
                s.mean, s.std
            );
            if let Some(q) = scan.target_quartiles {
                println!("  Q1 {:.2} · median {:.2} · Q3 {:.2}", q.q1, q.median, q.q3);
            }
            limits.push((label, threshold * s.std));
        }
    }
    lab::bars(
        &run.join("limits.svg"),
        &format!("Huber δ {threshold} · threshold in {unit}"),
        &limits,
        2,
    )?;

    // ## 🧠 4 · Fit two grids
    // **24 fits** = 2 tables × 4 losses × 3 paired seeds, using the scale chosen in step 1. The YAML grid controls training; `threshold` in step 3 changes only the chart. YAML `null` means mean squared error (MSE). Keep each model’s lowest **validation RMSE ↓**, then compare means across seeds.

    println!(
        "{scaling:?} · thresholds {:?} · seeds {:?}",
        grid.huber_delta, grid.seeds
    );
    let clean = lab::timed("Original · 12 fits", || {
        tune(&base, &grid, run.join("original"))
    })?;
    let slips = lab::timed("Altered · 12 fits", || {
        tune(&altered, &grid, run.join("altered"))
    })?;
    assert_eq!(clean.inputs, original.inputs);
    assert_eq!(slips.inputs, edited.inputs);

    // ## 📊 5 · Read the scores side by side
    // RMSE gives large misses extra weight. **MAE ↓** is the average absolute miss. Both use the original units. Open `scores.csv` for every seed and selected epoch.

    let mut errors = Vec::new();
    {
        let mut table = csv::Writer::from_path(run.join("scores.csv"))?;
        table.write_record(["labels", "loss", "seed", "epoch", "rmse", "mae", "r2"])?;
        for (name, report) in [("Original", &clean), ("Altered", &slips)] {
            let mut trials = report.leaderboard.iter().collect::<Vec<_>>();
            trials.sort_by_key(|trial| trial.number);
            for trial in trials {
                let loss = trial
                    .training
                    .huber_delta
                    .map_or("MSE".into(), |d| format!("δ {d}"));
                if trial.number == report.leaderboard[0].number {
                    println!("{name}: {loss} wins · keep seed {}", trial.runs[0].seed);
                }
                for fit in &trial.runs {
                    if let Metrics::Regression { rmse, mae, r2, .. } = &fit.metrics {
                        table.serialize((name, &loss, fit.seed, fit.best_epoch, rmse, mae, r2))?;
                    }
                }
                errors.push((format!("{name} {loss}"), trial.mean_score));
            }
        }
        table.flush()?;
    }
    lab::bars(
        &run.join("means.svg"),
        &format!("Validation · mean RMSE in {unit} ↓"),
        &errors,
        4,
    )?;

    // ## 🌱 6 · Did every seed improve?
    // Compare two losses on the altered table. Set `delta` to `0.5` or `1.0` and rerun just this cell. Use paired differences to see whether one lucky start explains the mean.

    let delta: f64 = 0.25;
    let mut pairs = Vec::new();
    {
        let find = |d| {
            slips
                .leaderboard
                .iter()
                .find(|t| t.training.huber_delta == d)
                .unwrap()
        };
        for (a, b) in find(None).runs.iter().zip(&find(Some(delta)).runs) {
            assert_eq!(a.seed, b.seed);
            println!(
                "Seed {} · Huber − MSE: {:+.3} {unit}",
                a.seed,
                b.score - a.score
            );
            pairs.push((format!("{} · MSE", a.seed), a.score));
            pairs.push((format!("{} · δ {delta}", b.seed), b.score));
        }
    }
    lab::bars(
        &run.join(format!("seeds-{delta}.svg")),
        &format!("Altered training · validation RMSE in {unit} ↓"),
        &pairs,
        4,
    )?;

    // **What changed?** A negative paired difference favors Huber. MSE won on both original tables. With altered labels, δ 0.25 won on Abalone for both scales. On Auto MPG, the winner moved from δ 0.5 to δ 1. [Compare the two scales](../docs/scaling.md) and check [why the date split matters](../docs/robust.md#why-did-the-cars-improve).
    Ok(())
}
