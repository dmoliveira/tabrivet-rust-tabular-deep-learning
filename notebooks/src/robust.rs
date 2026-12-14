pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🐚 17 · What if 8 rings becomes 80?
    //
    // **Abalone or Auto MPG · `cargo notebooks robust`** · [Recipe](../examples/abalone/regression.yaml) · [Scaled δ](../examples/mpg/losses.yaml) · [Fixed cutoffs](../examples/abalone/cutoffs.yaml)
    //
    // ![A car and an abalone shell flank a row of points with one large miss.](../docs/assets/robust.webp)
    //
    // Imagine a decimal-place error in one out of twenty training labels. Can we reduce the damage? Compare squared error and Huber loss on **the same validation rows**.

    // ## 🧪 1 · Choose the table
    // Start with `"abalone"` (rings). Repeat in a fresh folder, changing one setting at a time:
    // - `dataset = "mpg"` switches to cars.
    // - `scaling = TargetScaling::Robust` fits the median and interquartile range.
    // - `fixed_cutoff = true` sets the Huber limit in **rings or mpg**. Otherwise it is relative to the training spread.

    use tabrivet::{Config, Grid, Metrics, TargetScaling, data, tune};
    let dataset = "abalone";
    let scaling = TargetScaling::Standard;
    let fixed_cutoff = false;
    assert!(matches!(dataset, "abalone" | "mpg"));
    let mut base = Config::load(format!("../examples/{dataset}/regression.yaml").as_ref())?;
    base.schema.target_scaling = scaling;
    let grid_path = if fixed_cutoff {
        "../examples/abalone/cutoffs.yaml"
    } else {
        "../examples/mpg/losses.yaml"
    };
    let grid = Grid::load(grid_path.as_ref())?;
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

    // ## 📏 3 · What counts as a large miss?
    // The slope stops growing at **cutoff = δ × divisor**. Standard scaling uses the training standard deviation. Robust scaling uses the span from Q1 to Q3 divided by 1.349. Fix δ to see the cutoff move, or fix the cutoff to see δ move. This preview needs no training.

    let unit = base.schema.target.clone();
    let threshold = if fixed_cutoff { 1.0 } else { 0.25 };
    let mut limits = Vec::new();
    for mode in [TargetScaling::Standard, TargetScaling::Robust] {
        for (name, config) in [("clean", &base), ("edited", &altered)] {
            let mut check = config.clone();
            check.schema.target_scaling = mode;
            check.training.huber_cutoff = fixed_cutoff.then_some(threshold);
            check.training.huber_delta = (!fixed_cutoff).then_some(threshold);
            let scan = data::inspect(&check)?;
            let s = scan.profile.target;
            let h = scan.huber.unwrap();
            let label = format!("{mode:?} {name}");
            println!(
                "{label}: center {:.2} · divisor {:.2} · δ {:.4} · cutoff {:.3} {unit}",
                s.mean, s.std, h.delta, h.cutoff
            );
            if let Some(q) = scan.target_quartiles {
                println!("  Q1 {:.2} · median {:.2} · Q3 {:.2}", q.q1, q.median, q.q3);
            }
            limits.push((label, if fixed_cutoff { h.delta } else { h.cutoff }));
        }
    }
    let title = if fixed_cutoff {
        format!("Cutoff in {unit}: {threshold} · fitted δ")
    } else {
        format!("Huber δ {threshold} · cutoff in {unit}")
    };
    lab::bars(&run.join("limits.svg"), &title, &limits, 4)?;

    // ## 🧠 4 · Fit two grids
    // **24 fits** = 2 tables × 4 losses × 3 paired seeds, using the scale chosen in step 1. The YAML grid controls training; `threshold` in step 3 changes only the chart. YAML `null` means mean squared error (MSE). Keep each model’s lowest **validation RMSE ↓**, then compare means across seeds.

    println!("{scaling:?} · {grid_path} · seeds {:?}", grid.seeds);
    let clean = lab::timed("Original · 12 fits", || {
        tune(&base, &grid, run.join("original"))
    })?;
    let slips = lab::timed("Altered · 12 fits", || {
        tune(&altered, &grid, run.join("altered"))
    })?;
    assert_eq!(clean.inputs, original.inputs);
    assert_eq!(slips.inputs, edited.inputs);

    // ## 📊 5 · Read the scores side by side
    // RMSE gives large misses extra weight. **MAE ↓** is the average absolute miss. Both use the original units. Open `scores.csv` for every seed, selected epoch and both threshold units. MSE has no cutoff.

    let mut errors = Vec::new();
    {
        let mut table = csv::Writer::from_path(run.join("scores.csv"))?;
        table.write_record([
            "labels", "loss", "seed", "epoch", "rmse", "mae", "r2", "delta", "cutoff",
        ])?;
        for (name, report) in [("Original", &clean), ("Altered", &slips)] {
            let mut trials = report.leaderboard.iter().collect::<Vec<_>>();
            trials.sort_by_key(|trial| trial.number);
            for trial in trials {
                let loss = match trial.huber {
                    None => "MSE".to_string(),
                    Some(h) if fixed_cutoff => format!("cutoff {}", h.cutoff),
                    Some(h) => format!("δ {}", h.delta),
                };
                if trial.number == report.leaderboard[0].number {
                    println!("{name}: {loss} wins · keep seed {}", trial.runs[0].seed);
                }
                for fit in &trial.runs {
                    if let Metrics::Regression { rmse, mae, r2, .. } = &fit.metrics {
                        table.serialize((
                            name,
                            &loss,
                            fit.seed,
                            fit.best_epoch,
                            rmse,
                            mae,
                            r2,
                            trial.huber.map(|h| h.delta),
                            trial.huber.map(|h| h.cutoff),
                        ))?;
                    }
                }
                let short = loss.trim_start_matches("cutoff ");
                errors.push((format!("{name} {short}"), trial.mean_score));
            }
        }
        table.flush()?;
    }
    let axis = if fixed_cutoff { "Cutoff" } else { "Scaled δ" };
    lab::bars(
        &run.join("means.svg"),
        &format!("{axis} · validation mean RMSE in {unit} ↓"),
        &errors,
        4,
    )?;

    // ## 🌱 6 · Did every seed improve?
    // Compare Huber against MSE on the altered table. Change `compare` to a value from your grid and rerun just this cell: **0.25, 0.5, 1** for δ or **0.5, 1, 2** for cutoffs. A negative difference favors Huber.

    let compare = if fixed_cutoff { 1.0 } else { 0.25 };
    let mut pairs = Vec::new();
    {
        let label = if fixed_cutoff { "cutoff" } else { "δ" };
        let find = |d| {
            slips
                .leaderboard
                .iter()
                .find(|t| t.training.huber_delta.or(t.training.huber_cutoff) == d)
                .expect("choose a value from the training grid")
        };
        for (a, b) in find(None).runs.iter().zip(&find(Some(compare)).runs) {
            assert_eq!(a.seed, b.seed);
            println!(
                "Seed {} · Huber − MSE: {:+.3} {unit}",
                a.seed,
                b.score - a.score
            );
            pairs.push((format!("{} · MSE", a.seed), a.score));
            pairs.push((format!("{} · {label} {compare}", b.seed), b.score));
        }
    }
    lab::bars(
        &run.join(format!("seeds-{compare}.svg")),
        &format!("Altered training · validation RMSE in {unit} ↓"),
        &pairs,
        4,
    )?;

    // **Try one ring.** MSE won on both original tables. For the altered shells, set `fixed_cutoff = true` and compare standard with robust scaling in separate folders. The one-ring cutoff gave **2.058 → 2.017 rings** mean RMSE. Does one mpg tell the same story? [Compare both scales](../docs/scaling.md#hold-the-cutoff-at-one-ring) and check [why the date split matters](../docs/robust.md#why-did-the-cars-improve).
    Ok(())
}
