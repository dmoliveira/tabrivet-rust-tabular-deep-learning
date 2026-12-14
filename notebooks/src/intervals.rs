pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🐚 04 · How wide should a prediction interval be?
    //
    // **Abalone · `cargo notebooks intervals`** · [Point estimate](../examples/abalone/regression.yaml) · [Lower](../examples/abalone/lower.yaml) · [Upper](../examples/abalone/upper.yaml)

    // ## 🗂️ 1 · Keep four splits separate
    // Fit on 2,440 shells, select epochs on 453, set cutoffs on 620 and measure final coverage on 664. Choose 90% coverage and both methods before looking at test outcomes.

    use tabrivet::{Config, fit};
    let data = std::path::PathBuf::from("../examples/abalone");
    let calibration = data.join("calibration.csv");
    let test = data.join("test.csv");
    let config = Config::load(&data.join("regression.yaml"))?;
    lab::settings!(config);
    let point = lab::timed("Fit point model", || fit(&config, run.join("point")))?;

    // ## 📏 2 · A fixed distance from the point estimate
    // The cutoff is an order statistic of absolute residuals. Saving it binds the calibration to the fitted model.

    let fixed = point.calibrate(&calibration, 256, 90)?;
    fixed.save(&run.join("fixed.json"))?;
    println!("Radius: {:.2} rings", fixed.threshold());

    // ## 🧮 3 · Adapt width to each shell
    // Fit the 10th and 90th conditional percentiles. Calibrate the distance outside that band. These two raw percentiles alone do not give a 90% interval.

    let lower = lab::timed("Fit 10th percentile", || {
        fit(&Config::load(&data.join("lower.yaml"))?, run.join("lower"))
    })?;
    let upper = lab::timed("Fit 90th percentile", || {
        fit(&Config::load(&data.join("upper.yaml"))?, run.join("upper"))
    })?;
    let adaptive = lower.calibrate_quantiles(&upper, &calibration, 256, 90)?;
    adaptive.save(&run.join("adaptive.json"))?;
    println!("Extra radius: {:.2} rings", adaptive.threshold());

    // ## 📊 4 · Compare coverage and width together
    // **Coverage** is the share of true counts inside the intervals. Check it against the 90% target. At similar coverage prefer smaller **mean width ↓** in rings. How many extra misses come with the narrower intervals?

    let a = point.calibrated(&fixed)?.evaluate(&test, 256)?;
    let b = lower
        .calibrated_quantiles(&upper, &adaptive)?
        .evaluate(&test, 256)?;
    let mut widths = Vec::new();
    for (name, result) in [("Fixed", &a), ("Adaptive", &b)] {
        assert_eq!(result.rows, 664);
        println!(
            "{name:8} coverage ◎ {}/{} ({:.2}%, target 90%)",
            result.covered,
            result.rows,
            100. * result.covered as f64 / result.rows as f64,
        );
        widths.push((name, result.mean_width.unwrap()));
    }
    lab::bars(
        &run.join("widths.svg"),
        "Test · mean interval width in rings ↓",
        &widths,
        2,
    )?;

    // **Discuss:** a narrow interval that misses most targets is not useful. Coverage is an average over comparable draws, not a promise for each shell or subgroup.
    Ok(())
}
