pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🚲 03 · How many bikes will be rented?
    //
    // **Daily Bike Sharing · `cargo notebooks counts`** · [Poisson recipe](../examples/bikes/poisson.yaml) · [Daily data](../examples/README.md#daily-rental-counts)

    // ## 🌤️ 1 · Check what is known at prediction time
    // The target `cnt` equals casual plus registered rentals. Neither component can be an input. This retrospective example uses observed weather, so it measures estimation given weather, not a future forecast.

    use tabrivet::{Config, Metrics, Prediction, data, fit};
    let config = Config::load("../examples/bikes/poisson.yaml".as_ref())?;
    println!("Weather: {:?}", config.schema.features);
    println!("Calendar and conditions: {:?}", config.schema.categorical);
    lab::settings!(config);

    // ## 🗓️ 2 · Can familiar months have a different mix?
    // Compare 547 training days with the next 92 days, ignoring validation labels. [Total variation](../docs/analysis.md#plot-category-shift) measures how much of the distribution moved. **0%** means identical shares; **100%** means no overlap. Which changes more: month or weekday?

    let report = lab::timed("Compare the calendar", || data::describe(&config, &[]))?;
    lab::category_shift!(&run.join("calendar.svg"), report)?;

    // `mnth` moved **83.18%**, `weekday` only **0.96%**. July–September account for 92/547 training days and 92/92 validation days. All three months were familiar. A shift in the inputs alone tells us nothing about the size of a prediction error.

    // ## 🧠 3 · Fit and estimate the first validation day
    // Supply scaled weather readings and calendar codes as in the CSV. A Poisson model returns a positive **expected** count. Retain decimals until presentation.

    let model = lab::timed("Fit daily counts", || fit(&config, run.join("rentals")))?;
    let weather = [0.815833, 0.750629, 0.51875, 0.168529].map(Some);
    let context = ["3", "1", "7", "0", "0", "0", "1"].map(Some);
    if let Prediction::Regression { prediction } = model.predict_mixed(&weather, &context)? {
        println!("July 1, 2012 · expected {prediction:.1} · observed 5531");
        assert!(prediction > 0.);
    }

    // ## 📊 4 · Compare two consecutive quarters
    // Select the lowest validation **Poisson deviance ↓** in July–September. Zero means the predicted counts match exactly. Freeze the recipe before evaluating October–December. **MAE ↓** is the average absolute miss in rentals per day. Lower is better for both.

    let test = std::path::PathBuf::from("../examples/bikes/test.csv");
    let mut quarters = Vec::new();
    for (name, path) in [("Validation", &config.data.validation), ("Test", &test)] {
        let scores = model.evaluate(path, 64)?;
        assert_eq!(scores.rows(), 92);
        if let Metrics::Poisson {
            mean_deviance, mae, ..
        } = scores
        {
            println!("{name:10} MAE ↓ {mae:.1} rentals/day");
            quarters.push((name, mean_deviance));
        }
    }
    lab::bars(
        &run.join("quarters.svg"),
        "Mean Poisson deviance ↓",
        &quarters,
        2,
    )?;

    // **Discuss:** why might errors change with the season? To investigate, create earlier rolling validation windows. Avoid choosing new features from the final quarter’s errors.
    Ok(())
}
