pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🚲 22 · Can a January update learn from summer?
    //
    // **Daily Bike Sharing · `cargo notebooks shuffle`** · [Poisson recipe](../examples/bikes/poisson.yaml) · [Data and license](../examples/README.md#daily-rental-counts) · [Interactive guide](../docs/packing.md)
    //
    // ![A bicycle carries a stack of tickets that unfold to reveal weather and calendar symbols.](../docs/assets/packing.webp)
    //
    // The file starts on January 1. The first update uses **32 daily counts**. Can one of them come from July?

    // ## 🗓️ 1 · Read the calendar
    // Train on **547 days**, validate on the next **92**. Each day has four weather readings and seven calendar or condition codes. The label `cnt` is the total rentals that day. Leave the final 92 days out of this experiment.
    //
    // Read `dteday` in file order so each training row ID points to its date. Combine matching quarters across years.

    use tabrivet::{Config, Grid, data};
    let config = Config::load("../examples/bikes/poisson.yaml".as_ref())?;
    let scan = data::inspect(&config)?;
    let mut dates = Vec::new();
    let mut quarters = Vec::new();
    let mut training = [0usize; 4];
    for record in csv::Reader::from_path(&config.data.train)?.records() {
        let row = record?;
        let date = &row[0];
        let quarter = (date[5..7].parse::<usize>()? - 1) / 3;
        dates.push(date.to_owned());
        quarters.push(quarter);
        training[quarter] += 1;
    }
    assert_eq!(dates.len() as u64, scan.inputs.train.rows);
    assert!(dates.windows(2).all(|pair| pair[0] < pair[1]));
    lab::settings!(config);
    println!("Training · {} to {}", dates[0], dates[dates.len() - 1]);

    // ## 🔀 2 · Which days can meet?
    // A **block** holds up to `batch_size × shuffle_batches` consecutive rows. Shuffle those rows, then take one batch per update. With one batch per block, you can change the order but not the 32 days in the update.
    //
    // Change `preview_seed` or a block size below. Preview epoch 1, batch 1 without fitting. Row IDs start at zero. Which block first reaches July?

    let preview_seed = 42u64;
    let blocks = [1usize, 4, 18];
    let days = dates.len();
    let mut summer = vec![(
        format!("Train · {}/{days}", training[2]),
        100. * training[2] as f64 / days as f64,
    )];
    println!("Batches   Jan–Mar   Apr–Jun   Jul–Sep   Oct–Dec   First block");
    let [a, b, c, d] = training;
    println!("Train     {a}/{days}   {b}/{days}   {c:>3}/{days}   {d:>3}/{days}");
    for size in blocks {
        let mut settings = config.training.clone();
        settings.seed = preview_seed;
        settings.shuffle_batches = size;
        let batch = scan.preview_batch(&settings, 1, 1)?;
        let start = batch.block_start as usize;
        let end = start + batch.block_rows;
        let n = batch.row_ids.len();
        assert_eq!(n, settings.batch_size);
        let mut mix = [0usize; 4];
        for id in batch.row_ids {
            mix[quarters[id as usize]] += 1;
        }
        let [a, b, c, d] = mix;
        println!(
            "{size:>7}   {a:>2}/{n}     {b:>2}/{n}     {c:>2}/{n}     {d:>2}/{n}     {} to {} ({} days)",
            dates[start],
            dates[end - 1],
            batch.block_rows
        );
        summer.push((format!("{size} · {c}/{n}"), 100. * c as f64 / n as f64));
    }
    lab::bars(
        &run.join("summer.svg"),
        "July–September (%) · training vs first update",
        &summer,
        2,
    )?;

    // **Yes, if the block reaches July.** One batch takes January 1 through February 1. Four batches reach May 8. With 18, all 547 days can enter the draw, including **92 days from July–September 2011**. July 2012 stays in validation.

    // ## 🌱 3 · Compare the same three seeds
    // Does a wider mix help on July–September 2012? Fit each block size with the same seeds. For each fit, keep the epoch with the lowest **mean validation Poisson deviance ↓**. Zero means every daily count matched exactly.

    let seeds = [42u64, 7, 123];
    let grid = Grid {
        shuffle_batches: Some(blocks.to_vec()),
        seeds: Some(seeds.to_vec()),
        ..Grid::default()
    };
    let result = lab::timed("Compare nine fits", || {
        grid.run(&config, &run.join("grid"), None)
    })?;
    assert_eq!(result.leaderboard.len(), blocks.len());

    // ## 📦 4 · What does the wider mix cost?
    // The shuffle buffer holds compact rows. Only one batch expands into model inputs at a time. These byte counts are **logical capacities**, not peak RAM. A block with room for 576 rows fills only 547 here.

    let mut budgets = Vec::new();
    for trial in &result.leaderboard {
        let size = trial.training.shuffle_batches;
        let buffer = trial.buffers;
        println!(
            "{size:2} × 32 · {} row slots · {} packed bytes · {} expanded batch bytes",
            buffer.shuffle_rows, buffer.shuffle_bytes, buffer.batch_bytes
        );
        budgets.push((format!("{size} × 32"), buffer.shuffle_bytes as f64));
    }
    lab::bars(
        &run.join("buffer.svg"),
        "Packed shuffle buffer · bytes",
        &budgets,
        0,
    )?;

    // ## 📊 5 · Does every seed agree?
    // Save one row per fit in `fits.csv`. Compare the same seed across blocks, then average the three scores for each block size.

    let scores = {
        let mut file = csv::Writer::from_path(run.join("fits.csv"))?;
        file.write_record([
            "shuffle_batches",
            "seed",
            "best_epoch",
            "validation_mean_deviance",
            "shuffle_rows",
            "shuffle_bytes",
            "batch_bytes",
        ])?;
        let mut means = Vec::new();
        for trial in &result.leaderboard {
            let size = trial.training.shuffle_batches;
            let buffer = trial.buffers;
            assert_eq!(trial.runs.len(), seeds.len());
            for fit in &trial.runs {
                println!("{size:2} × 32 · seed {:3} · {:.2}", fit.seed, fit.score);
                file.serialize((
                    size,
                    fit.seed,
                    fit.best_epoch,
                    fit.score,
                    buffer.shuffle_rows,
                    buffer.shuffle_bytes,
                    buffer.batch_bytes,
                ))?;
            }
            means.push((format!("{size} × 32"), trial.mean_score));
        }
        file.flush()?;
        means
    };
    lab::bars(
        &run.join("deviance.svg"),
        "Mean validation deviance ↓ · three seeds",
        &scores,
        2,
    )?;

    // **With the original settings**, 18 batches gave the lowest mean (92.11), ahead of four (95.12) and one (105.52). Four beat 18 for seeds 7 and 123, but the larger gain for seed 42 tipped the mean. The preview shows which days met once. The scores reflect every update.
    //
    // **Try next:** change only `preview_seed` to 7 and rerun section 2. Which counts can change? Which dates still lie beyond the first block?
    Ok(())
}
