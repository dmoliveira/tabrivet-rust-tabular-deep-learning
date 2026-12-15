pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🏷️ 31 · When do two products look the same?
    //
    // **UCI Online Retail · `cargo notebooks buckets`** · [Data and license](../examples/README.md#recommend-products-from-earlier-purchases) · [Recipe](../examples/retail/repurchase.yaml) · [Three-seed comparison](../docs/hash-buckets.md)
    //
    // ![A cup and an alarm clock send two tags to the same tray.](../docs/assets/hash-buckets.webp)
    //
    // Shopper **203** bought a harmonica and some paper bunting on the same day. Can a model tell which one they will buy again? Make a table, find a collision and change the number of buckets.

    // ## 🗓️ 1 · Stop before October
    // One event means one shopper bought one product on one day. Freeze the 128-product catalog. Use only its size here: the model never sees the descriptions.

    use tabrivet::{Config, Prediction, Row, baskets::PurchaseLog, data, fit, matrix::DenseMatrix};
    let source = std::path::PathBuf::from("../examples/retail");
    let names = csv::Reader::from_path(source.join("catalog.csv"))?
        .deserialize::<(usize, String)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let log = {
        let items = DenseMatrix::from_flat(1, vec![0.; names.len()])?;
        let mut events = Vec::new();
        for record in csv::Reader::from_path(source.join("events.csv"))?.deserialize() {
            let event: (u32, u64, usize) = record?;
            if event.0 >= 304 {
                break;
            }
            events.push(event);
        }
        PurchaseLog::new(items, events)?
    };
    {
        let (past, labels) = log.window(243..304)?;
        let shopper = past.shoppers().iter().position(|&id| id == 203).unwrap();
        for (&(item, frequency), &age) in past
            .history()
            .row(shopper)?
            .iter()
            .zip(past.item_ages(shopper)?)
        {
            if matches!(item, 28 | 38) {
                let bought = labels.get(shopper, item as usize)?;
                println!(
                    "203:{item} · {} · {frequency} day · {age} days ago · bought again? {bought}",
                    names[item as usize].1
                );
            }
        }
    }

    // As of 1 August, each item had been bought **once, 178 days earlier**. The shopper bought only the harmonica again in the next 61 days. Use that answer as a **label**. Never count those purchases in the August inputs.

    // ## 🧾 2 · Make one row per earlier pair
    // Take a snapshot on 1 April and 1 June for training. Use 1 August for validation. A pair can return in a later snapshot. Include every earlier pair, even when the shopper never comes back.

    use std::collections::BTreeSet;
    fn table(
        log: &PurchaseLog,
        days: &[u32],
        file: &std::path::Path,
    ) -> anyhow::Result<BTreeSet<String>> {
        let mut out = csv::Writer::from_path(file)?;
        out.write_record(["frequency", "recency", "key", "bought"])?;
        let mut keys = BTreeSet::new();
        let mut rows = 0;
        for &day in days {
            let (history, labels) = log.window(day..day + 61)?;
            for (i, shopper) in history.shoppers().iter().enumerate() {
                let items = history.history().row(i)?;
                for (&(item, count), &age) in items.iter().zip(history.item_ages(i)?) {
                    let key = format!("{shopper}:{item}");
                    out.serialize((count as u32, age, &key, labels.get(i, item as usize)? as u8))?;
                    keys.insert(key);
                    rows += 1;
                }
            }
        }
        out.flush()?;
        println!("{rows} rows · {} distinct keys", keys.len());
        Ok(keys)
    }
    let train = table(&log, &[121, 182], &run.join("train.csv"))?;
    let valid = table(&log, &[243], &run.join("validation.csv"))?;
    let novel = valid.difference(&train).count();
    println!("{novel} validation keys never appeared in training");
    assert_eq!((train.len(), valid.len(), novel), (25_844, 30_946, 5_102));

    // ## 🔍 3 · Find the collision
    // A **bucket** is a numbered group. A deterministic hash puts each key in a group. Two keys can share one group. Change `sizes` to try 512 buckets. Does that separate these two purchases?

    let keys = ["203:28", "203:38"];
    let sizes = [256, 1024];
    for size in sizes {
        let [a, b] = keys.map(|key| data::category_bucket(key, size));
        println!(
            "{size} buckets · harmonica {} · bunting {}",
            a?.unwrap(),
            b?.unwrap()
        );
    }

    let recipe = run.join("repurchase.yaml");
    std::fs::copy(source.join("repurchase.yaml"), &recipe)?;
    let config = Config::load(&recipe)?;
    {
        let report = data::describe(&config, &[])?;
        let key = &report.categorical[0];
        println!(
            "{} occupied training buckets · {} rows with a new bucket",
            key.train_levels, key.comparison_unseen
        );
        assert_eq!((key.train_levels, key.comparison_unseen), (256, 0));
    }

    // All 256 buckets are occupied. The report shows **zero new buckets** even though there are **5,102 new keys**. Monitoring only the encoded data misses this change. The exact dictionary would reject these 25,844 keys before rare-level pooling.

    // ## 🧠 4 · Hold the rows fixed
    // Fit Base without the key, then two models with the raw key. The recipe standardizes the two numbers from training and adds two missing flags. Each hashed model adds the occupied buckets plus a missing slot and a rare slot. Keep the epoch with the lowest validation log loss ↓.

    lab::settings!(config);
    let mut models = Vec::new();
    let mut scores = Vec::new();
    let mut storage = Vec::new();
    for (name, width) in [("Base", 0), ("Hash 256", 256), ("Hash 1024", 1024)] {
        let mut cfg = config.clone();
        if width == 0 {
            cfg.schema.hash_buckets.clear();
            cfg.schema.categorical.clear();
            cfg.schema.min_frequency = None;
        } else {
            cfg.schema.hash_buckets.insert("key".into(), width);
        }
        let dir = run.join(format!("width-{width}"));
        let model = lab::timed(name, || fit(&cfg, &dir))?;
        let metrics = model.classification_report(&cfg.data.validation, 512)?;
        println!(
            "{name} · {} inputs · average precision ↑ {:.6}",
            model.profile().inputs(),
            metrics.average_precision.unwrap()
        );
        scores.push((name, metrics.metrics.score()));
        storage.push((name, dir.join("best.safetensors").metadata()?.len() as f64));
        models.push(model);
    }
    lab::bars(
        &run.join("loss.svg"),
        "Validation log loss (nats) ↓",
        &scores,
        6,
    )?;

    // Which model had the lowest loss? Compare the saved file sizes below. The files include weights and the fitted preprocessing rules. Peak RAM also includes the data and temporary buffers.

    lab::bars(&run.join("bytes.svg"), "Saved model (bytes) ↓", &storage, 0)?;

    // ## 🎶 5 · Can the harmonica get a different score?
    // Send the **original strings**. A slot is an offset within the fitted categorical block. Here bucket 159 becomes slot 161 because two slots are reserved. Print the active positions in the whole sparse row. What happens to the first four positions?

    let mut chances = [[0.; 3]; 2];
    for (j, model) in models.iter().enumerate() {
        let vocab = model.profile().vocabularies.first();
        let numbers = [Some(1.), Some(178.)];
        let cat = keys.map(|key| [Some(key)]);
        let rows = cat
            .each_ref()
            .map(|c| Row::new(&numbers, &c[..usize::from(vocab.is_some())]));
        let sparse = model.transform_sparse(&rows, 4096)?;
        let predictions = model.predict_sparse(&sparse)?;
        for (i, prediction) in predictions.iter().enumerate() {
            let Prediction::Classification { probabilities, .. } = prediction else {
                unreachable!()
            };
            chances[i][j] = probabilities[1];
            let slot = vocab.and_then(|v| v.id(Some(keys[i])));
            println!(
                "{} · {} · slot {slot:?} · {:?}",
                scores[j].0,
                keys[i],
                sparse.row(i)?
            );
        }
    }
    assert_eq!(chances[0][..2], chances[1][..2]);
    lab::windows(
        &run.join("products.svg"),
        "Chance of buying again · validation shopper 203",
        ["Base", "Hash 256", "Hash 1024"],
        &[("Harmonica", chances[0]), ("Bunting", chances[1])],
    )?;

    // Base and Hash 256 must tie on this example. With 1,024 buckets the network can separate the two products. Did that also lower loss across **all** validation pairs? Check step 4. A more detailed input is not always worth its extra memory.
    //
    // This was **one seed** and a handpicked illustration. The [paired study](../docs/hash-buckets.md) uses three seeds and locks both learners’ choices before scoring October and November.
    Ok(())
}
