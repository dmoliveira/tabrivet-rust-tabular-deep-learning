pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 📱 24 · Can a phone tell sitting from standing?
    //
    // **Smartphone activities · `cargo notebooks motion`** · [Classifier recipe](../examples/motion/classifier.yaml) · [Data and license](../examples/README.md#smartphone-activities) · [Interactive guide](../docs/motion.md)
    //
    // ![A phone at the waist records a repeating wave as a person climbs stairs.](../docs/assets/motion.webp)
    //
    // Imagine lending your phone to a friend. Can a model trained on your movements recognize theirs? Give it **2.56 seconds** of motion and six choices: **0** walking, **1** upstairs, **2** downstairs, **3** sitting, **4** standing or **5** lying down.

    // ## 🌊 1 · Turn a signal into a row
    // In the UCI smartphone study, a phone at the waist records **50 samples per second**. One window holds **128 samples per channel** (128 ÷ 50 = 2.56 s). Body acceleration, rotation rate and total acceleration (including gravity) each have x, y and z axes.
    //
    // The CSV builder keeps the **mean**, **standard deviation** (spread across all 128 samples), **minimum** and **maximum**. That turns 9 × 128 readings into **9 × 4 = 36 inputs**. Gravity can give a clue about phone tilt even when the wearer is still.
    //
    // **Try it:** use the same helper on a toy channel. Start with `stride = 1` (one burst of 32 high samples). Predict what changes at `4` (32 separate peaks), then rerun this cell. This experiment never changes the training data.

    use tabrivet::features::SignalStats;
    let stride = 1usize;
    assert!((1..=4).contains(&stride), "Choose a stride from 1 to 4");
    let mut samples = [0_f32; 128];
    for i in 0..32 {
        samples[i * stride] = 1.;
    }
    let stats = SignalStats::from_samples(&samples)?;
    println!("First 12 samples: {:?}", &samples[..12]);
    println!(
        "Mean {:.3} · std {:.3} · min {} · max {}",
        stats.mean, stats.std, stats.min, stats.max
    );

    // All four numbers stay the same. The summaries keep the amount of variation but lose the order of the samples.

    // ## 👥 2 · Hold out whole people
    // Consecutive windows overlap by **50%**. Samples 1–128 and 65–192 share 64 readings. A random row split could put the same footsteps on both sides. Even windows far apart can share a person’s gait.
    //
    // Train on **5,962 windows from 17 people** and validate on **1,390 from 4 new people**. Leave **2,947 windows from 9 test participants** untouched. Use `subject` to check the split and score each person. Only sensor summaries enter the network.

    use std::collections::{BTreeMap, BTreeSet};
    use tabrivet::{Config, data, fit};
    let config = Config::load("../examples/motion/classifier.yaml".as_ref())?;
    lab::settings!(config);
    let names = [
        "walking",
        "upstairs",
        "downstairs",
        "sitting",
        "standing",
        "lying down",
    ];
    let rows = {
        let mut train = csv::Reader::from_path(&config.data.train)?;
        let header = train.headers()?;
        assert_eq!(&header[0], "subject");
        let mut seen = BTreeSet::new();
        for record in train.records() {
            let row = record?;
            seen.insert(row[0].parse::<u8>()?);
        }
        let mut file = csv::Reader::from_path(&config.data.validation)?;
        let header = file.headers()?;
        assert_eq!(&header[0], "subject");
        assert_eq!(&header[1], "activity");
        assert_eq!(config.schema.features.len(), 36);
        assert!(config.schema.categorical.is_empty());
        assert!(header.iter().skip(2).eq(&config.schema.features));
        let rows = file
            .deserialize::<(u8, usize, [[f32; 4]; 9])>()
            .collect::<csv::Result<Vec<_>>>()?;
        let held: BTreeSet<_> = rows.iter().map(|r| r.0).collect();
        assert!(seen.is_disjoint(&held), "Someone appears in both splits");
        assert_eq!((seen.len(), held.len()), (17, 4));
        println!("Training IDs {seen:?} · validation IDs {held:?}");
        rows
    };
    let n = rows.len();
    let baseline = data::baseline(&config)?;
    assert_eq!(baseline.train.data.rows, 5962);
    assert_eq!(n, 1390);
    assert_eq!(baseline.comparison.data.rows, n as u64);
    println!("{} training · {n} validation", baseline.train.data.rows);

    // ## 🧠 3 · What can we guess without a phone?
    // The **class prior** gives every window the same six probabilities: the activities’ shares of the training set. Its top guess is always the most common training activity. **Accuracy ↑** is the share of validation windows whose top guess matches the label.

    let prior = match &baseline.reference {
        data::BaselineScore::ClassPrior {
            class,
            probabilities,
            accuracy,
            ..
        } => {
            for (i, p) in probabilities.iter().enumerate() {
                println!("{i} · {:10} · {:.2}% of training", names[i], 100. * p);
            }
            println!("Always guess {}", names[*class]);
            100. * accuracy
        }
        _ => unreachable!(),
    };

    // Fit the recipe once. Validation guides early stopping, so these scores describe model selection. Save one prediction and six probabilities per validation window in file order.

    let model = lab::timed("Fit activity classifier", || {
        fit(&config, run.join("motion"))
    })?;
    println!("Model SHA-256 · {}", model.content_sha256());
    let path = run.join("predictions.csv");
    let count = lab::timed("Predict validation", || {
        model.predict_csv(&config.data.validation, &path, config.training.batch_size)
    })?;
    assert_eq!(count, n as u64);
    let predictions = csv::Reader::from_path(&path)?
        .deserialize::<(usize, [f64; 6])>()
        .collect::<csv::Result<Vec<_>>>()?;
    assert_eq!(predictions.len(), n);

    // Count each correct guess once for the whole set, once for the person and once for the activity. Keep the wrong guesses too: `counts[truth][guess]` tells us which labels got mixed up.

    let mut people = BTreeMap::<u8, (usize, usize)>::new();
    let mut counts = [[0usize; 6]; 6];
    let mut correct = 0usize;
    for (&(id, truth, _), &(guess, _)) in rows.iter().zip(&predictions) {
        let hit = usize::from(truth == guess);
        correct += hit;
        let (hits, total) = people.entry(id).or_default();
        *hits += hit;
        *total += 1;
        counts[truth][guess] += 1;
    }
    fn percent(hits: usize, total: usize) -> f64 {
        100. * hits as f64 / total as f64
    }
    println!("Model · {correct} correct · {} misses", n - correct);
    lab::bars(
        &run.join("accuracy.svg"),
        "Validation · accuracy (%) ↑",
        &[("Class prior", prior), ("Model", percent(correct, n))],
        2,
    )?;

    // ## 📊 4 · Whose movement is hardest to recognize?
    // The shipped recipe gets **81.44%** right against **18.92%** for the class prior. That gives every **window** one vote. Change the denominator to one person’s windows at a time. Does the lowest accuracy also correspond to the largest number of misses?

    let mut by_person = Vec::new();
    for (&id, &(hits, total)) in &people {
        println!("Subject {id} · {} misses in {total} windows", total - hits);
        by_person.push((format!("Subject {id}"), percent(hits, total)));
    }
    lab::bars(
        &run.join("subjects.svg"),
        "Validation · accuracy by person (%) ↑",
        &by_person,
        2,
    )?;

    // **Subject 16** accounts for 113 of 258 misses. Accuracy ranges from **69.13% to 88.44%** across just four people. Overlapping windows give us many more rows than independent examples of a new wearer.
    //
    // Now group by the **true activity**. For example, sitting **recall ↑** asks: of all windows labeled sitting, how many did we call sitting? The diagonal of `counts` holds the correct answers.

    let mut recall = Vec::new();
    for (i, guesses) in counts.iter().enumerate() {
        let total = guesses.iter().sum::<usize>();
        println!("{:10} · {} correct out of {total}", names[i], guesses[i]);
        recall.push((names[i], percent(guesses[i], total)));
    }
    lab::bars(
        &run.join("recall.svg"),
        "Validation · recall by activity (%) ↑",
        &recall,
        2,
    )?;

    // ## 🔎 5 · Where do the misses go?
    // **Upstairs** has the lowest recall (55.45%), but **standing** has the most misses (96). Which wrong answer accounts for all 96?
    //
    // Choose a true activity `focus` (0–5). Start with **4 standing**, then try **3 sitting**. Are the two mistakes equally common? Rerun just this cell to see the wrong guesses and their first row numbers.

    let focus = 4usize;
    assert!(focus < names.len(), "Choose an activity from 0 to 5");
    println!("True activity · {}", names[focus]);
    for (guess, &misses) in counts[focus].iter().enumerate() {
        if guess != focus && misses > 0 {
            let first = rows
                .iter()
                .zip(&predictions)
                .position(|(r, prediction)| r.1 == focus && prediction.0 == guess)
                .unwrap();
            println!(
                "Called {} · {misses} times · first row {first}",
                names[guess]
            );
        }
    }
    println!("Correct · {}", counts[focus][focus]);

    // The model mistakes standing for sitting **96 times** and sitting for standing **32 times**. That pair alone explains **128 of 258** mistakes. Try `focus = 1`: does going upstairs look more like walking or going downstairs?
    //
    // **Inspect one window.** Choose `row` (0–1389). Start at **173**, then try **0**. Both show the same person standing. Compare the mean total acceleration along z (`total_acc_z`) and the two tallest bars. Rerun only this cell.

    let row = 173usize;
    assert!(row < n, "Choose a validation row from 0 to {}", n - 1);
    let (subject, truth, channels) = rows[row];
    let (guess, probabilities) = predictions[row];
    println!(
        "Row {row} · subject {subject} · truth {truth} {} · guess {guess} {}",
        names[truth], names[guess]
    );
    println!("Channel          mean      std      min      max");
    for (i, [mean, std, min, max]) in channels.iter().enumerate() {
        let channel = config.schema.features[4 * i].trim_end_matches("_mean");
        println!("{channel:12} {mean:8.4} {std:8.4} {min:8.4} {max:8.4}");
    }
    let chances = std::array::from_fn::<_, 6, _>(|i| (names[i], 100. * probabilities[i]));
    lab::bars(
        &run.join("window.svg"),
        &format!("Row {row} · probability (%) · truth: {}", names[truth]),
        &chances,
        3,
    )?;

    // On row 173 the model favors **sitting (60.66%)** over the truth, **standing (39.25%)**. On row 0 it gives standing **74.90%**. The z mean even changes sign. A phone can tilt while someone stands, so one axis alone is a shaky rule for posture.
    Ok(())
}
