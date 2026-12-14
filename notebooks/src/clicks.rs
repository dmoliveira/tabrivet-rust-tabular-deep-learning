pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🖱️ 10 · Which section comes next?
    //
    // **MSNBC · 17 sections · `cargo notebooks clicks`** · [YAML](../examples/msnbc/next.yaml) · [Data and license](../examples/README.md#predict-the-next-news-section)
    //
    // ![Five recorded clicks lead to three possible news sections](../docs/assets/clicks.webp)
    //
    // Given five requests from one visitor, suggest three sections for request six. This is a **multiclass** problem: exactly one section is recorded next. Visitors can revisit a section. The log covers a single day in 1999.

    // ## 👣 1 · Stop at the fifth request
    // Try validation visitor 8. Read the path left to right. Would you pick **frontpage** or **sports**? The target stays hidden until we have a shortlist.

    use tabrivet::features::{History, Transitions};
    use tabrivet::{Config, Row, fit, metrics::ClassificationScores};
    let source = std::path::PathBuf::from("../examples/msnbc");
    let config = Config::load(&source.join("next.yaml"))?;
    let mut names = Vec::new();
    for entry in csv::Reader::from_path(source.join("sections.csv"))?.deserialize() {
        let (id, name): (usize, String) = entry?;
        assert_eq!(id, names.len());
        names.push(name);
    }
    let path = [0_u8, 0, 13, 0, 13];
    println!("{}", path.map(|i| names[i as usize].clone()).join(" → "));
    let history = History::from_events(&path)?;
    println!("{history:?}");

    // **Streak = 1** because sports immediately followed frontpage. **Last count = 2** because we saw sports twice in total. IDs are categories, so the number 13 does not imply a stronger preference than 0.

    // ## 🧮 2 · Learn a transition matrix
    // Use requests five and six, `lag1` and `next`, for each training visitor. A row of the matrix asks: given the current section, how often did each section follow? Add one to every cell before normalizing to avoid assigning zero probability.

    let mut table = Transitions::new(names.len())?;
    let mut train = csv::Reader::from_path(&config.data.train)?;
    let headers = train.headers()?.clone();
    let last = headers.iter().position(|s| s == "lag1").unwrap();
    let next = headers.iter().position(|s| s == "next").unwrap();
    for row in train.deserialize::<[usize; 10]>() {
        let row = row?;
        table.observe(row[last], row[next])?;
    }
    let matrix = table.probabilities()?;
    let sports = 13;
    println!("{:?} · current section × next section", matrix.shape());
    println!(
        "Sports → sports: {:.1}%",
        100. * matrix.row(sports)?[sports]
    );

    // ## 🧠 3 · Give the network all five requests
    // Train on 172,530 visitors. Validation chooses the epoch with lowest **log loss ↓**. A confident mistake costs more than a near tie.

    lab::settings!(config);
    println!("Counts: {:?}", config.schema.features);
    println!("Sections: {:?}", config.schema.categorical);
    let model = lab::timed("Fit + load best epoch", || fit(&config, run.join("next")))?;
    let numeric = [
        history.distinct,
        history.switches,
        history.streak,
        history.last_count,
    ]
    .map(|x| Some(x as f32));
    let choices = {
        let ids = path.map(|i| i.to_string());
        let categories = ids.each_ref().map(|s| Some(s.as_str()));
        model.top_classes(Row::new(&numeric, &categories), 3)?
    };
    let bars = choices
        .iter()
        .map(|s| (names[s.class].clone(), 100. * s.probability))
        .collect::<Vec<_>>();
    lab::bars(
        &run.join("suggestions.svg"),
        "Visitor 8 · next section probability (%)",
        &bars,
        2,
    )?;

    // The three probabilities keep their original scale. The remaining 14 sections share the rest.

    let mut valid = csv::Reader::from_path(&config.data.validation)?;
    assert_eq!(valid.headers()?, &headers);
    let example = valid.deserialize::<[usize; 10]>().nth(7).unwrap()?;
    assert_eq!(example[..5], path.map(usize::from));
    println!("Actual sixth section: {}", names[example[next]]);

    // ## 📊 4 · Score the same 37,053 visitors
    // Compute raw scores as `ln(count + 1)`. Softmax turns them into the transition probabilities from step 2. Both reports use the same log loss and the same rule for ties.

    let mut baseline = ClassificationScores::new(names.len())?;
    let mut logits = Vec::new();
    for i in 0..names.len() {
        let row = table.counts(i)?;
        logits.push(
            row.iter()
                .map(|&n| (n as f64).ln_1p() as f32)
                .collect::<Vec<_>>(),
        );
    }
    let mut valid = csv::Reader::from_path(&config.data.validation)?;
    for row in valid.deserialize::<[usize; 10]>() {
        let row = row?;
        baseline.push_logits(row[next], &logits[row[last]])?;
    }
    let rule = baseline.finish()?;
    let net = lab::timed("Score validation", || {
        model.classification_report(&config.data.validation, 256)
    })?;
    assert_eq!(rule.metrics.rows(), net.metrics.rows());
    assert_eq!(rule.metrics.rows(), 37_053);
    lab::bars(
        &run.join("loss.svg"),
        "Validation · log loss ↓",
        &[
            ("Last section", rule.metrics.score()),
            ("Network", net.metrics.score()),
        ],
        4,
    )?;

    // ## 🎯 5 · One slot or three?
    // **Top-k accuracy ↑** asks how often the true answer appears anywhere in the first k suggestions. Compare methods at the same list size. Giving one method more slots makes the task easier.

    let mut rates = Vec::new();
    for k in [1, 3] {
        for (label, report) in [("Last section", &rule), ("Network", &net)] {
            let score = report.top_k_accuracy[k - 1];
            println!("{label} @{k} · {} matches", score.hits);
            rates.push((format!("{label} @{k}"), 100. * score.accuracy));
        }
    }
    lab::bars(
        &run.join("accuracy.svg"),
        "Validation · top-k accuracy (%) ↑",
        &rates,
        2,
    )?;

    // ## 🗜️ 6 · Keep nine values instead of 103
    //
    // ![Only the marked cells of a wide feature grid go into the small box](../docs/assets/sparse-inputs.webp)
    //
    // The model receives **4 normalized counts + 4 missing flags + 5 × 19 section channels**. Each request activates one channel in its own block. All counts are present, so the flags stay at zero.
    //
    // **Compressed sparse rows (CSR)** store a position and value for each nonzero, plus offsets to find each row. Try `batch = 8192` or `37053`. The byte budget applies to the encoded inputs. Compare the chart with the process peak at the end.

    let batch = 256usize;
    assert!((10..=37_053).contains(&batch));
    let x = {
        let mut csv = csv::Reader::from_path(&config.data.validation)?;
        let ids: [String; 17] = std::array::from_fn(|i| i.to_string());
        let mut features = Vec::with_capacity(batch);
        for record in csv.deserialize::<[u8; 10]>().take(batch) {
            let [a, b, c, d, e, distinct, switches, streak, count, _] = record?;
            let values = [distinct, switches, streak, count].map(|v| Some(f32::from(v)));
            let sections = [a, b, c, d, e].map(|i| Some(ids[i as usize].as_str()));
            features.push((values, sections));
        }
        let rows: Vec<_> = features.iter().map(|(v, s)| Row::new(v, s)).collect();
        lab::timed("Encode directly to CSR", || {
            model.transform_sparse(&rows, 3 << 20)
        })?
    };
    let size = x.summary();
    assert_eq!(x.shape(), (batch, 103));
    assert!(x.row_lengths().all(|n| n == 9));
    println!(
        "{} nonzeros · {:.2}% full",
        size.nonzero,
        100. * size.density
    );
    lab::bars(
        &run.join("inputs.svg"),
        &format!("{batch} visitors · input size (KiB) ↓"),
        &[
            ("Dense", size.dense_bytes as f64 / 1024.),
            ("CSR", size.sparse_bytes as f64 / 1024.),
        ],
        2,
    )?;

    // ## 🔎 7 · Turn nine inputs into 32 learned features
    // `embed_sparse` gives us a **dense** vector per visitor. With `reuse = true`, we send it straight to the output layer. Try `false` to get the same suggestions by running the hidden layers again.

    let reuse = true;
    let vectors = lab::timed("Extract embeddings", || model.embed_sparse(&x))?;
    let suggestions = lab::timed("Three suggestions each", || {
        if reuse {
            model.top_classes_embeddings(&vectors, 3)
        } else {
            model.top_classes_sparse(&x, 3)
        }
    })?;
    assert_eq!(vectors.shape(), (batch, 32));
    assert_eq!(suggestions[7][0].class, choices[0].class);
    println!("Embedding shape: {:?}", vectors.shape());

    // Change `visitor` from 8 to 2 and rerun only this cell. Visitor 2 stayed on **msn-sports** all five times. Why do the five ones land at different positions? Open `channels.csv` to see the exact values.

    let visitor = 8usize;
    assert!((1..=batch).contains(&visitor));
    {
        let mut csv = csv::Writer::from_path(run.join("channels.csv"))?;
        csv.write_record(["visitor", "column", "value"])?;
        for &(column, value) in x.row(visitor - 1)? {
            println!("Column {column:>3} · {value:+.4}");
            csv.serialize((visitor, column, value))?;
        }
        csv.flush()?;
        for score in &suggestions[visitor - 1] {
            println!("{} · {:.2}%", names[score.class], 100. * score.probability);
        }
        println!(
            "First four learned values: {:?}",
            &vectors.row(visitor - 1)?[..4]
        );
    }

    // Each of the five positions has its own vocabulary. Visitor 8 activates columns 10, 29, 53, 67 and 91. **Column 0** is the first count. A negative value means the count is below the training mean.

    // ## 🧭 8 · Does length matter?
    //
    // ![One punched card supplies both a similarity search and a prediction](../docs/assets/embedding-reuse.webp)
    //
    // **Cosine similarity ↑** compares directions. Among the first ten visitors, find the nearest other visitor. Now shrink or stretch a **copy** of each vector to length one. Does the model still give its original favorite the same probability?

    let ten = vectors.select_rows(&(0..10).collect::<Vec<_>>(), 10 * 32 * 4)?;
    let mut unit = ten.clone();
    unit.normalize_rows();
    let changed = model.top_classes_embeddings(&unit, names.len())?;

    // Ask for two neighbors because one can be the visitor themselves. Keep the best **other** match. Compare that same pair again with both vectors at unit length.

    let mut pairs = Vec::new();
    for (i, row) in ten.rows().enumerate() {
        let closest = tabrivet::ranking::neighbors(row, ten.rows(), 2)?;
        let (other, cosine) = closest.into_iter().find(|&(j, _)| j as usize != i).unwrap();
        let peer = unit.row(other as usize)?;
        let unit_cosine = tabrivet::ranking::neighbors(unit.row(i)?, [peer], 1)?[0].1;
        let first = &suggestions[i][0];
        let same = changed[i].iter().find(|s| s.class == first.class).unwrap();
        pairs.push((other + 1, cosine, unit_cosine, same.probability));
    }

    // Try `reader = 2` or any number from 1 to 10. Both bars track **the same section**. The unit-length copy is a demonstration; always send the original embedding to the trained model.

    let reader = 8usize;
    assert!((1..=10).contains(&reader));
    let (near, before, after, p) = pairs[reader - 1];
    let pick = suggestions[reader - 1][0];
    println!("Neighbor {near} · cosine {before:.5} → {after:.5}");
    println!(
        "Unit-length favorite: {}",
        names[changed[reader - 1][0].class]
    );
    lab::bars(
        &run.join("length.svg"),
        &format!(
            "Visitor {reader} · probability of {} (%)",
            names[pick.class]
        ),
        &[
            ("Original", 100. * pick.probability),
            ("Unit length", 100. * p),
        ],
        2,
    )?;

    // **Export for later.** Keep the original vectors, model identity, neighbors and both sets of scores in `vectors.csv`. Compare your results with the [interactive example](../docs/embedding-reuse.md#keep-the-original-vector).

    {
        let mut csv = csv::Writer::from_path(run.join("vectors.csv"))?;
        let header = [
            "visitor",
            "neighbor",
            "cosine",
            "unit_cosine",
            "favorite",
            "probability",
            "unit_probability",
            "unit_favorite",
            "unit_best_probability",
            "model_content_sha256",
        ];
        csv.write_record(
            header
                .map(String::from)
                .into_iter()
                .chain((0..ten.width()).map(|i| format!("embedding_{i}"))),
        )?;
        for (i, row) in ten.rows().enumerate() {
            let (near, before, after, p) = pairs[i];
            let first = suggestions[i][0];
            csv.serialize((
                i + 1,
                near,
                before,
                after,
                first.class,
                first.probability,
                p,
                changed[i][0].class,
                changed[i][0].probability,
                model.content_sha256(),
                row,
            ))?;
        }
        csv.flush()?;
    }

    // **Try next:** Run the commands below from the checkout to measure [batch size](../docs/sparse-inputs.md#choose-a-batch) and [embedding reuse](../docs/embedding-reuse.md#time-both-outputs) in fresh processes. For a stronger two-section rule and a breakdown by switches and repeats, run `cargo playbook --only msnbc`.

    {
        let checkpoint = run.join("next/best.safetensors").canonicalize()?;
        let root = std::path::Path::new("..").canonicalize()?;
        let file = checkpoint.strip_prefix(&root).unwrap_or(&checkpoint);
        println!("cargo xtask sparse-inputs \"{}\"", file.display());
        println!("cargo xtask embedding-reuse \"{}\"", file.display());
    }
    Ok(())
}
