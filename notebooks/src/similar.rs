pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🔤 19 · Does training make better neighbors?
    //
    // **UCI Letter Recognition · `cargo notebooks similar`** · [Recipe](../examples/letters/classifier.yaml) · [Follow a letter](../docs/letter-neighbors.md#follow-a-letter)
    //
    // ![A printed D, an orange H and a magnifying glass over a matching D in a type tray](../docs/assets/letter-neighbors.webp)
    //
    // A distorted **D** might look a lot like an **H**. If we train a network to tell letters apart, will it also bring more D’s together?

    // ## 🧠 1 · Train one classifier
    // Use all 12,136 training rows as our **catalog**. Each of the 1,891 validation rows will ask for its nearest neighbors. Validation also guides early stopping, so these are validation results, not test scores.

    use tabrivet::{Config, Row, fit, matrix::DenseMatrix, ranking::CosineIndex};
    let config = Config::load(std::path::Path::new("../examples/letters/classifier.yaml"))?;
    lab::settings!(config);
    let model = lab::timed("Fit + load best epoch", || {
        fit(&config, run.join("letters"))
    })?;

    // ## 📐 2 · Describe each letter two ways
    // **Inputs** have 32 channels: 16 standardized measurements and 16 missing flags. **Embeddings** are the 96 features the network learns in its last hidden layer. Keep the first CSV field (the letter) separate from both.
    //
    // Process 512 rows at a time. We keep the finished matrices, but only one batch of raw measurements and intermediate network values.

    let ((labels, train_x, train_z), (actual, query_x, query_z)) = {
        let encode = |path: &std::path::Path, count: usize| {
            let mut reader = csv::Reader::from_path(path)?;
            let mut records = reader.deserialize::<(usize, [f32; 16])>();
            let mut labels = Vec::with_capacity(count);
            let mut inputs = Vec::with_capacity(count * 32);
            let mut embeddings = Vec::with_capacity(count * 96);
            let mut batch = Vec::with_capacity(512);
            loop {
                batch.clear();
                for record in records.by_ref().take(512) {
                    let (label, values) = record?;
                    labels.push(label);
                    batch.push(values.map(Some));
                }
                if batch.is_empty() {
                    break;
                }
                let rows = batch.iter().map(|x| Row::new(x, &[])).collect::<Vec<_>>();
                let x = model.transform_batch(&rows)?;
                let z = model.embed_transformed(&x)?;
                assert_eq!((x.width(), z.width()), (32, 96));
                inputs.extend(x.into_flat());
                embeddings.extend(z.into_flat());
            }
            assert_eq!(labels.len(), count);
            let x = DenseMatrix::from_flat(32, inputs)?;
            DenseMatrix::from_flat(96, embeddings).map(|z| (labels, x, z))
        };
        let catalog = lab::timed("Catalog", || encode(&config.data.train, 12_136))?;
        let queries = lab::timed("Queries", || encode(&config.data.validation, 1_891))?;
        (catalog, queries)
    };
    println!(
        "Validation · inputs {:?} · embeddings {:?}",
        query_x.shape(),
        query_z.shape()
    );

    // Save the network's first guess for each query. Its output layer expects the **raw embedding**, so keep the original length even though cosine only compares directions.

    let network = model
        .top_classes_embeddings(&query_z, 1)?
        .into_iter()
        .map(|scores| scores[0].class)
        .collect::<Vec<_>>();

    // ## 🔎 3 · Find the ten closest neighbors
    // Search every training row by **cosine similarity ↑**. Higher means more alike in this space. The search uses only vectors, and earlier CSV rows win ties. Each search gets 512 KiB for its result lists. Both timers include building the index.
    //
    // Try `threads = 1` to compare search times. Rerun from step 2 to rebuild the catalog matrices that move into the indexes.

    let threads = 4usize;
    let budget = 512 * 1024;
    let inputs = lab::timed("Exact search · inputs", || {
        CosineIndex::from_embeddings(train_x)?
            .with_threads(threads)?
            .search_batch(&query_x, 10, budget)
    })?;
    let embeddings = lab::timed("Exact search · embeddings", || {
        CosineIndex::from_embeddings(train_z)?
            .with_threads(threads)?
            .search_batch(&query_z, 10, budget)
    })?;

    // ## 📊 4 · How many neighbors share the letter?
    // Now reveal the labels. For a D, three D’s in five slots give **precision@5 = 60%**. Average over all queries, giving each letter example the same weight.

    let precision = {
        let mut scores: Vec<(&'static str, [f64; 3])> = Vec::new();
        for (name, lists) in [("Inputs", &inputs), ("Embeddings", &embeddings)] {
            let rates = [1, 5, 10].map(|k| {
                let mut matches = 0;
                for (hits, &truth) in lists.iter().zip(&actual) {
                    for &(id, _) in &hits[..k] {
                        matches += usize::from(labels[id] == truth);
                    }
                }
                matches as f64 / (actual.len() * k) as f64
            });
            scores.push((name, rates));
        }
        scores
    };
    lab::windows(
        &run.join("precision.svg"),
        "Validation · same-letter precision ↑",
        ["k = 1", "k = 5", "k = 10"],
        &precision,
    )?;

    // ## 🎯 5 · What if we need one answer?
    // Copy the nearest neighbor's label. This rule's **accuracy** is exactly precision@1. Compare it with the network's own prediction, which needs no catalog.

    let correct = network.iter().zip(&actual).filter(|(a, b)| a == b).count();
    println!("Network · {correct} correct out of {}", actual.len());
    lab::bars(
        &run.join("accuracy.svg"),
        "Validation · classification accuracy (%) ↑",
        &[
            ("Nearest input", 100. * precision[0].1[0]),
            ("Nearest vector", 100. * precision[1].1[0]),
            ("Network", 100. * correct as f64 / actual.len() as f64),
        ],
        2,
    )?;

    // With seed 42, the nearest embedding gets 1,838 letters right, compared with 1,794 for inputs and 1,823 for the network. Does the embedding win on every row?

    // ## 🕵️ 6 · Follow one letter
    // Change `example` (1–1,891) or `k` (1–10) and rerun just this cell. Row 9 is a D. Try row 12 next: which space puts the right letter first?

    let example = 9usize;
    let k = 5usize;
    assert!((1..=actual.len()).contains(&example));
    assert!((1..=10).contains(&k));
    let (truth, counts) = {
        let i = example - 1;
        let letter = |id: usize| char::from(b'A' + id as u8);
        let truth = letter(actual[i]);
        println!(
            "Validation row {example} · actual {truth} · network {}",
            letter(network[i])
        );
        let mut counts = Vec::new();
        for (name, hits) in [("Inputs", &inputs[i]), ("Embeddings", &embeddings[i])] {
            println!("{name} · rank · training row · letter · cosine");
            let mut matches = 0;
            for (rank, &(id, cosine)) in hits[..k].iter().enumerate() {
                let label = letter(labels[id]);
                println!(
                    "  #{:2} · training row {:5} · {label} · {cosine:.6}",
                    rank + 1,
                    id + 1
                );
                matches += usize::from(labels[id] == actual[i]);
            }
            counts.push((name, matches as f64));
        }
        (truth, counts)
    };
    lab::bars(
        &run.join("example.svg"),
        &format!("Validation row {example} · {truth} matches out of {k} ↑"),
        &counts,
        0,
    )?;

    // ## 📦 7 · Keep a few examples
    // [Follow a letter](../docs/letter-neighbors.md#follow-a-letter) illustrates the first three validation rows in each seed-42 nearest-neighbor outcome: both hit, only embeddings hit, only inputs hit, both miss. This deliberately gives rare mistakes more space. Use all 1,891 queries for the rates above.
    //
    // `examples.csv` saves both top tens from this run. Letter IDs start at 0 (A) and end at 25 (Z). Ranks and CSV row numbers start at 1, excluding headers. For the full archive, run `cargo xtask letter-neighbors --archive` from the checkout.

    {
        let mut csv = csv::Writer::from_path(run.join("examples.csv"))?;
        csv.write_record([
            "validation_row",
            "actual",
            "network",
            "space",
            "rank",
            "training_row",
            "label",
            "cosine",
            "model_content_sha256",
        ])?;
        for example in [1usize, 2, 3, 9, 35, 41, 12, 30, 130, 209, 555, 596] {
            let i = example - 1;
            for (space, hits) in [("inputs", &inputs[i]), ("embeddings", &embeddings[i])] {
                for (rank, &(id, cosine)) in hits.iter().enumerate() {
                    csv.serialize((
                        example,
                        actual[i],
                        network[i],
                        space,
                        rank + 1,
                        id + 1,
                        labels[id],
                        cosine,
                        model.content_sha256(),
                    ))?;
                }
            }
        }
        csv.flush()?;
    }

    // ## 🗜️ 8 · Can rounding change a vote?
    // [Watch an E turn into an S](../docs/compact-index.md#when-two-letters-swap). Use the same vector for both predictions. The network keeps half the weight. The remaining half goes to the nearest `voters` labels.
    //
    // Which training row just misses the vote? The last match printed gets **no vote**. Try `voters = 4`. Only one index is live at a time. The size includes training labels and excludes the network.

    use tabrivet::{IndexPrecision, NeighborOptions, Prediction};
    let voters = 3usize;
    let inspect = 1169usize;
    assert!((1..=10).contains(&voters) && (1..=actual.len()).contains(&inspect));
    let query = query_z.select_rows(&[inspect - 1], 1024)?;
    println!(
        "Row {inspect} · true {}",
        char::from(b'A' + actual[inspect - 1] as u8)
    );
    for format in [IndexPrecision::F32, IndexPrecision::Int8] {
        let options = NeighborOptions {
            k: voters,
            ..Default::default()
        };
        let votes =
            model.neighbor_classifier_with_precision(&config.data.train, options, format)?;
        let answer = votes.predict_embeddings(&query)?;
        if let Prediction::Classification {
            prediction,
            probabilities,
        } = &answer[0]
        {
            println!(
                "{format:?} · {:.2} MiB · predicts {} ({:.2}%)",
                votes.index_bytes() as f64 / 1_048_576.,
                char::from(b'A' + *prediction as u8),
                100. * probabilities[*prediction]
            );
        }
        let hits = votes.index().search(query.row(0)?, voters + 1)?;
        for (rank, (id, cosine)) in hits.into_iter().enumerate() {
            let letter = char::from(b'A' + votes.reference_labels()[id]);
            let status = if rank < voters { "vote" } else { "no vote" };
            println!("  {letter} · row {:5} · {cosine:.6} · {status}", id + 1);
        }
    }
    Ok(())
}
