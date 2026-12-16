pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # ⚓ 37 · Can we save a search index for tomorrow?
    //
    // **Six invented headlines · `cargo notebooks harbor`** · [Find matching headlines](../docs/story-search.md)
    //
    // ![An orange bird follows a thread from a lighthouse sketch to a matching picture in a news archive.](../docs/assets/story-search.webp)
    //
    // A reader types **Harbor lighthouse**. Do we send them on a tour or tell them about repairs? Let’s save two search indexes and see if each gives the same answers tomorrow.

    // ## 📰 1 · Meet the night shift
    // An index maps each word to the rows that contain it and a weight for each match. No labels or trained model needed. Keep the catalog handy: the index stores row IDs starting at zero, not the original headlines.

    use std::{fs, path::PathBuf};
    use tabrivet::text::{SearchIndex, SearchMethod, SearchOptions};
    let harbor = PathBuf::from("../examples/harbor");
    let catalog = harbor.join("catalog.csv");
    let queries = harbor.join("queries.csv");
    let mut titles = Vec::new();
    for row in csv::Reader::from_path(&catalog)?.records() {
        let title = row?[0].to_owned();
        println!("{} · {title}", titles.len());
        titles.push(title);
    }
    let questions = csv::Reader::from_path(&queries)?
        .deserialize::<String>()
        .collect::<Result<Vec<_>, _>>()?;
    println!("Readers ask: {questions:?}");

    // ## 🗂️ 2 · Build once, ask often
    // **Inverse document frequency (IDF)** gives more weight to words found in fewer titles. BM25 folds it into the stored matches. TF-IDF also saves one IDF per word to weight new queries. These tiny, warm runs show the steps on the clock, not which method is faster.

    let budget = 64 * 1024;
    let bm25 = lab::timed("Build BM25", || {
        SearchIndex::from_csv(&catalog, "title", SearchMethod::default(), budget)
    })?;
    let tfidf = lab::timed("Build TF-IDF", || {
        SearchIndex::from_csv(&catalog, "title", SearchMethod::Tfidf, budget)
    })?;
    assert_eq!(bm25.source(), tfidf.source());

    // ## 🔦 3 · Follow every match
    // Ask for up to six hits so we see every positive score. A session reuses its scratch space. Copy each list before asking the next question.

    type Hits = Vec<(u32, f32)>;
    fn answers(index: &SearchIndex, queries: &[String], k: usize) -> anyhow::Result<Vec<Hits>> {
        let mut session = index.session();
        let mut lists = Vec::new();
        for query in queries {
            lists.push(session.search(query, k)?.to_vec());
        }
        Ok(lists)
    }
    let k = titles.len();
    let bm_hits = answers(&bm25, &questions, k)?;
    let tf_hits = answers(&tfidf, &questions, k)?;
    for (name, lists) in [("BM25", &bm_hits), ("TF-IDF cosine", &tf_hits)] {
        println!("{name} · (row, score)");
        for (query, hits) in questions.iter().zip(lists) {
            println!("{query}: {hits:?}");
        }
        assert_eq!(lists[0].len(), 4);
        assert_eq!(lists[1].len(), 2);
        assert!(lists[2].is_empty());
    }

    // ## 🛠️ 4 · Repairs or tours?
    // BM25 adds the rewards for both matching words. Here they outweigh the penalty for the longer repair story.

    fn bars(hits: &[(u32, f32)]) -> Vec<(&'static str, f64)> {
        let labels = ["0 · Repairs", "1 · Tours", "2 · Ferry", "3 · Market"];
        hits.iter()
            .map(|&(id, score)| (labels[id as usize], f64::from(score)))
            .collect()
    }
    assert_eq!(bm_hits[0][0].0, 0);
    lab::bars(
        &run.join("bm25.svg"),
        "Harbor lighthouse · BM25 score ↑",
        &bars(&bm_hits[0]),
        6,
    )?;

    // Cosine measures how closely the weighted words point in the same direction. The rarer word *lighthouse* accounts for more of the short tour title. Compare ranks across charts, never bar lengths or scores. Neither scale is a probability.

    assert_eq!(tf_hits[0][0].0, 1);
    lab::bars(
        &run.join("tfidf.svg"),
        "Harbor lighthouse · TF-IDF cosine ↑",
        &bars(&tf_hits[0]),
        6,
    )?;

    // ## ⛴️ 5 · Break a tie
    // Both ferry titles have three words and mention *ferry* once. BM25 ties, so the earlier row wins. Cosine also cares about the weights of the other words. *Orchard* is missing from the vocabulary, so both lists are empty.

    {
        let ferry = &bm_hits[1];
        assert_eq!((ferry[0].0, ferry[1].0), (2, 4));
        assert_eq!(ferry[0].1, ferry[1].1);
        assert_eq!(tf_hits[1][0].0, 2);
        assert!(tf_hits[1][0].1 > tf_hits[1][1].1);
    }

    // **Your turn:** You’ve read rows 0 and 2. Exclude them before picking the top two. Keep IDs in strictly increasing order. Change `Ferry` to `Harbor lighthouse` and rerun just this cell.

    {
        let query = "Ferry";
        let read = [0, 2];
        for &(id, score) in bm25.session().search_excluding(query, &read, 2)? {
            println!("{score:.6} · {}", titles[id as usize]);
        }
    }

    // ## 💾 6 · Pack up for the night
    // **Logical bytes** count the vocabulary, weighted matches and any query IDF, not total RAM. **Disk bytes** measure the whole SafeTensors file, including its header. The content digest fingerprints the settings, catalog identity and index data. Rerun the output-folder cell before saving a second time.

    let bm_file = run.join("bm25.safetensors");
    let tf_file = run.join("tfidf.safetensors");
    let bm_saved = lab::timed("Save BM25", || bm25.save(&bm_file))?;
    let tf_saved = lab::timed("Save TF-IDF", || tfidf.save(&tf_file))?;
    for (file, index, saved) in [(&bm_file, &bm25, &bm_saved), (&tf_file, &tfidf, &tf_saved)] {
        assert_eq!(saved.index_bytes, index.storage_bytes());
        assert_eq!(saved.artifact_bytes as u64, fs::metadata(file)?.len());
        assert_eq!(saved.source.as_ref(), index.source());
        assert_eq!(saved.method, index.method());
        println!(
            "{:?} · {} logical bytes · {} disk bytes\nSHA-256 {}",
            saved.method, saved.index_bytes, saved.artifact_bytes, saved.content_sha256
        );
    }

    // ## 🌅 7 · Reopen without reading the catalog
    // Check the entire save receipt, including `content_sha256`, then replay every query. Even the order of tied rows and the empty list must survive.

    let (bm_open, bm_info) = lab::timed("Reopen BM25", || {
        SearchIndex::load_with_info(&bm_file, budget)
    })?;
    let (tf_open, tf_info) = lab::timed("Reopen TF-IDF", || {
        SearchIndex::load_with_info(&tf_file, budget)
    })?;
    assert_eq!(bm_info, bm_saved);
    assert_eq!(tf_info, tf_saved);
    assert_eq!(answers(&bm_open, &questions, k)?, bm_hits);
    assert_eq!(answers(&tf_open, &questions, k)?, tf_hits);
    println!("Both digests and all six answer lists match.");

    // ## 📬 8 · Send the morning edition
    // `SearchOptions::search_csv` rebuilds from the catalog. `SearchIndex::search_csv` needs only the reopened index and new queries. Compare the exports byte for byte. Ranks start at one. *Orchard* counts as an empty list and gets no CSV row.

    for (name, original, reopened) in [("bm25", &bm25, &bm_open), ("tfidf", &tfidf, &tf_open)] {
        let fresh = run.join(format!("{name}.csv"));
        let replay = run.join(format!("{name}-reopened.csv"));
        let options = SearchOptions {
            method: original.method(),
            k,
            max_index_bytes: budget,
        };
        let first = lab::timed(&format!("{name} · rebuild and export"), || {
            options.search_csv(&catalog, Some(&queries), "title", &fresh)
        })?;
        let next = lab::timed(&format!("{name} · export from reopened index"), || {
            reopened.search_csv(&queries, "title", k, &replay)
        })?;
        assert_eq!(first.catalog, reopened.source().unwrap().catalog);
        assert_eq!(first.queries, next.queries);
        assert_eq!((first.output_rows, first.empty_lists), (6, 1));
        assert_eq!((next.output_rows, next.empty_lists), (6, 1));
        assert_eq!(fs::read(&fresh)?, fs::read(&replay)?);
        println!(
            "{name} · identical exports\n{}",
            fs::read_to_string(replay)?
        );
    }

    // **Tomorrow’s desk:** A reader asks for three hits instead of six. Just change `k` at query time. A new headline arrives about an orchard? Rebuild the index so it knows the word. [When does saving pay off?](../docs/story-search.md#when-does-saving-pay-off)
    Ok(())
}
