pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🖥️ 13 · Which visit is missing?
    //
    // **UCI Anonymous Microsoft Web Data · `cargo notebooks msweb`** · [Data and split](../examples/README.md#recover-a-hidden-site-area) · [Base YAML](../examples/msweb/ranking.yaml) · [Vote YAML](../examples/msweb/votes.yaml)
    //
    // ![Support and Search point to a missing book on a desktop computer](../docs/assets/msweb.webp)
    //
    // A visitor opened **Support Desktop** and **Microsoft.com Search**. What else did they visit that week? The log is unordered. Hide one area, rank the rest and see when a simple rule beats a neural network.

    // ## 🗺️ 1 · Read the catalog and visit sets
    // Each sparse row represents one visitor. Store only the IDs they saw. Keep the answer in a **separate vector**. Give each visit matrix a 4 MiB output budget.

    use tabrivet::features::{AssociationSummary, Associations, Tfidf};
    use tabrivet::matrix::{CsrBuilder, CsrMatrix, DenseMatrix};
    use tabrivet::ranking::{report_recommendations, sample_unseen};
    use tabrivet::{Config, fit};
    let data = std::path::PathBuf::from("../examples/msweb");
    let budget = 4usize << 20;
    let mut titles = Vec::new();
    let mut documents = Vec::new();
    for row in csv::Reader::from_path(data.join("areas.csv"))?.deserialize() {
        let (id, _, title, path): (usize, u16, String, String) = row?;
        assert_eq!(id, titles.len());
        documents.push(format!("{title} {path}"));
        titles.push(title.trim().to_owned());
    }
    let n = titles.len();
    println!("{n} areas · IDs 0 to {}", n - 1);

    let mut tables = Vec::new();
    {
        let mut unique = std::collections::HashSet::new();
        for split in ["reference", "train", "validation"] {
            let mut rows = CsrBuilder::new(n, budget)?;
            let mut ids = Vec::new();
            let mut answers = Vec::new();
            let file = data.join(format!("{split}.csv"));
            for entry in csv::Reader::from_path(file)?.records() {
                let row = entry?;
                assert!(unique.insert(row[0].to_owned()));
                let seen = row[1].split_whitespace().map(|s| Ok((s.parse()?, 1.)));
                rows.try_push_row(seen)?;
                if let Some(target) = row.get(2) {
                    ids.push(row[0].to_owned());
                    answers.push(target.parse::<usize>()?);
                }
            }
            let matrix = rows.finish()?;
            let size = matrix.summary();
            println!(
                "{split}: {} people · {} visible visits",
                size.rows, size.nonzero
            );
            tables.push((ids, matrix, answers));
        }
    }
    let (visitors, valid, hidden) = tables.pop().unwrap();
    let (users, train, positives) = tables.pop().unwrap();
    let (_, reference, _) = tables.pop().unwrap();
    let example = 0usize;
    println!("{} saw:", visitors[example]);
    for &(id, _) in valid.row(example)? {
        println!("  {}", titles[id as usize]);
    }

    // ## 🧮 2 · Which way does the rule point?
    // Fit counts only on the **19,522 reference visitors**. For A = Support Desktop and B = Knowledge Base, compare B’s overall rate with its rate among visitors to A. Swap the direction. Why does the last bar change?

    let pairs = lab::timed("Count pairs", || Associations::fit(&reference, budget))?;
    let ab = pairs.rule(1, 3)?;
    let ba = pairs.rule(3, 1)?;
    println!("{} shared · {:.2}× lift", ab.shared, ab.lift.unwrap());
    println!("{} bytes for all pair counts", pairs.storage_bytes());
    lab::bars(
        &run.join("rules.svg"),
        "Reference visitors · share (%)",
        &[
            (
                "B overall",
                100. * f64::from(ab.to_count) / f64::from(pairs.rows()),
            ),
            ("B given A", 100. * ab.confidence.unwrap()),
            ("A given B", 100. * ba.confidence.unwrap()),
        ],
        2,
    )?;

    // **Confidence** divides the same 1,059 shared visitors by different totals. **Lift** compares a conditional rate with the overall rate. Both directions have the same lift. Area 293 never appears here, so its lift is undefined.

    assert_eq!(ab.lift, ba.lift);
    assert_eq!(pairs.rule(1, 293)?.lift, None);
    let x = pairs.summarize(&valid, 0, 3)?;
    println!(
        "d10003 → Knowledge Base · mean {:.2}% · strongest {:.2}%",
        x.mean_confidence * 100.,
        x.max_confidence * 100.
    );

    // ## 📝 3 · Join text and behavior
    // Fit TF-IDF on the area titles and paths. Sum each visitor’s visible word vectors and normalize. The dot product with a candidate gives its text similarity. The other seven features come from visible visits and reference counts.

    let words = Tfidf::fit(&documents, 4096)?.transform(&documents)?;
    let inverted = words.transpose()?;
    let mut train_text = train.mul_sparse(&words, budget)?;
    let mut valid_text = valid.mul_sparse(&words, budget)?;
    train_text.normalize_rows();
    valid_text.normalize_rows();
    println!("Area × word matrix: {:?}", words.shape());

    // Start with eight inputs per candidate. Use `ln(1 + x)` for skewed counts and lift. A missing rule contributes zero. Cosine adds up similarities between the candidate’s visitors and the visitors to each visible area.

    let inputs = [
        "log_visitors",
        "seen_count",
        "text",
        "cosine",
        "mean_confidence",
        "max_confidence",
        "log_lift",
        "log_shared",
    ];
    fn features(x: AssociationSummary, text: f32) -> [f32; 8] {
        [
            (x.candidate_count as f32).ln_1p(),
            x.seen_count as f32,
            text,
            x.cosine_sum,
            x.mean_confidence as f32,
            x.max_confidence as f32,
            x.max_lift.ln_1p() as f32,
            (x.max_shared as f32).ln_1p(),
        ]
    }
    let mut scores = vec![0.; n];
    valid_text.mul_sparse_row(0, &inverted, &mut scores)?;
    for (name, value) in inputs.iter().zip(features(x, scores[3])) {
        println!("{name:16} {value:.4}");
    }

    // ### 🗳️ Save a ninth input for a second fit
    // Starting at A, someone who also saw B and C gives **half a vote** to each. Someone who saw only A sits out. Average over voters, using the reference set only. Keep every positive link. For a candidate, average its incoming vote scores over the visitor’s visible areas.

    let graph = lab::timed("Split votes", || reference.peer_votes(n - 1, budget))?;
    let size = graph.summary();
    println!("{} links · {} CSR bytes", size.nonzero, size.sparse_bytes);
    let mut votes = vec![0.; n];
    valid.mul_sparse_row(0, &graph, &mut votes)?;
    println!("A → B: {:.2}% of the votes", 100. * graph.get(1, 3)?);
    println!("d10003 → B: {:.5}", votes[3] / valid.row(0)?.len() as f32);

    // ## 🎲 4 · Which candidates compete?
    // **Training:** block the visible areas and the hidden visit. Draw 31 distinct alternatives with a stable visitor key, then put back the positive. An unrecorded visit is not an explicit dislike.
    //
    // **Validation:** rank every unseen area. Reuse the candidate and score buffers, writing one visitor at a time. The IDs group the rows and identify results. They never enter the network.

    let alternatives = 31usize;
    assert!((1..=31).contains(&alternatives));
    for (split, ids, seen, targets, profiles) in [
        ("train", &users, &train, &positives, &train_text),
        ("validation", &visitors, &valid, &hidden, &valid_text),
    ] {
        let start = std::time::Instant::now();
        let mut out = csv::Writer::from_path(run.join(format!("{split}.csv")))?;
        out.serialize((["visitor", "area"], inputs, "peer_vote", "visited"))?;
        let mut candidates = Vec::with_capacity(n);
        let mut rows = 0;
        for (i, id) in ids.iter().enumerate() {
            let target = targets[i];
            assert_eq!(seen.get(i, target)?, 0.);
            let visible = seen.row(i)?.iter().map(|p| p.0 as usize);
            candidates.clear();
            if split == "train" {
                let mut blocked: Vec<_> = visible.collect();
                blocked.push(target);
                blocked.sort_unstable();
                let key = format!("negatives:{id}");
                candidates.extend(sample_unseen(n, &blocked, alternatives, key)?);
                candidates.push(target);
                candidates.sort_unstable();
            } else {
                let mut skip = visible.peekable();
                candidates.extend((0..n).filter(|j| skip.next_if_eq(j).is_none()));
            }
            profiles.mul_sparse_row(i, &inverted, &mut scores)?;
            seen.mul_sparse_row(i, &graph, &mut votes)?;
            let count = seen.row(i)?.len() as f32;
            for &area in &candidates {
                let values = features(pairs.summarize(seen, i, area)?, scores[area]);
                let peer_vote = votes[area] / count;
                out.serialize((id, area, values, peer_vote, u8::from(area == target)))?;
                rows += 1;
            }
        }
        out.flush()?;
        println!(
            "⏱ {split} · {rows} candidate rows · {:.1?}",
            start.elapsed()
        );
    }
    drop((train_text, train, users, positives));

    // ## 🧠 5 · Fit RankNet and reveal the answer
    // The first YAML selects the original eight inputs, leaving `peer_vote` out. RankNet learns to score the hidden visit above alternatives for the **same** visitor. Validation NDCG@10 chooses the epoch. The test file stays closed. Export the ten highest scores per visitor.

    let recipe = run.join("ranking.yaml");
    std::fs::copy(data.join("ranking.yaml"), &recipe)?;
    let config = Config::load(&recipe)?;
    lab::settings!(config);
    let model = lab::timed("Fit + load best epoch", || fit(&config, run.join("ranker")))?;
    let ranked = run.join("ranked.csv");
    let written = lab::timed("Score validation + write top tens", || {
        model.recommend_csv(&config.data.validation, &ranked, 256, "visitor", "area", 10)
    })?;
    assert_eq!(written as usize, visitors.len() * 10);
    println!("Model content · {}", model.content_sha256());

    fn top_tens(
        file: &std::path::Path,
        visitors: &[String],
        seen: &CsrMatrix,
    ) -> csv::Result<Vec<[u32; 10]>> {
        let mut lists = vec![[0; 10]; visitors.len()];
        let mut reader = csv::Reader::from_path(file)?;
        let mut rows = reader.deserialize::<(String, usize, u32, f64)>();
        for (i, list) in lists.iter_mut().enumerate() {
            for (j, entry) in list.iter_mut().enumerate() {
                let (visitor, rank, area, _) = rows.next().expect("missing suggestion")?;
                assert_eq!(visitor, visitors[i]);
                assert_eq!(rank, j + 1);
                assert_eq!(seen.get(i, area as usize).expect("catalog ID"), 0.);
                *entry = area;
            }
        }
        assert!(rows.next().is_none());
        Ok(lists)
    }
    let neural = top_tens(&ranked, &visitors, &valid)?;
    for (j, &area) in neural[example].iter().take(3).enumerate() {
        println!("{} · {}", j + 1, titles[area as usize]);
    }
    println!("Hidden visit: {}", titles[hidden[example]]);

    // ## 🔍 6 · Give five simple rules the same task
    // Use the visible matrix as an **exclusion mask** before selecting ten. An area can help build the profile but cannot take a slot. Text and co-visit scores have different scales, so the hybrid combines their ranks. Rules can leave slots empty if no more scores are positive.

    let text = valid_text.mul_sparse_top_k_excluding(&inverted, &valid, 10, budget)?;
    let links = reference.presence_cosines(budget)?;
    let cosine = valid.mul_dense_top_k_excluding(&links, &valid, 10, budget)?;
    let hybrid = CsrMatrix::fuse_ranks(&[(&text, 1.), (&cosine, 1.)], 10, 60, budget)?;
    let suggested = text.ranked_columns().nth(example).unwrap();
    for (j, area) in suggested.iter().enumerate() {
        println!("Text #{} · {}", j + 1, titles[*area as usize]);
    }

    // Popularity uses overall visitor counts. Confidence adds up conditional rates from visible areas to each candidate. A sum can exceed one, so read it as a score.

    let mut counts = Vec::new();
    let mut rates = Vec::new();
    for a in 0..n {
        counts.push(pairs.count(a)? as f32);
        for b in 0..n {
            let rate = if a == b {
                0.
            } else {
                pairs.rule(a, b)?.confidence.unwrap_or(0.)
            };
            rates.push(rate as f32);
        }
    }
    let ones = CsrMatrix::from_sorted_rows(1, std::iter::repeat_n([(0, 1.)], visitors.len()))?;
    let popularity =
        ones.mul_dense_top_k_excluding(&DenseMatrix::from_flat(n, counts)?, &valid, 10, budget)?;
    let confidence =
        valid.mul_dense_top_k_excluding(&DenseMatrix::from_flat(n, rates)?, &valid, 10, budget)?;

    // ## 📈 7 · Compare the same 3,398 visitors
    // **Hit rate ↑** counts a match anywhere in the first k slots. **NDCG ↑** rewards earlier matches. With one hidden area, a hit at rank two earns `1 / log₂(3) ≈ 0.631`. A miss scores zero. Each visitor gets one vote.

    let labels = CsrMatrix::from_sorted_rows(n, hidden.iter().map(|&id| [(id, 1.)]))?;
    let ks = [1, 3, 5, 10];
    let mut reports = Vec::new();
    for (name, lists) in [
        ("Popularity", &popularity),
        ("Text", &text),
        ("Cosine", &cosine),
        ("Confidence", &confidence),
        ("Hybrid", &hybrid),
    ] {
        reports.push((
            name,
            report_recommendations(&labels, lists.ranked_columns(), &ks)?,
        ));
    }
    reports.push(("RankNet", report_recommendations(&labels, &neural, &ks)?));
    let mut hits = Vec::new();
    let mut quality = Vec::new();
    for (name, r) in &reports {
        let at = &r.ranking.at_k;
        hits.push((*name, [at[0].hit_rate, at[1].hit_rate, at[3].hit_rate]));
        quality.push((*name, at[3].ndcg));
    }
    lab::windows(
        &run.join("hits.svg"),
        "Validation · hit rate ↑",
        ["1 slot", "3 slots", "10 slots"],
        &hits,
    )?;

    lab::bars(
        &run.join("order.svg"),
        "Validation · NDCG@10 ↑",
        &quality,
        4,
    )?;

    // ## ⚖️ 8 · Who gained and who lost?
    // Count visitors where **only one** method recovered the hidden area. With the defaults RankNet wins 127 and loses 51 at ten slots: **76 extra hits** overall. Change `slots` to 1 or 3. Does the same tradeoff hold?

    let slots = 10usize;
    assert!((1..=10).contains(&slots));
    let mut only = [0u32; 2];
    for (i, rule) in confidence.ranked_columns().enumerate() {
        let target = hidden[i] as u32;
        let a = neural[i][..slots].contains(&target);
        let b = rule.iter().take(slots).any(|&id| id == target);
        only[0] += u32::from(a && !b);
        only[1] += u32::from(b && !a);
    }
    lab::bars(
        &run.join("changes.svg"),
        &format!("Validation · hits unique to one method @{slots}"),
        &[
            ("RankNet only", f64::from(only[0])),
            ("Rule only", f64::from(only[1])),
        ],
        0,
    )?;

    // ## 💾 9 · Check exposure
    // Save all four cutoffs in `comparison.csv`. **Distinct areas** counts the catalog IDs shown at least once. Which rule shows more areas but finds fewer hidden visits?

    let mut out = csv::Writer::from_path(run.join("comparison.csv"))?;
    out.write_record([
        "method",
        "k",
        "hits",
        "hit_rate",
        "ndcg",
        "mrr",
        "returned",
        "short_lists",
        "areas",
        "coverage",
    ])?;
    for (name, report) in &reports {
        let exposure = report.exposure[3];
        println!(
            "{name:10} · {} of {n} areas · {} short lists",
            exposure.distinct_items, exposure.lists_shorter_than_k
        );
        for (r, e) in report.ranking.at_k.iter().zip(&report.exposure) {
            out.serialize((
                name,
                r.k,
                r.hits,
                r.hit_rate,
                r.ndcg,
                r.mrr,
                e.returned,
                e.lists_shorter_than_k,
                e.distinct_items,
                e.catalog_coverage,
            ))?;
        }
    }
    out.flush()?;

    // ## 🔀 10 · What if the model gets the wrong text score?
    // Keep the trained network. Within each visitor’s list, shuffle **text**, **co-visit cosine** or **both**. Each round uses the same donors for all three experiments. The hidden visit stays in place.

    let options = tabrivet::PermutationOptions {
        repeats: 10,
        seed: 42,
        sample_rows: None,
    };
    let shuffled = lab::timed("Ten validation shuffles per group", || {
        model.grouped_permutation_importance(
            &config.data.validation,
            128,
            options,
            &[&["text"], &["cosine"], &["text", "cosine"]],
        )
    })?;
    let ndcg_at_10 = match shuffled.baseline {
        tabrivet::Metrics::Ranking { ndcg_at_10, .. } => ndcg_at_10,
        _ => unreachable!(),
    };
    assert_eq!(ndcg_at_10, reports.last().unwrap().1.ranking.at_k[3].ndcg);
    println!("Original NDCG@10 ↑ {ndcg_at_10:.5}");
    let mut draws = csv::Writer::from_path(run.join("shuffles.csv"))?;
    draws.write_record(["inputs", "round", "ndcg_change", "ndcg_at_10"])?;
    for group in &shuffled.groups {
        let key = group.features.join(" + ");
        println!("{key:14} mean change {:+.5}", -group.loss_increase);
        for (i, &loss) in group.per_shuffle.iter().enumerate() {
            draws.serialize((&key, i + 1, -loss, ndcg_at_10 - loss))?;
        }
    }
    draws.flush()?;

    // **Read the sign.** The report gives the drop in NDCG. Negate it to plot the **change in score**: right means better, left means worse. Change `signal` to `"cosine"` or `"text + cosine"` and rerun just this cell. Each plot fits its own scale, so compare the printed values.

    let signal = "text";
    let gains: Vec<_> = shuffled
        .groups
        .iter()
        .find(|g| g.features.join(" + ") == signal)
        .expect("choose text, cosine or text + cosine")
        .per_shuffle
        .iter()
        .map(|drop| -drop)
        .collect();
    let label = match signal {
        "text" => "Text",
        "cosine" => "Co-visits",
        _ => "Text + co-visits",
    };
    let (svg, table) = lab::changes(&format!("{label} · validation NDCG@10"), &gains)?;
    lab::save_svg(&run.join("shuffles.svg"), &svg, &table)?;

    // With the defaults, shuffling text **improved** the score in nine rounds, by just **0.00045** on average across all ten. Co-visit shuffles hurt in every round. This tests one fitted network. Training again without an input lets the other weights adapt.
    //
    // ## 🗳️ 11 · Replace mean confidence with peer votes
    // ![A single token split equally between a teapot and a tin of tea](../docs/assets/peer-votes.webp)
    //
    // Use the **same rows, seed and training settings**. The new YAML replaces `mean_confidence` with `peer_vote`. We also try a simple rule: add the votes from visible areas and exclude those areas before selecting ten.

    let vote_recipe = run.join("votes.yaml");
    std::fs::copy(data.join("votes.yaml"), &vote_recipe)?;
    let vote_config = Config::load(&vote_recipe)?;
    lab::settings!(vote_config);
    println!("Inputs: {}", vote_config.schema.features.join(", "));
    let vote_model = lab::timed("Fit with peer votes", || {
        fit(&vote_config, run.join("votes"))
    })?;
    println!("Model content · {}", vote_model.content_sha256());
    let vote_file = run.join("vote-ranked.csv");
    lab::timed("Score validation + write vote top tens", || {
        vote_model.recommend_csv(
            &vote_config.data.validation,
            &vote_file,
            256,
            "visitor",
            "area",
            10,
        )
    })?;
    let vote_net = top_tens(&vote_file, &visitors, &valid)?;
    let vote_rule = valid.mul_sparse_top_k_excluding(&graph, &valid, 10, budget)?;

    // **Compare people, not just totals.** Subtract the hits shared by both networks to count gains and losses. Save all ten cutoffs in `peer-votes.csv`. Each method gets the same hidden answers, even when a rule returns fewer than ten results.

    let cutoffs: Vec<_> = (1..=10).collect();
    let rates = report_recommendations(&labels, confidence.ranked_columns(), &cutoffs)?;
    let peers = report_recommendations(&labels, vote_rule.ranked_columns(), &cutoffs)?;
    let base = report_recommendations(&labels, &neural, &cutoffs)?;
    let voted = report_recommendations(&labels, &vote_net, &cutoffs)?;
    let mut paired = Vec::new();
    let mut file = csv::Writer::from_path(run.join("peer-votes.csv"))?;
    file.write_record([
        "k",
        "base_hits",
        "vote_hits",
        "gained",
        "lost",
        "confidence_ndcg",
        "rule_ndcg",
        "base_ndcg",
        "vote_ndcg",
    ])?;
    for (i, &k) in cutoffs.iter().enumerate() {
        let mut both = 0;
        for (visitor, &answer) in hidden.iter().enumerate() {
            let id = answer as u32;
            if neural[visitor][..k].contains(&id) && vote_net[visitor][..k].contains(&id) {
                both += 1;
            }
        }
        let a = base.ranking.at_k[i];
        let b = voted.ranking.at_k[i];
        let gained = b.hits - both;
        let lost = a.hits - both;
        paired.push((gained, lost));
        file.serialize((
            k,
            a.hits,
            b.hits,
            gained,
            lost,
            rates.ranking.at_k[i].ndcg,
            peers.ranking.at_k[i].ndcg,
            a.ndcg,
            b.ndcg,
        ))?;
    }
    file.flush()?;

    // **Try it:** change `top` to 1, 3 or 5 and rerun only this cell. Which comparison changes more: the two rules or the two networks? Each chart uses its own scale.

    let top = 10usize;
    assert!((1..=10).contains(&top));
    let (gained, lost) = paired[top - 1];
    println!("Vote net vs base · {gained} gained · {lost} lost");
    let mut order = Vec::new();
    for (name, result) in [
        ("Confidence", &rates),
        ("Peer rule", &peers),
        ("Base net", &base),
        ("Vote net", &voted),
    ] {
        let score = result.ranking.at_k[top - 1];
        let reach = result.exposure[top - 1];
        println!(
            "{name:10} · {} hits · {} areas shown",
            score.hits, reach.distinct_items
        );
        order.push((name, score.ndcg));
    }
    lab::bars(
        &run.join("peer-votes.svg"),
        &format!("Validation · NDCG@{top} ↑"),
        &order,
        5,
    )?;

    // At ten slots, the peer rule found **seven more** visits than the base network but earned **lower NDCG**. Look at the first slot to see why. The vote network gained 94 matches and lost 28 against the base. [Compare by history size](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/peer-votes.html#who-gained-a-hit) or [check the three seeds](../docs/peer-votes.md#which-inputs-won).
    //
    // **Try next:** rerun from setup with `alternatives = 7` in step 4. Compare training time and NDCG@10 on the **same full validation table**.
    //
    // To see a case where text wins, set `example = 10` in step 1 and [reveal d10074](https://dmoliveira.github.io/tabrivet-rust-tabular-deep-learning/msweb.html#reveal-a-visit).
    Ok(())
}
