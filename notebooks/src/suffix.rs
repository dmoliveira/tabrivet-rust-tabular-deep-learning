pub fn run(run: &std::path::Path) -> anyhow::Result<()> {
    // # 🧩 21 · How much should one match count?
    //
    // **MSNBC · `cargo notebooks suffix`** · [Recipe](../examples/msnbc/next.yaml) · [Data and license](../examples/README.md#predict-the-next-news-section) · [Interactive guide](../docs/suffix.md)
    //
    // ![A magnifying glass highlights two sports clicks at the end of a five-click path.](../docs/assets/suffix.webp)
    //
    // Only one training visitor took the same five steps as validation visitor **91**. That visitor stayed on **misc**. Would you bet on a repeat?

    // ## 👣 1 · Read the path
    // Each row gives five sections in time order, four counts describing those clicks and the sixth section to predict. Number visitors from 1 after the header. Keep the answer hidden for now.

    use tabrivet::{Backend, Config, Prediction, Predictor, Row, features::SuffixModel, fit};
    let source = std::path::PathBuf::from("../examples/msnbc");
    let config = Config::load(&source.join("next.yaml"))?;
    let mut names = Vec::new();
    for entry in csv::Reader::from_path(source.join("sections.csv"))?.deserialize() {
        let (id, name): (usize, String) = entry?;
        assert_eq!(id, names.len());
        names.push(name);
    }
    let valid = csv::Reader::from_path(&config.data.validation)?
        .deserialize::<([u8; 5], [u8; 4], u8)>()
        .collect::<csv::Result<Vec<_>>>()?;
    let path = valid[90].0;
    println!(
        "91 · {}",
        path.map(|i| names[i as usize].clone()).join(" → ")
    );

    // ## 🧮 2 · Count matching endings
    // A **suffix** is the last part of a path. For each training row, count what came next after the last click, the last two clicks and so on up to five. Save the counts once. `load` checks the SHA-256 checksum before we use them.

    let file = run.join("suffix.safetensors");
    let budget = 1 << 20;
    let checksum = {
        let model = lab::timed("Count training endings", || {
            SuffixModel::fit_csv(&config.data.train, &config.schema, 5, budget)
        })?;
        println!(
            "{} histories · {} table bytes",
            model.contexts(),
            model.storage_bytes()
        );
        model.save(&file)?
    };
    println!(
        "File: {} bytes · content SHA-256: {checksum}",
        file.metadata()?.len()
    );

    let support = {
        let (model, verified) = SuffixModel::load_with_digest(&file, budget)?;
        assert_eq!(checksum, verified);
        let mut support = Vec::new();
        for length in 1..=5 {
            let ending = &path[5 - length..];
            let counts = model.counts(ending)?;
            let total = counts.iter().sum::<u32>();
            println!(
                "Depth {length} · {total} matches · {} stayed on misc",
                counts[6]
            );
            support.push(total);
        }
        support
    };
    assert_eq!(support[4], 1);

    // ## ⚖️ 3 · Give shorter paths a vote
    // Start with overall next-section counts plus one per section. At each longer ending, **strength** tells us how many votes to borrow from the shorter prediction. Split those votes among sections in proportion to their probabilities.
    //
    // With one exact match, its vote gets **1/2** of the final say at strength 1 and **1/101** at strength 100. Watch what happens to **local**, the section just before misc.

    let chances = {
        let model = SuffixModel::load(&file, budget)?;
        let mut bars = Vec::new();
        for strength in [1, 100] {
            let p = model.probabilities(&path, strength)?;
            for id in [6, 3] {
                bars.push((format!("{} · {strength}", names[id]), 100. * p[id]));
            }
        }
        bars
    };
    lab::bars(
        &run.join("smoothing.svg"),
        "Visitor 91 · next section (%) by strength",
        &chances,
        2,
    )?;

    // **◎ Reveal:** Visitor 91 returned to **local**. Strength 100 raises its probability from **7.43% to 58.74%**, enough to overtake misc. The other 15 sections share the remaining probability.

    println!("91 · actual sixth click: {}", names[valid[90].2 as usize]);

    // ## 🔍 4 · What if nobody took that path?
    // Try visitor **24**. With zero exact matches, keep the prediction from the longest ending seen in training. Check that dropping the unmatched clicks gives exactly the same probabilities.

    let fallback = {
        let model = SuffixModel::load(&file, budget)?;
        let unseen = valid[23].0;
        println!(
            "24 · {}",
            unseen.map(|i| names[i as usize].clone()).join(" → ")
        );
        assert_eq!(model.counts(&unseen)?.iter().sum::<u32>(), 0);
        let mut p = vec![0.; names.len()];
        let matched = model.probabilities_into(&unseen, 100, &mut p)?;
        let ending = &unseen[5 - matched.depth..];
        assert_eq!(p, model.probabilities(ending, 100)?);
        let pick = model.top_k(ending, 100, 1)?[0];
        println!(
            "First choice: {} · {:.2}%",
            names[pick.class],
            100. * pick.probability
        );
        matched
    };
    println!(
        "Last {} clicks · {} training matches",
        fallback.depth, fallback.support
    );

    // ## 🧠 5 · Train one network
    // The network gets all five sections and the four counts. The recipe sets seed **42**. Validation log loss ↓ chooses the epoch. Save the winning model so we can try several blends without training again.

    lab::settings!(config);
    let neural_file = run.join("next/best.safetensors");
    let neural_hash = {
        let net = lab::timed("Fit + load best epoch", || fit(&config, run.join("next")))?;
        net.content_sha256().to_owned()
    };
    println!("Network content SHA-256: {neural_hash}");

    // ## 🎛️ 6 · Mix the probabilities
    // **Try it:** change `depth` (last 0–5 clicks), `strength` (positive integer) or `weight` (0–1) and rerun from here. At weight 0.25 each section gets **75% network + 25% history**. Depth 0 uses overall popularity.

    let depth = 5usize;
    let strength = 100u32;
    let weight = 0.25;
    assert!(depth <= 5);
    let methods = [("Network", 0.), ("History", 1.), ("Blend", weight)];
    let groups = ["All", "Stay", "Switch"];
    println!("Depth {depth} · strength {strength} · history weight {weight}");

    // **Stay** means click six repeats click five. **Switch** means it differs. We can only sort visitors this way after seeing the answer. Work on 512 visitors at a time. `blend_batch` changes a copy in place. Retain just three totals per group and method: visitors, correct guesses and loss.

    let totals = {
        let start = std::time::Instant::now();
        let net = Predictor::load(&neural_file, Backend::Cpu)?;
        assert_eq!(net.content_sha256(), neural_hash);
        let model = SuffixModel::load(&file, budget)?;
        let ids: [String; 17] = std::array::from_fn(|i| i.to_string());
        let mut totals = [[(0usize, 0usize, 0.0); 3]; 3];
        let mut answers = Vec::new();
        for batch in valid.chunks(512) {
            let inputs = batch
                .iter()
                .map(|&(clicks, counts, _)| {
                    let values = counts.map(|x| Some(f32::from(x)));
                    let sections = clicks.map(|i| Some(ids[i as usize].as_str()));
                    (values, sections)
                })
                .collect::<Vec<_>>();
            let rows = inputs
                .iter()
                .map(|(v, s)| Row::new(v, s))
                .collect::<Vec<_>>();
            let network = net.predict_mixed_batch(&rows)?;
            let histories = batch
                .iter()
                .map(|(path, _, _)| &path[5 - depth..])
                .collect::<Vec<_>>();
            for (m, (_, share)) in methods.iter().enumerate() {
                answers.clone_from(&network);
                model.blend_batch(&histories, strength, *share, &mut answers)?;
                for ((path, _, next), answer) in batch.iter().zip(&answers) {
                    let Prediction::Classification {
                        prediction,
                        probabilities,
                    } = answer
                    else {
                        unreachable!("expected section probabilities")
                    };
                    let group = if path[4] == *next { 1 } else { 2 };
                    for g in [0, group] {
                        let (n, hits, loss) = &mut totals[g][m];
                        *n += 1;
                        *hits += usize::from(*prediction == *next as usize);
                        *loss -= probabilities[*next as usize].ln();
                    }
                }
            }
        }
        println!("⏱ Compare all three methods · {:.1?}", start.elapsed());
        totals
    };
    assert_eq!(totals[0][0].0, valid.len());

    // ## 📊 7 · Who benefits?
    // **Log loss ↓** averages `−ln(probability of the actual section)`. A confident miss costs more than a close call. Compare the three methods within each group.

    let (losses, rates) = {
        let mut losses = Vec::new();
        let mut rates = Vec::new();
        let mut csv = csv::Writer::from_path(run.join("validation.csv"))?;
        csv.write_record([
            "group",
            "method",
            "visitors",
            "log_loss",
            "top_1_hits",
            "top_1_percent",
            "suffix_depth",
            "strength",
            "suffix_weight",
        ])?;
        for (g, group) in groups.iter().enumerate() {
            for (m, (method, share)) in methods.iter().enumerate() {
                let (n, hits, loss) = totals[g][m];
                let mean = loss / n as f64;
                let percent = 100. * hits as f64 / n as f64;
                let label = format!("{group} · {method}");
                losses.push((label.clone(), mean));
                rates.push((label, percent));
                csv.serialize((
                    group, method, n, mean, hits, percent, depth, strength, share,
                ))?;
                println!("{group:6} · {method:7} · {hits}/{n} correct · loss {mean:.5}");
            }
        }
        csv.flush()?;
        (losses, rates)
    };
    lab::bars(
        &run.join("loss.svg"),
        "Validation · mean log loss ↓",
        &losses,
        5,
    )?;

    // ## 🎯 8 · Did the first choice change?
    // At the defaults the suffix model alone has the lowest loss on stays and the highest on switches. The blend lowers loss versus the network in **both** groups. Does it also win on **top 1 ↑**, the percentage of first choices that are correct?

    lab::bars(
        &run.join("top-1.svg"),
        "Validation · top 1 accuracy (%) ↑",
        &rates,
        2,
    )?;

    // **The tradeoff:** The default blend gets **140 more stays** right but **75 fewer switches** than the network, for **65 extra hits** overall. On switches, moving probability to the right section can reduce loss even when that section still ranks second. If you have just one slot, the suffix model alone beats the blend by three hits overall.
    //
    // Open **`validation.csv`** to compare the nine results. Try depth 1: how much do the earlier clicks add when the visitor switches?
    Ok(())
}
