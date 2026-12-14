//! Unordered site-area visits: rank the one hidden area ahead of unobserved ones.
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};
use tabrivet::{
    Config, RankingReport, RecommendationReport,
    features::{Associations, Tfidf},
    matrix::{CsrBuilder, CsrMatrix, DenseMatrix},
    ranking::{report_recommendations, sample_unseen},
};

const N: usize = 294;
const BUDGET: usize = 4 << 20;
const FEATURES: [&str; 8] = [
    "log_visitors",
    "seen_count",
    "text",
    "cosine",
    "mean_confidence",
    "max_confidence",
    "log_lift",
    "log_shared",
];

struct Visits {
    keys: Vec<String>,
    seen: CsrMatrix,
    hidden: Vec<usize>,
}

impl Visits {
    fn load(dir: &Path, split: &str, used: &mut HashSet<String>) -> Result<Self> {
        let mut file = csv::Reader::from_path(dir.join(format!("{split}.csv")))?;
        let mut keys = Vec::new();
        let mut rows = CsrBuilder::new(N, BUDGET)?;
        let mut hidden = Vec::new();
        let expected = if split == "reference" { 2 } else { 3 };
        ensure!(file.headers()?.len() == expected, "wrong visit table");
        let mut row = csv::StringRecord::new();
        while file.read_record(&mut row)? {
            let key = row[0].to_owned();
            ensure!(
                used.insert(key.clone()) && keys.last().is_none_or(|prev| prev < &key),
                "visitor repeated across splits or out of order: {key}"
            );
            let target = row.get(2).map(str::parse::<usize>).transpose()?;
            if let Some(id) = target {
                ensure!(id < N, "invalid target");
                hidden.push(id);
            }
            // ANCHOR: append
            ensure!(!row[1].trim().is_empty(), "missing visible history");
            rows.try_push_row(row[1].split_ascii_whitespace().map(|s| {
                let area = s.parse()?;
                ensure!(Some(area) != target, "target in visible history");
                Ok((area, 1.))
            }))?;
            // ANCHOR_END: append
            keys.push(key);
        }
        Ok(Self {
            keys,
            seen: rows.finish()?,
            hidden,
        })
    }

    fn labels(&self) -> Result<CsrMatrix> {
        CsrMatrix::from_sorted_rows(N, self.hidden.iter().map(|&col| [(col, 1.)]))
    }
}

struct Reference {
    pairs: Associations,
    cosines: DenseMatrix,
    votes: Option<CsrMatrix>,
    words: CsrMatrix,
    inverted: CsrMatrix,
}

impl Reference {
    fn fit(dir: &Path, history: &CsrMatrix, peer_votes: bool) -> Result<Self> {
        let mut names = Vec::new();
        for record in csv::Reader::from_path(dir.join("areas.csv"))?.deserialize() {
            let (id, _, title, path): (usize, u16, String, String) = record?;
            ensure!(id == names.len(), "area IDs must follow catalog order");
            names.push(format!("{title} {path}"));
        }
        ensure!(names.len() == N, "unexpected catalog size");
        let words = Tfidf::fit(&names, 4096)?.transform(&names)?;
        Ok(Self {
            pairs: Associations::fit(history, BUDGET)?,
            cosines: history.presence_cosines(BUDGET)?,
            votes: peer_votes
                .then(|| history.peer_votes(N - 1, BUDGET))
                .transpose()?,
            inverted: words.transpose()?,
            words,
        })
    }

    // ANCHOR: features
    fn features(&self, seen: &CsrMatrix, row: usize, area: usize, text: f32) -> Result<[f32; 8]> {
        let x = self.pairs.summarize(seen, row, area)?;
        Ok([
            (x.candidate_count as f32).ln_1p(),
            x.seen_count as f32,
            text,
            x.cosine_sum,
            x.mean_confidence as f32,
            x.max_confidence as f32,
            x.max_lift.ln_1p() as f32,
            (x.max_shared as f32).ln_1p(),
        ])
    }
    // ANCHOR_END: features

    fn write(&self, out: &Path, split: &str, visits: &Visits) -> Result<CsrMatrix> {
        let mut profiles = visits.seen.mul_sparse(&self.words, BUDGET)?;
        profiles.normalize_rows();
        let mut file = csv::Writer::from_path(out.join(format!("{split}.csv")))?;
        if self.votes.is_some() {
            file.serialize((["visitor", "area"], FEATURES, "peer_vote", "visited"))?;
        } else {
            file.serialize((["visitor", "area"], FEATURES, "visited"))?;
        }
        let mut text = [0.; N];
        let mut votes = [0.; N];
        let mut blocked = Vec::new();
        let mut rows = 0;
        for (i, visitor) in visits.keys.iter().enumerate() {
            let seen = visits.seen.row(i)?;
            let target = visits.hidden[i];
            profiles.mul_sparse_row(i, &self.inverted, &mut text)?;
            if let Some(graph) = &self.votes {
                visits.seen.mul_sparse_row(i, graph, &mut votes)?;
            }
            let mut write = |area: usize| -> Result<()> {
                let values = self.features(&visits.seen, i, area, text[area])?;
                let label = u8::from(area == target);
                if self.votes.is_some() {
                    let mean = votes[area] / seen.len() as f32;
                    file.serialize((visitor, area, values, mean, label))?;
                } else {
                    file.serialize((visitor, area, values, label))?;
                }
                rows += 1;
                Ok(())
            };
            // ANCHOR: sample
            if split == "train" {
                blocked.clear();
                blocked.extend(seen.iter().map(|e| e.0 as usize));
                blocked.insert(blocked.partition_point(|&id| id < target), target);
                let key = format!("negatives:{visitor}");
                let mut ids = sample_unseen(N, &blocked, 31, key)?;
                ids.insert(ids.partition_point(|&id| id < target), target);
                for area in ids {
                    write(area)?;
                }
            } else {
                // Score every unseen area, including the hidden one.
                let mut visible = seen.iter().map(|e| e.0 as usize).peekable();
                for area in 0..N {
                    if visible.next_if_eq(&area).is_none() {
                        write(area)?;
                    }
                }
            }
            // ANCHOR_END: sample
        }
        file.flush()?;
        println!(
            "  {split}: {} visitors · {rows} candidate rows",
            visits.keys.len()
        );
        Ok(profiles)
    }

    fn evaluate(&self, visits: Visits, profiles: CsrMatrix) -> Result<Evaluation> {
        let seen = &visits.seen;
        let labels = visits.labels()?;
        let mut reports = BTreeMap::new();
        let mut add = |name, hits: &CsrMatrix| -> Result<()> {
            let report = report_recommendations(
                &labels,
                hits.ranked_columns(),
                RankingReport::DEFAULT_CUTOFFS,
            )?;
            reports.insert(name, report);
            Ok(())
        };
        // ANCHOR: discover
        let text = profiles.mul_sparse_top_k_excluding(&self.inverted, seen, 10, BUDGET)?;
        let cosine = seen.mul_dense_top_k_excluding(&self.cosines, seen, 10, BUDGET)?;
        let hybrid = CsrMatrix::fuse_ranks(&[(&text, 1.), (&cosine, 1.)], 10, 60, BUDGET)?;
        // ANCHOR_END: discover
        add("text", &text)?;
        add("cosine", &cosine)?;
        add("hybrid", &hybrid)?;
        if let Some(graph) = &self.votes {
            let votes = seen.mul_sparse_top_k_excluding(graph, seen, 10, BUDGET)?;
            add("peer_vote", &votes)?;
        }
        let mut counts = Vec::with_capacity(N);
        let mut confidence = Vec::with_capacity(N * N);
        for from in 0..N {
            counts.push(self.pairs.count(from)? as f32);
            for to in 0..N {
                confidence.push(if from == to {
                    0.
                } else {
                    self.pairs.rule(from, to)?.confidence.unwrap_or(0.) as f32
                });
            }
        }
        let ones =
            CsrMatrix::from_sorted_rows(1, std::iter::repeat_n([(0, 1.)], visits.keys.len()))?;
        for (name, queries, weights) in [
            ("popularity", &ones, counts),
            ("confidence", seen, confidence),
        ] {
            let matrix = DenseMatrix::from_flat(N, weights)?;
            add(
                name,
                &queries.mul_dense_top_k_excluding(&matrix, seen, 10, BUDGET)?,
            )?;
        }
        Ok(Evaluation { visits, reports })
    }
}

pub struct Evaluation {
    visits: Visits,
    reports: BTreeMap<&'static str, RecommendationReport>,
}

impl Evaluation {
    /// Check the actual exported top ten against all full-catalog metrics.
    pub fn compare(mut self, run: &Path, network: &RankingReport) -> Result<()> {
        let mut csv = csv::Reader::from_path(run.join("ranked.csv"))?;
        let mut rows = csv.deserialize::<(String, usize, u32, f64)>();
        let mut lists = Vec::new();
        for (i, key) in self.visits.keys.iter().enumerate() {
            let mut list = Vec::with_capacity(10);
            for rank in 1..=10 {
                let (id, position, area, _) = rows.next().context("missing recommendation")??;
                ensure!(&id == key && position == rank, "misaligned recommendation");
                ensure!(
                    self.visits.seen.get(i, area as usize)? == 0.,
                    "recommended visible area"
                );
                list.push(area);
            }
            lists.push(list);
        }
        ensure!(rows.next().is_none(), "extra recommendations");
        let report = report_recommendations(
            &self.visits.labels()?,
            lists,
            RankingReport::DEFAULT_CUTOFFS,
        )?;
        ensure!(
            report.ranking.at_k == network.at_k,
            "export differs from full ranking"
        );
        self.reports.insert("ranknet", report);
        for (name, report) in &self.reports {
            let ten = report.ranking.at_k.last().unwrap();
            let exposure = report.exposure.last().unwrap();
            println!(
                "  {name:10} NDCG@10 ↑ {:.4} · hit@10 ↑ {:5.2}% · areas shown {}/{}",
                ten.ndcg,
                ten.hit_rate * 100.,
                exposure.distinct_items,
                N
            );
        }
        fs::write(
            run.join("comparison.json"),
            serde_json::to_vec_pretty(&self.reports)?,
        )?;
        Ok(())
    }
}

pub fn prepare(source: &Path, out: &Path, test: bool, peer_votes: bool) -> Result<Evaluation> {
    fs::create_dir(out)?;
    let mut used = HashSet::new();
    let reference = {
        let history = Visits::load(source, "reference", &mut used)?.seen;
        Reference::fit(source, &history, peer_votes)?
    };
    println!(
        "  {} reference visitors · {} bytes of pair counts",
        reference.pairs.rows(),
        reference.pairs.storage_bytes()
    );
    if let Some(graph) = &reference.votes {
        let summary = graph.summary();
        println!(
            "  {} directed peer links · {} bytes in CSR",
            summary.nonzero, summary.sparse_bytes
        );
    }
    let selected = if test { "test" } else { "validation" };
    let mut evaluation = None;
    for split in ["train", "validation", "test"] {
        if split == "test" && !test {
            break;
        }
        let visits = Visits::load(source, split, &mut used)?;
        let profiles = reference.write(out, split, &visits)?;
        if split == selected {
            evaluation = Some(reference.evaluate(visits, profiles)?);
        }
    }
    let recipe = if peer_votes {
        "votes.yaml"
    } else {
        "ranking.yaml"
    };
    fs::copy(source.join(recipe), out.join(recipe))?;
    let mut study = Config::load(&out.join(recipe))?;
    if peer_votes {
        // Control for the new input's position in the randomly initialized network.
        let mut control = study.clone();
        let last = control.schema.features.last_mut().context("no inputs")?;
        ensure!(last == "peer_vote", "expected peer_vote in the final slot");
        *last = "mean_confidence".into();
        control.write_new(&out.join("position-control.yaml"))?;
    }
    study.schema.features = FEATURES.map(String::from).to_vec();
    if peer_votes {
        study.schema.features.push("peer_vote".into());
    }
    study.write_new(&out.join("study.yaml"))?;
    evaluation.context("missing evaluation split")
}
