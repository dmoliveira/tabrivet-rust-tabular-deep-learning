//! What changes when the same visitor gets the mean of three independent
//! probability vectors? Keep the tree's original float32 rounding.
use super::{CLASSES, Fit, Outcome, Probabilities, QUERIES, SEEDS, Study, quality};
use crate::compare::{DigestWriter, class_session::section_pin};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::path::Path;

pub(in crate::compare) const MODELS: [&str; 3] = ["Solo", "Mean", "XGBoost"];
pub(in crate::compare) const GROUPS: [&str; 3] = ["All", "Stay", "Switch"];

#[derive(Default)]
pub(in crate::compare) struct Samples {
    networks: Vec<Vec<Probabilities>>,
    tree: Vec<Probabilities>,
}

#[derive(Default, Serialize)]
pub(in crate::compare) struct Outside {
    pub visitors: usize,
    pub classes: usize,
    pub correct: usize,
}

#[derive(Serialize)]
pub(in crate::compare) struct Example {
    pub row: usize,
    pub history: [u8; 5],
    pub actual: usize,
    // Seeds 42, 7, 123, their mean, then the seed-42 tree.
    pub top: [[usize; 3]; 5],
    pub probabilities: [Probabilities; 5],
}

#[derive(Serialize)]
pub(in crate::compare) struct Report {
    pub names: Vec<String>,
    pub scores: [Outcome; 3],
    pub outside: [Outside; 3],
    pub examples: Vec<Example>,
}

fn top(p: &Probabilities) -> [usize; 3] {
    let mut ids: [usize; CLASSES] = std::array::from_fn(|i| i);
    ids.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
    [ids[0], ids[1], ids[2]]
}

// Hash both complete pre-session CLI exports without materializing them.
struct Exports {
    full: csv::Writer<DigestWriter>,
    ranked: csv::Writer<DigestWriter>,
}

impl Exports {
    fn new() -> Result<Self> {
        let writer = || {
            csv::WriterBuilder::new()
                .has_headers(false)
                .from_writer(DigestWriter::default())
        };
        let (mut full, mut ranked) = (writer(), writer());
        full.write_record(
            std::iter::once("prediction".to_owned())
                .chain((0..CLASSES).map(|i| format!("probability_{i}"))),
        )?;
        ranked.write_record(
            (1..=3).flat_map(|i| [format!("class_rank_{i}"), format!("probability_rank_{i}")]),
        )?;
        Ok(Self { full, ranked })
    }

    fn push(&mut self, p: &Probabilities, order: [usize; 3]) -> Result<()> {
        self.full.serialize((order[0], p))?;
        self.ranked.serialize(order.map(|id| (id, p[id])))?;
        Ok(())
    }

    fn check(self, mode: &str) -> Result<()> {
        for (suffix, writer) in [("", self.full), ("-top", self.ranked)] {
            let hash = writer.into_inner().map_err(|e| e.into_error())?.finish();
            section_pin(&format!("{mode}{suffix}.csv"), &hash)?;
        }
        Ok(())
    }
}

impl Samples {
    pub(super) fn add(
        &mut self,
        fit: &Fit,
        network: Vec<Probabilities>,
        tree: Option<Vec<Probabilities>>,
    ) -> Result<()> {
        let tree = tree.context("missing tree stream")?;
        section_pin(&fit.seed.to_string(), &fit.network.sha256)?;
        ensure!(
            SEEDS.get(self.networks.len()) == Some(&fit.seed)
                && quality::hash(&network)
                    == fit
                        .sweep
                        .first()
                        .context("missing solo scores")?
                        .probabilities_sha256
                && quality::hash(&tree)
                    == fit
                        .tree_quality
                        .as_ref()
                        .context("missing tree scores")?
                        .probabilities_sha256,
            "changed seed or probability stream"
        );
        if self.networks.is_empty() {
            self.tree = tree;
        } else {
            ensure!(
                self.tree == tree,
                "use distinct tree results for this archive"
            );
        }
        self.networks.push(network);
        Ok(())
    }

    pub(in crate::compare) fn finish(self, study: &Study) -> Result<Report> {
        section_pin("validation.csv", &study.inputs_sha256[2])?;
        let visitors = quality::visitors("validation.csv", QUERIES)?;
        let [a, b, c] = self.networks.as_slice() else {
            anyhow::bail!("expected three classifiers")
        };
        let tree = &self.tree;
        let mean: Vec<Probabilities> = (0..QUERIES)
            .map(|i| std::array::from_fn(|j| (a[i][j] + b[i][j] + c[i][j]) / 3.))
            .collect();
        let scores = [
            quality::score(&visitors, a, None, 1e-12)?,
            quality::score(&visitors, &mean, Some(a), 1e-12)?,
            quality::score(&visitors, tree, Some(a), 1e-5)?,
        ];
        scores[0].check(&study.fits[0].sweep[0])?;
        scores[2].check(
            study.fits[0]
                .tree_quality
                .as_ref()
                .context("missing tree")?,
        )?;
        let mut solo = Exports::new()?;
        let mut average = Exports::new()?;
        let mut outside: [Outside; 3] = Default::default();
        let mut examples = Vec::new();
        let mut seen = [false; 6];
        for (i, v) in visitors.iter().enumerate() {
            let p = [&a[i], &b[i], &c[i], &mean[i], &tree[i]];
            let ranks = p.map(top);
            solo.push(p[0], ranks[0])?;
            average.push(p[3], ranks[3])?;
            let missing = ranks[3].map(|id| ranks[..3].iter().all(|list| !list.contains(&id)));
            let n = missing.iter().filter(|&&x| x).count();
            let correct = ranks[3]
                .iter()
                .zip(missing)
                .any(|(&id, new)| new && id == v.truth);
            if n > 0 {
                for g in [0, if v.stays() { 1 } else { 2 }] {
                    outside[g].visitors += 1;
                    outside[g].classes += n;
                    outside[g].correct += usize::from(correct);
                }
            }
            let [base, _, _, avg, xgb] = ranks.map(|list| list.contains(&v.truth));
            // First outside suggestion, first correct one, then each
            // method's first fix and loss. Keep shared examples just once.
            let events = [
                n > 0,
                correct,
                avg && !base,
                base && !avg,
                xgb && !base,
                base && !xgb,
            ];
            if events.iter().zip(seen).any(|(&event, old)| event && !old) {
                examples.push(Example {
                    row: i + 1,
                    history: v.history,
                    actual: v.truth,
                    top: ranks,
                    probabilities: p.map(|p| *p),
                });
                for (old, event) in seen.iter_mut().zip(events) {
                    *old |= event;
                }
            }
        }
        solo.check("solo")?;
        average.check("mean")?;
        ensure!(seen.into_iter().all(|x| x), "incomplete teaching examples");
        Ok(Report {
            names: quality::names()?,
            scores,
            outside,
            examples,
        })
    }
}

pub(in crate::compare) fn replay(dir: &Path) -> Result<Report> {
    let study = super::load(dir, true)?;
    let mut samples = Samples::default();
    super::predictions(dir, &study, |fit, network, tree| {
        samples.add(fit, network, tree)
    })?;
    samples.finish(&study)
}

impl Report {
    pub(in crate::compare) fn print(&self) {
        for (name, outcome) in MODELS.into_iter().zip(&self.scores) {
            for (group, m) in GROUPS.into_iter().zip(outcome.groups) {
                println!(
                    "MSNBC validation · {group} · {name} · {} visitors · hits ↑ {}/{} · fixes ↑ {}/{} · losses ↓ {}/{} (top 1/3) · log loss ↓ {:.6} · Brier ↓ {:.6}",
                    m.rows,
                    m.hits[0],
                    m.hits[1],
                    m.helped[0],
                    m.helped[1],
                    m.hurt[0],
                    m.hurt[1],
                    m.log_loss,
                    m.brier
                );
            }
        }
        let o = &self.outside[0];
        println!(
            "Absent from every member top three: {} visitors · {} suggestions · {} correct",
            o.visitors, o.classes, o.correct
        );
    }
}
