//! Keep the complete grades and the score-tie blocks through rank ten,
//! including every candidate tied at the boundary. Both orderings can
//! then be replayed without shipping millions of tail scores.
use super::{Case, Dataset, Export, Fit, Input, Method, Plan, Study, TRACE, atlas, digest, splits};
use crate::install::sha256;
use anyhow::{Context, Result, ensure};
use flate2::{Compression, bufread::GzDecoder, write::GzEncoder};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::compare) struct Score {
    pub ndcg: f64,
    pub mrr: f64,
    pub hit_rate: f64,
}

impl Score {
    pub(in crate::compare) fn mean(values: impl Iterator<Item = Self>) -> Self {
        let mut sum = Self::default();
        let mut n = 0.;
        for s in values {
            sum.ndcg += s.ndcg;
            sum.mrr += s.mrr;
            sum.hit_rate += s.hit_rate;
            n += 1.;
        }
        Self {
            ndcg: sum.ndcg / n,
            mrr: sum.mrr / n,
            hit_rate: sum.hit_rate / n,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Labels {
    dataset: Dataset,
    split: String,
    grades: Vec<Vec<u8>>,
}

impl Labels {
    pub(super) fn read(dataset: Dataset, split: &str, path: &Path) -> Result<Self> {
        let (key, target) = match dataset {
            Dataset::Retail => ("query", "bought"),
            Dataset::Msweb => ("visitor", "visited"),
            Dataset::Restaurants => ("diner", "rating"),
        };
        let mut csv = csv::Reader::from_path(path)?;
        let header = csv.headers()?;
        let column = |name| {
            header
                .iter()
                .position(|s| s == name)
                .context("missing column")
        };
        let (key, target) = (column(key)?, column(target)?);
        let mut previous = String::new();
        let mut grades = Vec::<Vec<u8>>::new();
        let mut row = csv::StringRecord::new();
        while csv.read_record(&mut row)? {
            let group = row[key].trim();
            if group != previous {
                ensure!(group > previous.as_str(), "unsorted queries");
                group.clone_into(&mut previous);
                grades.push(Vec::new());
            }
            grades
                .last_mut()
                .context("empty query ID")?
                .push(row[target].parse()?);
        }
        let result = Self {
            dataset,
            split: split.to_owned(),
            grades,
        };
        result.check()?;
        Ok(result)
    }

    fn check(&self) -> Result<()> {
        let mut eligible = 0;
        let mut rows = 0;
        let train = self.split == "train";
        for y in &self.grades {
            let shape = match self.dataset {
                Dataset::Retail => y.len() == 128,
                Dataset::Msweb => {
                    (if train {
                        y.len() == 32
                    } else {
                        (1..=294).contains(&y.len())
                    }) && y.iter().filter(|&&g| g > 0).count() == 1
                }
                Dataset::Restaurants => (1..=130).contains(&y.len()),
            };
            let max = if self.dataset == Dataset::Restaurants {
                2
            } else {
                1
            };
            ensure!(
                shape && y.iter().all(|&g| g <= max) && (!train || y.iter().any(|&g| g != y[0])),
                "invalid query in {:?} {}",
                self.dataset,
                self.split
            );
            eligible += usize::from(y.iter().any(|&g| g > 0));
            rows += y.len();
        }
        ensure!(
            (rows, self.grades.len(), eligible) == self.dataset.counts(&self.split)?,
            "wrong query denominators for {:?} {}",
            self.dataset,
            self.split
        );
        Ok(())
    }

    pub(super) fn labels(&self) -> Vec<f32> {
        self.grades
            .iter()
            .flatten()
            .copied()
            .map(f32::from)
            .collect()
    }

    pub(super) fn sizes(&self) -> Vec<u8> {
        self.grades
            .iter()
            .flat_map(|y| (y.len() as u32).to_le_bytes())
            .collect()
    }

    fn match_input(&self, input: &Input) -> Result<()> {
        self.check()?;
        let labels: Vec<_> = self
            .labels()
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        ensure!(
            sha256(&labels[..])? == input.labels_sha256
                && sha256(&self.sizes()[..])? == input.groups_sha256,
            "changed group boundaries or grades"
        );
        Ok(())
    }
}

type Order = Vec<Vec<u16>>;

fn order(x: &[f32]) -> Result<Order> {
    ensure!(x.iter().all(|v| v.is_finite()), "non-finite prediction");
    let mut indices: Vec<_> = (0..u16::try_from(x.len())?).collect();
    indices.sort_by(|&a, &b| x[b as usize].partial_cmp(&x[a as usize]).unwrap());
    let mut n = 0;
    let mut blocks = Vec::new();
    for tied in indices.chunk_by(|&a, &b| x[a as usize] == x[b as usize]) {
        blocks.push(tied.to_vec());
        n += tied.len();
        if n >= 10 {
            break;
        }
    }
    Ok(blocks)
}

fn dcg(grades: impl Iterator<Item = u8>) -> f64 {
    grades
        .take(10)
        .enumerate()
        .map(|(i, g)| f64::from((1u32 << g) - 1) / ((i + 2) as f64).log2())
        .sum()
}

fn quality(y: &[u8], ideal: f64, rows: impl Iterator<Item = u16>) -> Score {
    let mut first = 0;
    let gain = dcg(rows.enumerate().map(|(i, j)| {
        let g = y[j as usize];
        if g > 0 && first == 0 {
            first = i + 1;
        }
        g
    }));
    Score {
        ndcg: (gain / ideal).min(1.),
        mrr: if first > 0 { 1. / first as f64 } else { 0. },
        hit_rate: f64::from(first > 0),
    }
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Lists {
    case: Case,
    split: String,
    csv_sha256: String,
    orders: Vec<Order>,
    // All validation scores used by the seed-42 serving benchmark.
    prefix: Vec<f32>,
}

struct Metrics {
    stable: Score,
    reversed: Score,
    ndcg: Vec<f64>,
    reply: Vec<f64>,
    examples: Vec<Ranking>,
}

// Keep a short, unfiltered validation prefix for the manual. This includes
// zero-gain queries and every member of a tie crossing position ten.
const EXAMPLES: usize = 28;

#[derive(Serialize)]
pub(in crate::compare) struct Ranking {
    method: Method,
    pub blocks: Order,
    ndcg: Option<[f64; 2]>,
}

pub(in crate::compare) struct Query {
    pub grades: Vec<u8>,
    pub rankings: Vec<Ranking>,
}

impl Lists {
    fn from_csv(path: &Path, case: Case, labels: &Labels) -> Result<Self> {
        let mut csv = csv::Reader::from_path(path)?;
        ensure!(csv.headers()?.iter().eq(["score"]));
        let mut row = csv::StringRecord::new();
        let mut scores = Vec::new();
        let mut prefix = Vec::new();
        let mut orders = Vec::new();
        for (i, y) in labels.grades.iter().enumerate() {
            scores.clear();
            for _ in y {
                ensure!(csv.read_record(&mut row)?, "short score export");
                let value = row[0].parse::<f64>()?;
                ensure!(value == f64::from(value as f32), "expected a float32 score");
                scores.push(value as f32);
            }
            if case.seed == 42 && labels.split == "validation" && i < 128 {
                prefix.extend_from_slice(&scores);
            }
            orders.push(order(&scores)?);
        }
        ensure!(!csv.read_record(&mut row)?, "extra score rows");
        Ok(Self {
            case,
            split: labels.split.clone(),
            csv_sha256: digest(path)?,
            orders,
            prefix,
        })
    }

    fn score(&self, labels: &Labels) -> Result<Metrics> {
        ensure!(self.orders.len() == labels.grades.len());
        let mut stable = Vec::new();
        let mut reversed = Vec::new();
        let mut reply = Vec::new();
        let mut examples = Vec::new();
        let mut prefix = self.prefix.as_slice();
        for (i, (blocks, y)) in self.orders.iter().zip(&labels.grades).enumerate() {
            let mut seen = [false; 294];
            let mut n = 0;
            for block in blocks {
                ensure!(
                    n < 10 && !block.is_empty() && block.windows(2).all(|w| w[0] < w[1]),
                    "invalid tie block"
                );
                for &j in block {
                    let j = j as usize;
                    ensure!(j < y.len() && !seen[j], "invalid row in top ten");
                    seen[j] = true;
                    n += 1;
                }
            }
            ensure!(n >= 10.min(y.len()), "incomplete top ten");
            let forward = blocks.iter().flatten().copied();
            if self.case.seed == 42 && labels.split == "validation" && i < 128 {
                let (x, rest) = prefix.split_at_checked(y.len()).context("short prefix")?;
                ensure!(&order(x)? == blocks, "validation prefix order changed");
                reply.extend(x.iter().copied().map(f64::from));
                reply.extend(forward.clone().take(10).map(f64::from));
                prefix = rest;
            }
            let mut sorted = y.clone();
            sorted.sort_unstable_by(|a, b| b.cmp(a));
            let ideal = dcg(sorted.into_iter());
            let ndcg = (ideal > 0.).then(|| {
                let a = quality(y, ideal, forward);
                let b = quality(
                    y,
                    ideal,
                    blocks.iter().flat_map(|b| b.iter().rev().copied()),
                );
                stable.push(a);
                reversed.push(b);
                [a.ndcg, b.ndcg]
            });
            if self.case.seed == 42 && labels.split == "validation" && i < EXAMPLES {
                examples.push(Ranking {
                    method: self.case.method,
                    blocks: blocks.clone(),
                    ndcg,
                });
            }
        }
        ensure!(prefix.is_empty() && !stable.is_empty());
        Ok(Metrics {
            stable: Score::mean(stable.iter().copied()),
            reversed: Score::mean(reversed.into_iter()),
            ndcg: stable.into_iter().map(|s| s.ndcg).collect(),
            reply,
            examples,
        })
    }
}

pub(super) struct Writer(GzEncoder<BufWriter<fs::File>>);

impl Writer {
    pub(super) fn new(file: &Path) -> Result<Self> {
        Ok(Self(GzEncoder::new(
            BufWriter::new(fs::File::create_new(file)?),
            Compression::fast(),
        )))
    }
    pub(super) fn line(&mut self, value: &impl Serialize) -> Result<String> {
        let bytes = serde_json::to_vec(value)?;
        self.0.write_all(&bytes)?;
        self.0.write_all(b"\n")?;
        sha256(&bytes[..])
    }
    pub(super) fn finish(self, path: &Path) -> Result<String> {
        self.0.finish()?.flush()?;
        digest(path)
    }
    pub(super) fn export(
        &mut self,
        path: &Path,
        fit: &mut Fit,
        labels: &Labels,
        process: atlas::Timing,
    ) -> Result<()> {
        let lists = Lists::from_csv(path, fit.case, labels)?;
        let m = lists.score(labels)?;
        let record_sha256 = self.line(&lists)?;
        let entry = Export {
            process,
            csv_sha256: lists.csv_sha256,
            csv_bytes: path.metadata()?.len(),
            stable: m.stable,
            reversed: m.reversed,
            record_sha256,
        };
        ensure!(fit.exports.insert(labels.split.clone(), entry).is_none());
        Ok(())
    }
}

pub(super) struct Reader(BufReader<GzDecoder<BufReader<fs::File>>>);

impl Reader {
    pub(super) fn open(path: &Path, hash: &str) -> Result<Self> {
        ensure!(digest(path)? == hash, "changed {}", path.display());
        Ok(Self(BufReader::new(GzDecoder::new(BufReader::new(
            fs::File::open(path)?,
        )))))
    }
    fn record(&mut self, hash: Option<&str>) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        (&mut self.0).take(12 << 20).read_until(b'\n', &mut bytes)?;
        ensure!(
            bytes.pop() == Some(b'\n'),
            "truncated or oversized archive record"
        );
        if let Some(hash) = hash {
            ensure!(sha256(&bytes[..])? == hash, "changed ordered lists");
        }
        Ok(bytes)
    }
    pub(super) fn next<T: DeserializeOwned>(&mut self, hash: Option<&str>) -> Result<T> {
        Ok(serde_json::from_slice(&self.record(hash)?)?)
    }
    pub(super) fn finish(mut self) -> Result<()> {
        ensure!(
            self.0.fill_buf()?.is_empty()
                && self.0.into_inner().into_inner().fill_buf()?.is_empty(),
            "extra records or trailing data"
        );
        Ok(())
    }
}

/// A smaller serving experiment can reuse the original query boundaries
/// and all candidate scores without fitting or decoding the test split.
pub(in crate::compare) struct UniformPrefix {
    pub dataset: Dataset,
    pub content_sha256: String,
    pub validation_sha256: String,
    pub prefix_sha256: String,
    pub queries: Vec<Vec<f32>>,
}

pub(in crate::compare) fn uniform_prefixes() -> Result<Vec<UniformPrefix>> {
    let root = Path::new(super::RESULTS);
    let manifest = root.join(super::FILE);
    ensure!(
        digest(&manifest)? == super::AUDITED,
        "changed ranking archive"
    );
    let study: Study = super::document(&manifest)?;
    // Reader::open checks the entire compressed file against that manifest.
    let mut stream = Reader::open(&root.join(TRACE), &study.trace_sha256)?;
    let mut result = Vec::new();
    for ex in study.experiments {
        let labels: Labels = stream.next(None)?;
        ensure!(labels.dataset == ex.dataset && labels.split == "validation");
        for f in &ex.fits {
            let hash = Some(f.exports["validation"].record_sha256.as_str());
            if f.case.method != Method::Uniform || f.case.seed != 42 {
                stream.record(hash)?;
                continue;
            }
            let lists: Lists = stream.next(hash)?;
            ensure!(lists.case == f.case && lists.split == "validation");
            let mut scores = lists.prefix.as_slice();
            let mut queries = Vec::new();
            for y in labels.grades.iter().take(128) {
                let (x, rest) = scores.split_at_checked(y.len()).context("short prefix")?;
                ensure!(!x.is_empty() && x.iter().all(|s| s.is_finite()));
                queries.push(x.to_vec());
                scores = rest;
            }
            ensure!(scores.is_empty(), "unexpected prefix scores");
            result.push(UniformPrefix {
                dataset: ex.dataset,
                content_sha256: f.content_sha256.clone().context("missing native model")?,
                validation_sha256: ex.inputs["validation"].csv_sha256.clone(),
                prefix_sha256: ex.prefix_sha256.clone(),
                queries,
            });
        }
    }
    ensure!(result.iter().map(|p| p.dataset).eq(super::DATASETS));
    Ok(result)
}

#[derive(Default)]
pub(super) struct Scores {
    pub test: BTreeMap<String, Vec<f64>>,
    pub replies: BTreeMap<String, Vec<f64>>,
    pub queries: Vec<Query>,
}

pub(super) fn verify(root: &Path, study: &Study, local: bool) -> Result<Vec<Scores>> {
    let mut stream = Reader::open(&root.join(TRACE), &study.trace_sha256)?;
    let mut result: Vec<_> = study
        .experiments
        .iter()
        .map(|_| Scores::default())
        .collect();
    for split in splits(study.include_test).skip(1) {
        for (ex, scores) in study.experiments.iter().zip(&mut result) {
            let labels: Labels = stream.next(None)?;
            ensure!(labels.dataset == ex.dataset && labels.split == split);
            labels.match_input(&ex.inputs[split])?;
            if split == "validation" {
                scores.queries = labels
                    .grades
                    .iter()
                    .take(EXAMPLES)
                    .map(|grades| Query {
                        grades: grades.clone(),
                        rankings: vec![],
                    })
                    .collect();
            }
            for f in &ex.fits {
                let e = &f.exports[split];
                let lists: Lists = stream.next(Some(&e.record_sha256))?;
                ensure!(
                    lists.case == f.case
                        && lists.split == split
                        && lists.csv_sha256 == e.csv_sha256
                );
                if local {
                    let path = f.case.folder(root).join(format!("{split}.csv"));
                    ensure!(
                        path.metadata()?.len() == e.csv_bytes
                            && Lists::from_csv(&path, f.case, &labels)? == lists,
                        "ordered lists differ from {}",
                        path.display()
                    );
                }
                let m = lists.score(&labels)?;
                ensure!(
                    m.stable == e.stable && m.reversed == e.reversed,
                    "changed query metrics for {:?}",
                    f.case
                );
                if split == "test" {
                    scores.test.insert(f.case.name(), m.ndcg);
                } else if f.case.seed == 42 {
                    scores.replies.insert(f.case.name(), m.reply);
                    ensure!(m.examples.len() == scores.queries.len());
                    for (query, ranking) in scores.queries.iter_mut().zip(m.examples) {
                        query.rankings.push(ranking);
                    }
                }
            }
        }
    }
    stream.finish()?;
    Ok(result)
}

#[cfg(test)]
#[test]
fn reversing_only_ties_can_move_an_unseen_positive_at_the_cutoff() -> Result<()> {
    let mut scores = [2.; 12];
    scores[9..].copy_from_slice(&[-0., 0., -0.]);
    let blocks = order(&scores)?;
    let mut y = vec![0; 12];
    y[11] = 2;
    let case = Case {
        dataset: Dataset::Restaurants,
        method: super::Method::Uniform,
        seed: 7,
    };
    let labels = Labels {
        dataset: case.dataset,
        split: "test".into(),
        grades: vec![y, vec![0; 12], vec![1; 2]],
    };
    let mut lists = Lists {
        case,
        split: "test".into(),
        csv_sha256: String::new(),
        prefix: vec![],
        orders: vec![blocks.clone(), blocks, vec![vec![0, 1]]],
    };
    let m = lists.score(&labels)?;
    assert_eq!(m.ndcg, [0., 1.]);
    assert_eq!(m.stable.hit_rate, 0.5);
    assert_eq!(m.reversed.hit_rate, 1.);
    assert_eq!(m.reversed.mrr, 0.55);
    assert!((m.reversed.ndcg - (1. + 11f64.log2().recip()) / 2.).abs() < 1e-14);
    lists.orders[0][1][0] = 8;
    assert!(lists.score(&labels).is_err());
    Ok(())
}
