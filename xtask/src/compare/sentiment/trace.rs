//! No review text, vocabulary or source IDs. Splits in NAMES order; rows
//! in source order. Forecast blocks follow encoding, model and seed order.
use super::{ENCODINGS, LABELS, Study};
use crate::{
    compare::{digest, text::stats},
    install::sha256,
};
use anyhow::{Context, Result, ensure};
use flate2::bufread::GzDecoder;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{BufRead, BufReader, Read},
    path::Path,
};

type Predictions = Vec<[f32; 2]>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Split {
    labels: Vec<u8>,
    groups: Vec<u16>,
    forecasts: Vec<Predictions>,
}

pub(super) fn read(path: &Path) -> Result<Vec<Split>> {
    let mut gz = GzDecoder::new(BufReader::new(File::open(path)?));
    let mut bytes = vec![];
    gz.by_ref().take(2 << 20).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() < 2 << 20 && gz.into_inner().fill_buf()?.is_empty(),
        "oversized or trailing sentiment trace"
    );
    Ok(serde_json::from_slice(&bytes)?)
}

fn as_bags(mut v: Value) -> Value {
    let m = v.as_object_mut().expect("score object");
    for (old, new) in [("stories", "bags"), ("story_log_loss", "bag_log_loss")] {
        let value = m.remove(old).expect("grouped metric");
        m.insert(new.into(), value);
    }
    v
}

fn mean(scores: &[Value]) -> Value {
    let mut result = json!({});
    for key in ["log_loss", "bag_log_loss", "accuracy", "macro_f1"] {
        let sum: f64 = scores.iter().map(|row| row[key].as_f64().unwrap()).sum();
        result[key] = json!(sum / scores.len() as f64);
    }
    result
}

impl Split {
    pub fn capture(root: &Path, name: &str, s: &Study) -> Result<Self> {
        let data = root.join("words");
        let labels = fs::read(data.join(format!("{name}.labels")))?;
        let raw = fs::read(data.join(format!("{name}.groups")))?;
        ensure!(raw.len() == 2 * labels.len());
        let groups = raw
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        let mut forecasts = vec![];
        if name != "train" {
            for enc in ENCODINGS {
                for f in &s.fits[enc] {
                    let path = f.folder(&root.join(enc)).join(format!("{name}.csv"));
                    ensure!(digest(&path)? == f.exports[name].csv_sha256);
                    let mut reader = csv::Reader::from_path(path)?;
                    ensure!(reader.headers()?.iter().eq(LABELS));
                    forecasts.push(reader.deserialize().collect::<csv::Result<_>>()?);
                }
            }
        }
        let data = Self {
            labels,
            groups,
            forecasts,
        };
        data.check(s, name)?;
        Ok(data)
    }

    pub fn check(&self, s: &Study, name: &str) -> Result<()> {
        let input = &s.inputs[name];
        let raw: Vec<_> = self.groups.iter().flat_map(|g| g.to_le_bytes()).collect();
        ensure!(
            self.labels.len() == input.rows
                && self.groups.len() == input.rows
                && sha256(self.labels.as_slice())? == input.labels_sha256
                && sha256(raw.as_slice())? == input.groups_sha256,
            "changed labels or bags: {name}"
        );
        let counts = stats::baseline(&self.labels, &self.groups, [613, 614])?;
        let src = &input.source;
        ensure!(
            counts["stories"] == src["distinct_bags"]
                && counts["class_support"] == json!([src["negative"], src["positive"]])
        );
        let mut start = 0;
        for &domain in domains(name) {
            let d = &src["domains"][domain];
            let len = usize::try_from(d["rows"].as_u64().context("missing domain rows")?)?;
            ensure!(len > 0 && len <= input.rows - start);
            let range = start..start + len;
            let pos = self.labels[range.clone()]
                .iter()
                .filter(|&&y| y == 1)
                .count();
            let groups = remap(&self.groups[range]);
            ensure!(
                d["positive"] == pos
                    && d["negative"] == len - pos
                    && d["distinct_bags"] == usize::from(*groups.iter().max().unwrap()) + 1
            );
            start += len;
        }
        ensure!(start == input.rows);
        let mut blocks = self.forecasts.iter();
        if name != "train" {
            for enc in ENCODINGS {
                for f in &s.fits[enc] {
                    let rows = blocks.next().context("missing predictions")?;
                    ensure!(rows.len() == input.rows);
                    let mut csv = csv::Writer::from_writer(Vec::new());
                    csv.write_record(LABELS)?;
                    for p in rows {
                        csv.serialize(p)?;
                    }
                    let hash = &f.exports.get(name).context("missing export")?.csv_sha256;
                    ensure!(
                        sha256(csv.into_inner()?.as_slice())? == *hash,
                        "forecast digest mismatch"
                    );
                }
            }
        }
        ensure!(blocks.next().is_none(), "extra predictions");
        Ok(())
    }

    // Post-hoc teaching view. All three contributions use the *same*
    // denominator, including the cost of confidently wrong predictions.
    pub fn breakdown(&self, s: &Study, scores: &Value) -> Result<Value> {
        let mut viewer = json!({});
        let mut blocks = self.forecasts.iter();
        for enc in ENCODINGS {
            for (i, fit) in s.fits[enc].iter().enumerate() {
                let key = format!("{enc}/{}", fit.method);
                let score = &scores["models"][&key]["seeds"][i % 3];
                let mut counts = [0usize; 3];
                let mut loss = [0.; 3];
                for (&label, p) in self
                    .labels
                    .iter()
                    .zip(blocks.next().context("missing forecast")?)
                {
                    let best = usize::from(p[1] > p[0]);
                    let actual = usize::from(label);
                    let bin = if actual == best {
                        0
                    } else if f64::from(p[best]) < 0.90 {
                        1
                    } else {
                        2
                    };
                    counts[bin] += 1;
                    loss[bin] -= f64::from(p[actual]).max(1e-15).ln();
                }
                let n = self.labels.len() as f64;
                ensure!(
                    (loss.iter().sum::<f64>() / n - score["log_loss"].as_f64().unwrap()).abs()
                        < 1e-12
                );
                ensure!(counts[0] as f64 / n == score["accuracy"].as_f64().unwrap());
                // Stable published precision across platform log implementations.
                viewer[&key][fit.seed.to_string()] = json!({
                    "counts":counts,"loss":loss.map(|v|(v/n*1e9).round()/1e9)
                });
            }
        }
        Ok(viewer)
    }

    pub fn summarize(&self, s: &Study, name: &str) -> Result<Value> {
        let prior = as_bags(stats::baseline(&self.labels, &self.groups, [613, 614])?);
        let mut report = json!({"prior":prior,"models":{},"paired":{}});
        let blocks = self.forecasts.as_chunks::<3>().0;
        let models = s.fits["words"].len() / 3;
        let mut best = f64::INFINITY;
        for (i, trials) in blocks.iter().enumerate() {
            let enc = ENCODINGS[i / models];
            let method = &s.fits[enc][(i % models) * 3].method;
            let id = format!("{enc}/{method}");
            let scores = |start: usize, end: usize| -> Result<Vec<Value>> {
                let groups = remap(&self.groups[start..end]);
                trials
                    .iter()
                    .map(|p| {
                        Ok(as_bags(stats::score(
                            &self.labels[start..end],
                            &groups,
                            &p[start..end],
                        )?))
                    })
                    .collect()
            };
            let seeds = scores(0, self.labels.len())?;
            let average = mean(&seeds);
            let loss = average["log_loss"].as_f64().unwrap();
            if name == "validation" && loss < best {
                report["selected"] = json!(id);
                best = loss;
            }
            let mut by_site = json!({});
            let mut start = 0;
            for &site in domains(name) {
                let n = s.inputs[name].source["domains"][site]["rows"]
                    .as_u64()
                    .unwrap() as usize;
                by_site[site] = mean(&scores(start, start + n)?);
                start += n;
            }
            report["models"][&id] = json!({"mean":average,"seeds":seeds,"domains":by_site});
            if i >= models {
                report["paired"][method] = as_bags(stats::paired(
                    &self.labels,
                    &self.groups,
                    &blocks[i - models],
                    trials,
                )?);
            }
        }
        Ok(report)
    }
}

fn domains(name: &str) -> &'static [&'static str] {
    if name == "target_test" {
        &["yelp"]
    } else {
        &["amazon", "imdb"]
    }
}

// A bag can occur in both source domains. Within a domain assign consecutive
// IDs in first-seen order, so the grouped score only counts represented bags.
fn remap(groups: &[u16]) -> Vec<u16> {
    let mut ids = HashMap::new();
    groups
        .iter()
        .map(|&g| {
            let next = ids.len() as u16;
            *ids.entry(g).or_insert(next)
        })
        .collect()
}
