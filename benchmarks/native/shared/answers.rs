//! Build the reference once from a full-file call. Compare every SDK
//! answer, including shortlists, to the corresponding rows without allocation.
use super::inputs::{Answer, digest};
use anyhow::{Result, ensure};
use tabrivet::{ClassScore, Prediction};

pub struct Expected<'a> {
    full: &'a [Prediction],
    lists: Vec<Vec<ClassScore>>,
    pub csv_sha256: String,
}

impl<'a> Expected<'a> {
    pub fn new(raw: &[Prediction], served: &'a [Prediction], k: usize) -> Result<Self> {
        ensure!(!raw.is_empty() && raw.len() == served.len());
        let mut csv = csv::WriterBuilder::new()
            .has_headers(false)
            .from_writer(Vec::new());
        let mut lists = Vec::new();
        if k == 0 {
            let mut header = vec!["prediction".to_string()];
            if let Prediction::Classification { probabilities, .. } = &raw[0] {
                header.extend((0..probabilities.len()).map(|i| format!("probability_{i}")));
            }
            csv.write_record(header)?;
        } else {
            csv.write_record(
                (1..=k).flat_map(|i| [format!("class_rank_{i}"), format!("probability_rank_{i}")]),
            )?;
        }
        for (original, answer) in raw.iter().zip(served) {
            match (original, answer) {
                (Prediction::Regression { .. }, Prediction::Regression { prediction })
                    if k == 0 =>
                {
                    ensure!(prediction.is_finite());
                    csv.serialize((prediction,))?;
                }
                (
                    Prediction::Classification {
                        prediction: first,
                        probabilities: p,
                    },
                    Prediction::Classification {
                        prediction,
                        probabilities: q,
                    },
                ) => {
                    ensure!(first == prediction && p.len() == q.len() && k <= p.len());
                    for dist in [p, q] {
                        ensure!(
                            dist.iter().all(|v| (0.0..=1.).contains(v))
                                && (dist.iter().sum::<f64>() - 1.).abs() < 1e-12
                        );
                    }
                    let mut order: Vec<_> = (0..p.len()).collect();
                    // Stable sort of ascending IDs, independent of SDK selection.
                    order.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap());
                    ensure!(order[0] == *first);
                    if k == 0 {
                        csv.serialize((prediction, q))?;
                    } else {
                        let list: Vec<_> = order[..k]
                            .iter()
                            .map(|&class| ClassScore {
                                class,
                                probability: q[class],
                            })
                            .collect();
                        csv.serialize(&list)?;
                        lists.push(list);
                    }
                }
                _ => anyhow::bail!("different prediction tasks"),
            }
        }
        let csv_sha256 = digest(&csv.into_inner().map_err(|e| e.into_error())?);
        Ok(Self {
            full: served,
            lists,
            csv_sha256,
        })
    }

    pub fn check(&self, answer: &Answer, start: usize, count: usize) -> Result<()> {
        let end = start + count;
        let ok = match answer {
            Answer::Row(p) => self.lists.is_empty() && count == 1 && exact(&self.full[start], p),
            Answer::Rows(rows) => {
                self.lists.is_empty()
                    && rows.len() == count
                    && self.full[start..end]
                        .iter()
                        .zip(rows)
                        .all(|(a, b)| exact(a, b))
            }
            Answer::Top(list) => count == 1 && same_top(&self.lists[start], list),
            Answer::Lists(lists) => {
                lists.len() == count
                    && self.lists[start..end]
                        .iter()
                        .zip(lists)
                        .all(|(a, b)| same_top(a, b))
            }
        };
        ensure!(ok, "different answer for rows {start}..{end}");
        Ok(())
    }
}

fn exact(a: &Prediction, b: &Prediction) -> bool {
    match (a, b) {
        (Prediction::Regression { prediction: x }, Prediction::Regression { prediction: y }) => {
            x.to_bits() == y.to_bits()
        }
        (
            Prediction::Classification {
                prediction: a,
                probabilities: p,
            },
            Prediction::Classification {
                prediction: b,
                probabilities: q,
            },
        ) => {
            a == b && p.len() == q.len() && p.iter().zip(q).all(|(x, y)| x.to_bits() == y.to_bits())
        }
        _ => false,
    }
}

fn same_top(a: &[ClassScore], b: &[ClassScore]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.class == y.class && x.probability.to_bits() == y.probability.to_bits())
}
