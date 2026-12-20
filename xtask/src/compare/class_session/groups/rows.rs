//! Construct first-seen IDs independently from the original CSV. For these
//! pinned fixtures the raw and fitted maps match at all three batch sizes.
use super::{Input, PLAN, Probe, pin};
use crate::compare::DigestWriter;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{collections::BTreeMap, io::Write};

struct Row {
    key: usize,
    label: usize,
    hit: bool,
}

pub(super) struct Rows {
    records: Vec<Row>,
    pub hits: usize,
}

pub(super) struct Batch {
    pub n: usize,
    pub distinct: usize,
    pub reserve: usize,
}

#[derive(Serialize)]
pub(super) struct Grouping {
    #[serde(skip)]
    pub batches: Vec<Batch>,
    pub mapping_sha256: String,
    fallback_calls: usize,
    conflicts: usize,
    affected: usize,
    changed_if_first_label: usize,
    hits_if_first_label: usize,
}

// The decimal section IDs 0..16 also have distinct exact f32 values.
// Labels are never part of the key.
impl Rows {
    pub fn read(probe: &Probe, csv: &[u8], classes: usize) -> Result<Self> {
        let Input { rows, k, .. } = probe.input;
        let mut writer = csv::WriterBuilder::new()
            .has_headers(false)
            .from_writer(DigestWriter::default());
        writer.write_record(
            (1..=k).flat_map(|j| [format!("class_rank_{j}"), format!("probability_rank_{j}")]),
        )?;
        for list in &probe.distinct {
            ensure!(
                list.len() == k
                    && list.iter().enumerate().all(|(i, &(id, p))| id < classes
                        && (0.0..=1.).contains(&p)
                        && !list[..i].iter().any(|s| s.0 == id))
                    && list
                        .windows(2)
                        .all(|w| w[0].1 > w[1].1 || (w[0].1 == w[1].1 && w[0].0 < w[1].0)),
                "invalid representative shortlist"
            );
        }
        let mut records = Vec::with_capacity(rows);
        let mut keys = BTreeMap::new();
        let mut hits = 0;
        for row in csv::Reader::from_reader(csv).records() {
            let row = row?;
            let mut fields = row.iter();
            let label = fields.next_back().context("missing target")?.parse()?;
            ensure!(label < classes && records.len() < rows);
            let features = fields
                .map(|s| s.parse::<f32>().map(f32::to_bits))
                .collect::<Result<Vec<_>, _>>()?;
            let next = keys.len();
            let key = *keys.entry(features).or_insert(next);
            let list = probe.distinct.get(key).context("missing representative")?;
            writer.serialize(list)?;
            let hit = list.iter().any(|s| s.0 == label);
            hits += usize::from(hit);
            records.push(Row { key, label, hit });
        }
        ensure!(
            records.len() == rows && keys.len() == probe.distinct.len(),
            "wrong row or key count"
        );
        ensure!(
            writer.into_inner().map_err(|e| e.into_error())?.finish() == probe.input.top_sha256,
            "restored ranked CSV does not match"
        );
        Ok(Self { records, hits })
    }

    pub fn group(&self, dataset: &str, cap: usize) -> Result<Grouping> {
        let mut hash = DigestWriter::default();
        let mut batches = vec![];
        let (mut fallback_calls, mut conflicts, mut affected) = (0, 0, 0);
        let (mut changed_if_first_label, mut hits_if_first_label) = (0, 0);
        for rows in self.records.chunks(cap) {
            let mut keys = BTreeMap::new();
            let mut first = vec![];
            let mut inverse = Vec::with_capacity(rows.len());
            let mut labels = Vec::new();
            for (i, row) in rows.iter().enumerate() {
                let id = *keys.entry(row.key).or_insert_with(|| {
                    first.push(i);
                    labels.push((0u32, 0usize));
                    first.len() - 1
                });
                inverse.push(id);
                // Show how copying labels would bias the hit count, separately
                // from the score above, which uses every original outcome.
                let representative = &rows[first[id]];
                changed_if_first_label += usize::from(row.label != representative.label);
                hits_if_first_label += usize::from(representative.hit);
                labels[id].0 |= 1 << row.label;
                labels[id].1 += 1;
            }
            for (mask, count) in labels {
                if mask.count_ones() > 1 {
                    conflicts += 1;
                    affected += count;
                }
            }
            let n = rows.len();
            let distinct = first.len();
            // The worker reserves one slot before every lookup, including
            // a repeat after the last first occurrence.
            let reserve = distinct + usize::from(first.last() != Some(&(n - 1)));
            for word in [n, distinct].into_iter().chain(first).chain(inverse) {
                hash.write_all(&(word as u64).to_le_bytes())?;
            }
            fallback_calls += usize::from(n == distinct);
            batches.push(Batch {
                n,
                distinct,
                reserve,
            });
        }
        let mapping_sha256 = hash.finish();
        pin(PLAN, dataset, &cap.to_string(), &mapping_sha256)?;
        Ok(Grouping {
            batches,
            mapping_sha256,
            fallback_calls,
            conflicts,
            affected,
            changed_if_first_label,
            hits_if_first_label,
        })
    }
}
