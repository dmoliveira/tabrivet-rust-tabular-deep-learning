//! Reconstruct windows and encoded matrices without using the SDK or
//! trusting the indices or fitted moments from the measured executable.
use super::super::{Labels, input_bytes, scale};
use anyhow::{Context, Result, ensure};
use csv::StringRecord;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    ops::Range,
};

pub(super) const INPUT: &str = "310c8ad3dac70382efaad1641af16464791c0f9b1699489a0c20ed74213c429d";
pub(super) const ROUTED: &str = "f3ac98831002bc35cf2ca013c0ce9c499f7a31c514418348a17aab6bd362d592";
pub(super) const RECIPE: &str = "forecast.yaml";
pub(super) const SPLITS: [&str; 3] = ["train", "validation", "test"];
pub(super) const WEEK: usize = 1008;
pub(super) const K: usize = 5;
pub(super) const FIRST: usize = 7629;
pub(super) const POLICIES: [History; 2] = [History::Expanding, History::Rolling];

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Serialize, serde::Deserialize)]
pub(in crate::compare) enum History {
    Expanding,
    Rolling,
}

impl History {
    pub(super) fn name(self, fold: usize) -> String {
        format!("{self:?}-{fold}")
    }

    pub(super) fn ranges(self, fold: usize) -> [Range<usize>; 3] {
        let stop = 6611 + fold * WEEK;
        let first = if self == Self::Rolling {
            stop - 4 * WEEK
        } else {
            0
        };
        let test = FIRST + fold * WEEK;
        [first..stop, stop + 5..test - 5, test..test + WEEK]
    }

    pub(in crate::compare) fn windows(self) -> Value {
        Value::Array(
            (0..K)
                .map(|fold| {
                    let [train, selection, test] = self.ranges(fold);
                    json!({"train":train,"selection":selection,"test":test})
                })
                .collect(),
        )
    }
}

pub(super) struct Table {
    pub recipe: String,
    header: StringRecord,
    rows: Vec<StringRecord>,
    numeric: Vec<Vec<f32>>,
    pub actual: Vec<f32>,
}

impl Table {
    pub fn read() -> Result<Self> {
        let text = fs::read("examples/energy/train.csv")?;
        let recipe = fs::read_to_string("examples/energy/forecast.yaml")?;
        ensure!(
            hex::encode(Sha256::digest(&text)) == INPUT
                && hex::encode(Sha256::digest(recipe.as_bytes()))
                    == "824cdda5843a17c4dff953572cc617c16f572daf5606f92f3959844a9b959199",
            "changed hourly forecast recipe or source"
        );
        let mut csv = csv::Reader::from_reader(text.as_slice());
        let header = csv.headers()?.clone();
        let rows = csv.into_records().collect::<csv::Result<Vec<_>>>()?;
        ensure!(rows.len() == FIRST + K * WEEK && header.len() == 15);
        let column =
            |i: usize| -> Result<Vec<f32>> { rows.iter().map(|r| Ok(r[i].parse()?)).collect() };
        let numeric = (2..12).map(column).collect::<Result<Vec<_>>>()?;
        let actual = column(14)?;
        for i in 6..rows.len() {
            ensure!(
                rows[i][1] == rows[i - 6][0] && actual[i - 6] == numeric[0][i],
                "changed origin at {i}"
            );
        }
        Ok(Self {
            recipe,
            header,
            rows,
            numeric,
            actual,
        })
    }

    pub fn persistence(&self) -> Vec<f64> {
        self.numeric[0][FIRST..]
            .iter()
            .copied()
            .map(f64::from)
            .collect()
    }

    // Both policies end training at the same time. Shortening both gaps
    // moves selection one row later and the end of training two rows later.
    pub fn boundaries(&self) -> Result<Value> {
        let mut weeks = vec![];
        for i in 0..K {
            let [train, selection, test] = History::Expanding.ranges(i);
            let rolling = History::Rolling.ranges(i)[0].clone();
            let clock = |end: usize, next: usize, shift: usize| -> Result<_> {
                let label = &self.rows[end - 1][0];
                let origin = &self.rows[next][1];
                let late = &self.rows[end + shift][0];
                let earlier = &self.rows[next + shift][1];
                ensure!(label == origin && late > earlier);
                Ok(json!([[label, origin], [late, earlier]]))
            };
            let select_at = clock(train.end, selection.start, 1)?;
            let predict_at = clock(selection.end, test.start, 0)?;
            weeks.push(json!({
                "train":[train,rolling], "selection":selection, "test":test,
                "select_at":select_at, "predict_at":predict_at, "first":&self.rows[test.start][0]
            }));
        }
        Ok(json!({"rows":self.rows.len(),"weeks":weeks}))
    }

    pub(super) fn csv(&self, range: Range<usize>) -> Result<Vec<u8>> {
        let mut out = csv::Writer::from_writer(Vec::new());
        out.write_record(&self.header)?;
        for row in &self.rows[range] {
            out.write_record(row)?;
        }
        Ok(out.into_inner()?)
    }

    pub fn verify(
        &self,
        data: &Value,
        policy: History,
        fold: usize,
        routed: &mut Sha256,
    ) -> Result<(Value, Labels)> {
        let ranges = policy.ranges(fold);
        let train = &ranges[0];
        let columns: Vec<_> = self
            .numeric
            .iter()
            .map(|x| scale(&x[train.clone()]))
            .collect();
        let vocab = [12, 13].map(|col| {
            let levels: BTreeSet<_> = self.rows[train.clone()]
                .iter()
                .map(|row| &row[col])
                .collect();
            levels.into_iter().zip(2..).collect::<BTreeMap<_, usize>>()
        });
        ensure!(vocab[0].len() == 24 && vocab[1].len() == 7);
        let features = self.header.iter().skip(2).take(10).collect::<Vec<_>>();
        let profile = json!({
            "model":{"width":48,"blocks":1},
            "schema":{"task":"regression","target":"appliances_wh","features":features,
                "categorical":["hour","weekday"],"classes":null},
            "columns":columns, "target":scale(&self.actual[train.clone()]),
            "vocabularies":vocab.each_ref().map(|levels| json!({"levels":levels,"width":levels.len()+2}))
        });
        ensure!(
            data["profile"] == profile
                && data["features"] == 55
                && data["training"]
                    == json!({
                        "batch_size":128,"checkpoint_steps":1000,"device":"cpu","epochs":60,
                        "learning_rate":0.003,"patience":8,"shuffle_batches":128,"threads":1,"weight_decay":0.01
                    }),
            "changed training profile or settings"
        );
        let mut csvs = BTreeMap::new();
        for (name, range) in SPLITS.into_iter().zip(ranges) {
            let csv = self.csv(range.clone())?;
            routed.update(Sha256::digest(&csv));
            csvs.insert(name, csv);
            let mut matrix = Sha256::new();
            for i in range {
                let mut row = [0u8; 55 * 4];
                for (j, s) in columns.iter().enumerate() {
                    let z = ((self.numeric[j][i] as f64 - s.mean) / s.std) as f32;
                    row[4 * j..4 * j + 4].copy_from_slice(&z.to_le_bytes());
                }
                // Missing flags 10..20 stay zero. Slots 0 and 1 in
                // each category are reserved for missing and rare levels.
                for (j, offset) in [20, 46].into_iter().enumerate() {
                    let slot = offset + vocab[j][&self.rows[i][12 + j]];
                    row[4 * slot..4 * slot + 4].copy_from_slice(&1f32.to_le_bytes());
                }
                matrix.update(row);
            }
            ensure!(
                data["matrices"][name]["sha256"] == hex::encode(matrix.finalize()),
                "changed {name} matrix"
            );
        }
        input_bytes(true, "appliances_wh", |split| {
            csvs.remove(split).context("missing time split")
        })
    }
}
