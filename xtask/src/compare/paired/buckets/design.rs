//! Reconstruct rows from dates, independently of the PurchaseLog example.
//! Only the two earlier windows set the normalization and category support.
#[path = "../../../../../benchmarks/native/retail_key.rs"]
mod retail_key;

use super::{Case, Plan, digest, sha};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    fs,
    path::Path,
};

const SOURCE: &str = "examples/retail";
const EVENTS: &str = "7e90e2226f7b5b04cc965e274f1192e047c581d4158f2deedced6542d9655703";
const CATALOG: &str = "e7930b667a46c1edcc6b210a4565f79f9657bd9c1d76c4b6999a9f8f83fe6b40";
const RECIPE: &str = "f83ff224f7c51f909221be3a69f764c14d84eb2a82e9eaa90c42d6ab94d71dd1";
const HEADER: &str = "frequency,recency,key,bought\n";

struct Row {
    x: [u32; 2],
    key: String,
    bought: u8,
}

struct Channels {
    mean: [f64; 2],
    std: [f64; 2],
    keys: BTreeSet<String>,
}

impl Channels {
    fn fit(rows: &[Row]) -> Result<Self> {
        let (mut mean, mut squares) = ([0.; 2], [0.; 2]);
        let mut keys = BTreeSet::new();
        for (i, row) in rows.iter().enumerate() {
            for j in 0..2 {
                let x = f64::from(row.x[j]);
                let d = x - mean[j];
                mean[j] += d / (i + 1) as f64;
                squares[j] += d * (x - mean[j]);
            }
            keys.insert(row.key.clone());
        }
        let std = squares.map(|s| (s / rows.len() as f64).sqrt());
        ensure!(keys.len() == 25_844 && std.iter().all(|s| *s > 0.));
        Ok(Self { mean, std, keys })
    }

    fn occupancy(&self, n: usize) -> Result<Value> {
        let mut counts = vec![0usize; n];
        for key in &self.keys {
            counts[retail_key::bucket(key, n)] += 1;
        }
        // This is a property of these training rows, not a general hash rule.
        ensure!(
            counts.iter().all(|&count| count > 0),
            "unoccupied training bucket"
        );
        Ok(json!({"occupied":n, "collisions":self.keys.len()-n,
            "max_keys_per_bucket":counts.iter().max()}))
    }

    fn split(&self, rows: &[Row], labels: &[f32]) -> Result<Value> {
        let keys = rows.iter().map(|r| r.key.as_str()).collect::<BTreeSet<_>>();
        let novel = keys.iter().filter(|&&k| !self.keys.contains(k)).count();
        let mut input = json!({"rows":rows.len(), "distinct_keys":keys.len(),
            "keys_absent_from_train":novel, "labels_f32le_sha256":sha(&labels.iter()
                .flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())});
        for n in [0, 256, 1024] {
            let case = Case::native(n, 42);
            let width = case.features();
            let mut matrix = Sha256::new();
            let mut buffer = vec![0; width * 4];
            let mut csv = String::from(HEADER);
            for (i, Row { x, key, bought }) in rows.iter().enumerate() {
                if i == super::serve::ROWS {
                    input["prefix_sha256"][case.design()] =
                        json!(hex::encode(matrix.clone().finalize()));
                }
                for j in 0..2 {
                    let z = ((f64::from(x[j]) - self.mean[j]) / self.std[j]) as f32;
                    buffer[4 * j..4 * j + 4].copy_from_slice(&z.to_le_bytes());
                }
                write!(csv, "{},{},", x[0], x[1])?;
                if n == 0 {
                    writeln!(csv, "{key},{bought}")?;
                    matrix.update(&buffer);
                } else {
                    let bucket = retail_key::bucket(key, n);
                    writeln!(csv, "b{bucket:04},{bought}")?;
                    // Two z scores, two flags, missing and rare, then all
                    // occupied buckets in numeric order.
                    let slot = 4 * (6 + bucket);
                    buffer[slot..slot + 4].copy_from_slice(&1f32.to_le_bytes());
                    matrix.update(&buffer);
                    buffer[slot..slot + 4].fill(0);
                }
            }
            let file = if n == 0 {
                "raw".into()
            } else {
                format!("manual_{n}")
            };
            input["csv_sha256"][file] = json!(sha(csv.as_bytes()));
            input["matrices_f32le"][case.design()] = json!({"columns":width,
                "sha256":hex::encode(matrix.finalize())});
        }
        Ok(input)
    }
}

pub(super) struct Design {
    pub info: Value,
    pub labels: BTreeMap<&'static str, Vec<f32>>,
    pub example: [usize; 2],
    recipe: String,
    columns: Value,
}

impl Design {
    pub fn new(test: bool) -> Result<Self> {
        let source = Path::new(SOURCE);
        let events = source.join("events.csv");
        let recipe = fs::read_to_string(source.join("repurchase.yaml"))?;
        ensure!(
            digest(&events)? == EVENTS
                && digest(&source.join("catalog.csv"))? == CATALOG
                && sha(recipe.as_bytes()) == RECIPE,
            "changed Retail source or recipe"
        );
        let mut dates = BTreeMap::<(u64, usize), Vec<u32>>::new();
        for row in csv::Reader::from_path(&events)?.deserialize() {
            let (day, shopper, item): (u32, u64, usize) = row?;
            if test || day < 304 {
                let days = dates.entry((shopper, item)).or_default();
                ensure!(item < 128 && days.last().is_none_or(|&d| d < day));
                days.push(day);
            }
        }
        let mut splits = BTreeMap::<_, Vec<Row>>::new();
        let mut cutoffs = Vec::new();
        for (split, cutoff, pairs, positives) in [
            ("train", 121, 19_040, 3_536),
            ("train", 182, 25_844, 4_513),
            ("validation", 243, 30_946, 5_739),
            ("test", 304, 37_060, 6_779),
        ] {
            if split == "test" && !test {
                break;
            }
            let rows = splits.entry(split).or_default();
            let start = rows.len();
            let mut hits = 0;
            for (&(shopper, item), days) in &dates {
                let n = days.partition_point(|&d| d < cutoff);
                if n > 0 {
                    let bought = u8::from(days.get(n).is_some_and(|&d| d < cutoff + 61));
                    hits += usize::from(bought);
                    rows.push(Row {
                        x: [n as u32, cutoff - days[n - 1]],
                        key: format!("{shopper}:{item}"),
                        bought,
                    });
                }
            }
            ensure!(
                rows.len() - start == pairs && hits == positives,
                "changed cutoff {cutoff}"
            );
            cutoffs.push(json!({"split":split, "cutoff":cutoff, "rows":pairs, "positives":hits}));
        }
        // Locate the illustrated pair by key, independent of CSV line numbers.
        let example = ["203:28", "203:38"]
            .map(|key| splits["validation"].iter().position(|row| row.key == key));
        let [Some(a), Some(b)] = example else {
            anyhow::bail!("missing shopper 203 example")
        };
        for (i, bought, large) in [(a, 1, 415), (b, 0, 671)] {
            let row = &splits["validation"][i];
            ensure!(
                i < super::serve::ROWS
                    && row.x == [1, 178]
                    && row.bought == bought
                    && retail_key::bucket(&row.key, 256) == 159
                    && retail_key::bucket(&row.key, 1024) == large,
                "changed collision example"
            );
        }
        let channels = Channels::fit(&splits["train"])?;
        let mut info = json!({"events_sha256":EVENTS,"catalog_sha256":CATALOG,"recipe_sha256":RECIPE,
            "cutoffs":cutoffs,"training_buckets":{"256":channels.occupancy(256)?, "1024":channels.occupancy(1024)?}});
        let columns =
            [0, 1].map(|j: usize| json!({"mean":channels.mean[j], "std":channels.std[j]}));
        let mut labels = BTreeMap::new();
        for (name, rows) in splits {
            let y = rows.iter().map(|r| f32::from(r.bought)).collect::<Vec<_>>();
            info["splits"][name] = channels.split(&rows, &y)?;
            labels.insert(name, y);
        }
        Ok(Self {
            info,
            labels,
            example: [a, b],
            recipe,
            columns: json!(columns),
        })
    }

    pub fn yaml(&self, case: Case) -> Result<String> {
        let mut recipe = super::super::seeded_text(&self.recipe, case.seed)?;
        let hash = "  hash_buckets: {key: 256}\n";
        if case.manual || case.buckets == 0 {
            recipe = recipe.replace(hash, "");
        } else {
            recipe = recipe.replace(
                hash,
                &format!("  hash_buckets: {{key: {}}}\n", case.buckets),
            );
        }
        if case.buckets == 0 {
            recipe = recipe.replace("  categorical: [key]\n  min_frequency: 1\n", "");
        }
        Ok(recipe)
    }

    pub fn profile(&self, case: Case) -> Value {
        let mut p = json!({"columns":self.columns, "target":{"mean":0.0,"std":1.0},
            "model":{"width":16,"blocks":1}, "schema":{"task":"binary","target":"bought",
                "features":["frequency","recency"],"classes":null}});
        let n = case.buckets;
        if n > 0 {
            let schema = &mut p["schema"];
            schema["categorical"] = json!(["key"]);
            schema["min_frequency"] = json!(1);
            let mut vocab = json!({"width":n+2, "levels":{}});
            if case.manual {
                for i in 0..n {
                    vocab["levels"][format!("b{i:04}")] = json!(i + 2);
                }
            } else {
                schema["hash_buckets"] = json!({"key":n});
                vocab["hash_ids"] = json!((2..n + 2).collect::<Vec<_>>());
            }
            p["vocabularies"] = json!([vocab]);
        }
        p
    }

    pub fn csv(&self, case: Case, split: &str) -> &Value {
        let file = if case.manual {
            format!("manual_{}", case.buckets)
        } else {
            "raw".into()
        };
        &self.info["splits"][split]["csv_sha256"][file]
    }

    pub fn matrix(&self, case: Case, split: &str) -> &Value {
        let raw = Case {
            manual: false,
            ..case
        };
        &self.info["splits"][split]["matrices_f32le"][raw.design()]["sha256"]
    }
}
